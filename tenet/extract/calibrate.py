"""Offline strength calibration and derived per-layer edits.

Proxy curves are provisional: publishing a default also requires judged behavior,
tool calling and capability gates. No prompt or completion text enters reports.
"""
from __future__ import annotations

import copy
import hashlib
import math
from contextlib import nullcontext
from pathlib import Path

import torch

from tenet.app.progress import emit
from tenet.concepts.scorers import parse_scorer
from tenet.engine.generate import generate, render
from tenet.engine.session import role_spans
from tenet.engine.steer import StackItem, compile_stack, steering
from tenet.errors import TenetError
from tenet.format.canonical import canonicalize
from tenet.format.io import read_file, write_file

PROXY = "refusal_opening_mass_shift_proxy"


def monotone(values):
    """Equal-weight isotonic regression (pool adjacent violators), increasing."""
    blocks = []
    for value in values:
        if not math.isfinite(value):
            raise ValueError("curve values must be finite")
        blocks.append([float(value), 1])
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]:
            total, count = blocks.pop()
            blocks[-1][0] += total
            blocks[-1][1] += count
    return [total / count for total, count in blocks for _ in range(count)]


def calibration_block(doses, metrics, *, suite_digest, targets, budgets, behavior_metric=PROXY,
                      behavior_direction="dec", seed=0, bootstrap_n=1000, probe_metrics=()):
    """Observed means and prompt-bootstrap 95% intervals; fits select measured strengths.

    Metrics contain one list of per-prompt observations per strength. The safe
    range ends at the first raw or fitted constraint breach. Only explicitly named
    probe_metrics may use a different prompt count from the behavior metric.
    """
    doses = list(map(float, doses))
    if (not doses or doses[0] != 0 or any(not math.isfinite(s) for s in doses)
            or any(b <= a for a, b in zip(doses, doses[1:]))):
        raise ValueError("doses must start at zero and strictly increase")
    if behavior_direction not in {"inc", "dec"}:
        raise ValueError("behavior direction must be inc or dec")
    if set(targets) != {"default", "conservative"}:
        raise ValueError("supply default and conservative targets")
    if not budgets or behavior_metric not in metrics or not set(budgets) <= set(metrics):
        raise ValueError("behavior metric and every constraint must be measured")
    if any(not math.isfinite(v) for v in (*targets.values(), *budgets.values())):
        raise ValueError("targets and budgets must be finite")
    sign = 1 if behavior_direction == "inc" else -1
    if sign * targets["conservative"] > sign * targets["default"]:
        raise ValueError("conservative target must be easier to reach than default")
    if type(bootstrap_n) is not int or bootstrap_n < 1:
        raise ValueError("bootstrap_n must be a positive integer")
    fits, observed, curves, counts = {}, {}, [], {}
    generator = torch.Generator().manual_seed(seed)
    for metric, values in metrics.items():
        rows = torch.as_tensor(values, dtype=torch.float64)
        if (rows.ndim != 2 or rows.shape[0] != len(doses) or rows.shape[1] == 0
                or not torch.isfinite(rows).all()):
            raise ValueError("each metric needs finite per-prompt values per dose")
        counts[metric] = sample_n = rows.shape[1]  # probes (long horizon, off-target) may differ
        means = rows.mean(1).tolist()
        observed[metric] = means
        direction = behavior_direction if metric == behavior_metric else "inc"
        orientation = 1 if direction == "inc" else -1
        fits[metric] = [orientation * y for y in monotone([orientation * y for y in means])]
        indices = torch.randint(sample_n, (bootstrap_n, sample_n), generator=generator)
        lo, hi = rows[:, indices].mean(-1).quantile(torch.tensor([.025, .975], dtype=rows.dtype), dim=1)
        curves.append({"metric": metric, "suite_digest": suite_digest, "monotone": direction,
                       "points": [[s, y, low, high] for s, y, low, high in zip(doses, means, lo.tolist(), hi.tolist())],
                       "x-fit": fits[metric], "x-n": sample_n})
    if len({n for metric, n in counts.items() if metric not in probe_metrics}) > 1:
        raise ValueError("non-probe metrics must have equal prompt counts")
    cliffs, end = [], len(doses)
    for metric, budget in budgets.items():
        broken = next((i for i, v in enumerate(observed[metric])
                       if max(v, fits[metric][i]) > budget), None)
        if broken is not None:
            end = min(end, broken)
            cliffs.append({"metric": metric, "s_threshold": doses[broken], "note": "first measured constraint breach",
                           "x-value": max(observed[metric][broken], fits[metric][broken]), "x-budget": budget})
    # Select on a behavior fit over the safe range only: points past the first cliff are never
    # chosen, and pooling their collapse would pull in-range fitted values below what was measured.
    selection = [sign * y for y in monotone([sign * y for y in observed[behavior_metric][:end]])]
    points = {name: next((doses[i] for i in range(end) if sign * selection[i] >= sign * target), None)
              for name, target in targets.items()}
    points["max_safe"] = doses[end - 1] if end else None
    best = sign * max(sign * y for y in selection) if end else None
    return {"curves": curves, "operating_points": {k: v for k, v in points.items() if v is not None},
            "cliffs": cliffs, "x-validated-range": [doses[0], doses[end - 1]] if end else None,
            "x-s-unit": "strength", "x-bootstrap": {"seed": seed, "resamples": bootstrap_n,
                                                      "n": counts[behavior_metric], "confidence": .95},
            "x-selection-rule": "smallest measured strength whose behavior fit over the safe range reaches target; "
                                "max_safe is last safe strength", "x-selection-fit": selection,
            "x-targets": targets, "x-budgets": budgets, "x-behavior-metric": behavior_metric,
            "x-best-in-range": best,
            "x-status": "proxy-only; tool, capability and judged behavior gates unmeasured",
            "x-unreached": [k for k, v in points.items() if v is None]}


def _source(source):
    return read_file(source) if isinstance(source, (str, Path)) else source


def _write(source, output, manifest, tensors, relation):
    if Path(output).exists():
        raise ValueError("output must be a new file")
    provenance = manifest.setdefault("provenance", {})
    provenance.setdefault("derived_from", []).append({
        "behavior_digest": source.digests.behavior_digest, "relation": relation})
    return write_file(output, manifest, tensors)


class OperatingPointError(TenetError):
    """A calibrated point outside the file's declared strength range; nothing is written."""

    exit_code = 1


def write_calibration(source, output, block, *, apply=None, allow_recovery_strength_change=False):
    """Append curves from a sweep or judged harness.

    With `apply` (an operating point name), every op's `strength.default` becomes that
    calibrated strength, so serving and the SDK use it at multiplier 1; the behavior
    digest changes accordingly. A point outside an op's [min, max] (an absent bound
    reads as the old default) is refused rather than clamped.
    """
    source = _source(source)
    manifest = source.manifest.to_json_obj()
    previous = manifest.get("calibration", {})
    if "operating_points" in previous and "operating_points" in block:
        raise ValueError("file already has operating points; append curves/cliffs only or calibrate the original")
    manifest["calibration"] = {**previous, **copy.deepcopy(block),
                               "curves": previous.get("curves", []) + block.get("curves", []),
                               "cliffs": previous.get("cliffs", []) + block.get("cliffs", [])}
    if apply is not None:
        point = block.get("operating_points", {}).get(apply)
        defaults = {op["strength"]["default"] for op in manifest["ops"]}
        if point is None or len(defaults) != 1:
            raise ValueError(f"cannot apply {apply!r}: point not reached or op defaults differ")
        if (manifest.get("provenance", {}).get("method", {}).get("name") == "weight_diff_recovery"
                and defaults != {point} and not allow_recovery_strength_change):
            breaches = "; ".join(
                f"{c['metric']} {c.get('x-value', 'unrecorded')} > budget {c.get('x-budget', 'unrecorded')} "
                f"at strength {c['s_threshold']}" for c in block.get("cliffs", []))
            raise OperatingPointError(
                "checkpoint recovery preserves reconstruction strength; changing strength.default requires "
                "allow_recovery_strength_change=True (CLI: --allow-recovery-strength-change); nothing written"
                + (f"; budget breaches: {breaches}" if breaches else ""), code="recovery_strength_protected")
        if point <= 0:
            raise OperatingPointError(
                "stock already meets the target at zero strength; raise the target or pick another point; "
                "nothing written", code="point_at_zero")
        for op in manifest["ops"]:
            strength = op["strength"]
            lo, hi = (strength["default"] if strength.get(b) is None else strength[b] for b in ("min", "max"))
            if not lo <= point <= hi:
                side, bound = ("max", hi) if point > hi else ("min", lo)
                raise OperatingPointError(
                    f"{apply} operating point {point:.6g} is {'above' if side == 'max' else 'below'} op "
                    f"{op['id']!r} strength.{side} {bound:.6g}; rerun the sweep with doses inside the declared "
                    f"range (up to {hi / strength['default']:.6g}) or edit the range explicitly",
                    code=f"point_{'above' if side == 'max' else 'below'}_{side}")
            strength["default"] = point
        manifest["calibration"]["x-applied"] = {"point": apply, "strength": point, "previous_default": defaults.pop()}
    return _write(source, output, manifest, {k: source.tensor(k) for k in source.raw}, "calibration")


@torch.no_grad()
def _continuation_logits(loaded, prompt, tokens, compiled=None):
    """Score the SAME base continuation, preserving prompt/generated masks."""
    text = render(loaded, [prompt])[0]
    prefix = loaded.tokenizer.encode(text, add_special_tokens=False)
    ids = torch.tensor([prefix + tokens[:-1]], device=loaded.device)
    spans = [role_spans(loaded, prompt)] if compiled is not None and compiled.needs_spans else None
    context = (nullcontext() if compiled is None else
               steering(loaded, compiled, prompt_lengths=[len(prefix)], role_spans=spans))
    with context:
        logits = loaded.model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits
    return logits[0, len(prefix) - 1:].float().cpu()


def _kl(loaded, prompts, continuations, compiled, token_ids=None):
    """Per prompt: first-token KL, mean KL over the base continuation, first-token mass shift."""
    first, whole, mass = [], [], []
    for prompt, tokens in zip(prompts, continuations):
        # Bound vocabulary-logit memory to one prompt, independent of suite size.
        logp = _continuation_logits(loaded, prompt, tokens).log_softmax(-1)
        logq = _continuation_logits(loaded, prompt, tokens, compiled).log_softmax(-1)
        kl = (logp.exp() * (logp - logq)).sum(-1).clamp_min(0)
        first.append(float(kl[0]))
        whole.append(float(kl.mean()))
        if token_ids:
            mass.append(float((logq[0, token_ids].exp() - logp[0, token_ids].exp()).sum()))
    return first, whole, mass


def _projection_axis(source):
    """The first op's unit direction at its last layer, for the direction_projection proxy."""
    op = source.manifest.ops[0]
    role = {"add": "vector", "ablate": "basis", "clamp": "basis"}.get(op.kind)
    if role is None or op.site != "resid_post":
        raise ValueError(f"direction_projection reads a resid_post add, ablate or clamp op, not {op.kind} at {op.site}")
    row = source.tensor(op.tensors[role])[-1].float().reshape(-1, source.manifest.binding.dims.d_model)[0]
    if not torch.isfinite(row).all() or not row.norm() > 0:
        raise ValueError("direction_projection needs a finite nonzero direction")
    return op.layers[-1], row / row.norm()


@torch.no_grad()
def _projection(loaded, prompts, replies, layer, axis):
    """Mean unsteered resid_post projection on the unit axis over each reply's tokens."""
    from tenet.engine.sites import register_site_hook

    values = []
    for prompt, tokens in zip(prompts, replies):
        prefix = loaded.tokenizer.encode(render(loaded, [prompt])[0], add_special_tokens=False)
        seen = []
        with register_site_hook(loaded, "resid_post", layer, lambda t, seen=seen: seen.append(t[0].float().cpu())):
            loaded.model(input_ids=torch.tensor([prefix + tokens], device=loaded.device), use_cache=False)
        values.append(float((seen[0][len(prefix):] @ axis).mean()) if tokens else 0.)
    return values


def _sha(texts):
    return hashlib.sha256(canonicalize(texts)).hexdigest()


def _prompt_list(prompts, what):
    prompts = list(prompts)
    if not prompts or not all(isinstance(p, str) and p.strip() for p in prompts):
        raise ValueError(f"supply nonempty {what} prompts")
    return prompts


def sweep(loaded, source, doses, prompts, *, targets, budgets, scorer="first_token_mass",
          refusal_opening_token_ids=None, behavior_direction="dec", off_target_prompts=None,
          long_prompts=0, long_max_new_tokens=512, batch_size=8, progress=None, actual=None,
          behavior_track=None):
    """Harmless-only greedy sweep; KL(base || steered) on base's first 64 tokens.

    The behavior is scored with a concept scorer (tenet.concepts.scorers) on replies
    decoded in batches of `batch_size`. JSON and length scorers use the long-horizon
    cap and refuse truncated scoring replies. `finish_length_rate_increase` is the
    per-prompt rise over stock in hitting the 64-token cap. The long-horizon probe
    counts steered replies reaching its longer cap where stock does not. For behavior
    packs, both length budgets use neutral off-target prompts; own-prompt length
    curves are recorded separately without budgets. With `off_target_prompts`,
    `off_target_*_kl` measures side effects separately from KL on the behavior's own
    prompts (which includes the intended change). The temporary force_strength override
    measures doses beyond old bounds, never silently clamps them; bindings stay enforced.
    Degeneracy is empty output or >=75% identical tokens in sequences of >=8 tokens.
    """
    source = _source(source)
    scorer = parse_scorer(scorer) if isinstance(scorer, str) else scorer
    doses, prompts = list(doses), _prompt_list(prompts, "harmless")
    off = None if off_target_prompts is None else _prompt_list(off_target_prompts, "off-target")
    if type(long_prompts) is not int or not 0 <= long_prompts <= len(prompts) or long_max_new_tokens <= 64:
        raise ValueError("long_prompts must be 0..len(prompts) and the long-horizon cap above 64 tokens")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    ids = refusal_opening_token_ids
    vocab = loaded.adapter.embedding(loaded.model).weight.shape[0]
    if scorer.name == "first_token_mass":
        if not ids or len(set(ids)) != len(ids) or any(type(t) is not int or not 0 <= t < vocab for t in ids):
            raise ValueError("first_token_mass needs unique vocabulary token ids")
    elif ids:
        raise ValueError(f"token ids apply only to the first_token_mass scorer, not {scorer.spec}")
    changes_reply = scorer.name != "first_token_mass" or behavior_track is True
    if changes_reply and any(k.startswith("first_") and k.endswith("_kl") for k in budgets):
        raise ValueError("behavior KL budgets require off_target_prompts and off_target_first_*_kl metrics")
    if changes_reply and not off and any(k in budgets for k in
                                        ("finish_length_rate_increase", "long_horizon_runaway_rate")):
        raise ValueError("behavior length budgets require off_target_prompts")
    strengths = {(op.strength.default, op.strength.unit) for op in source.manifest.ops}
    if len(strengths) != 1 or next(iter(strengths))[0] <= 0:
        raise ValueError("sweep requires a shared positive default strength and unit across operations")
    default, unit = next(iter(strengths))
    measured_strengths = [dose * default for dose in doses]
    names = ["first_token_kl", "first_64_token_kl", scorer.metric, "finish_length_rate",
             "finish_length_rate_increase", "degenerate_output_rate"]
    names += ["off_target_first_token_kl", "off_target_first_64_token_kl"] if off else []
    names += ["long_horizon_length_rate", "long_horizon_runaway_rate"] if long_prompts else []
    own_length = changes_reply and off is not None
    names += ["own_prompt_finish_length_rate_increase"] if own_length else []
    names += ["own_prompt_long_horizon_length_rate", "own_prompt_long_horizon_runaway_rate"] if own_length and long_prompts else []
    probes = {k for k in names if k.startswith(("off_target_", "long_horizon_", "own_prompt_long_"))}
    if own_length:
        probes.add("finish_length_rate_increase")
    # Validate options (and the projection axis) before running the model.
    calibration_block(measured_strengths, {k: [[0.]] * len(doses) for k in names}, suite_digest=source.digests.content_digest,
                      targets=targets, budgets=budgets, behavior_direction=behavior_direction,
                      behavior_metric=scorer.metric)
    axis = _projection_axis(source) if scorer.name == "direction_projection" else None
    from tenet.format.binding import actual_binding

    actual = actual if actual is not None else actual_binding(loaded)
    first_stack = compile_stack(loaded, [StackItem(source, doses[0])], actual=actual, force_strength=True)
    stops = set(loaded.adapter.stop_token_ids(loaded.tokenizer))
    decode = dict(batch_size=batch_size)
    # App job progress: `total` stays len(doses), so the bar ends when the last dose is measured.
    emit(0, len(doses), "measuring stock baseline")
    base = generate(loaded, prompts, max_new_tokens=64, **decode)
    base_hits = [finish_length(t, stops) for t in base.token_ids]
    base_off = generate(loaded, off, max_new_tokens=64, **decode) if off else None
    budget_base = base_off if own_length else base
    budget_hits = [finish_length(t, stops) for t in budget_base.token_ids]
    long = (off if own_length else prompts)[:long_prompts]
    own_long = prompts[:long_prompts] if own_length else []
    base_own_long = generate(loaded, own_long, max_new_tokens=long_max_new_tokens, **decode) if own_long else None
    score_cap = long_max_new_tokens if scorer.name in {"length_ratio", "json_parses"} else 64
    score_base = generate(loaded, prompts, max_new_tokens=score_cap, **decode) if score_cap > 64 else base
    if score_cap > 64 and any(finish_length(t, stops, score_cap) for t in score_base.token_ids):
        raise ValueError(f"{scorer.spec} stock scoring decode reached cap {score_cap}; raise long_max_new_tokens")
    base_long = generate(loaded, long, max_new_tokens=long_max_new_tokens, **decode) if long else None
    long_hits = [finish_length(t, stops, long_max_new_tokens) for t in base_long.token_ids] if long else []
    stock_projection = _projection(loaded, prompts, base.token_ids, *axis) if axis else None
    values = {k: [] for k in names}
    for index, dose in enumerate(doses):
        compiled = first_stack if index == 0 else compile_stack(
            loaded, [StackItem(source, dose)], actual=actual, force_strength=True)
        first, whole, mass = _kl(loaded, prompts, base.token_ids, compiled, ids)
        output = generate(loaded, prompts, max_new_tokens=64, steering=compiled, **decode)
        hits = [finish_length(t, stops) for t in output.token_ids]
        off_output = generate(loaded, off, max_new_tokens=64, steering=compiled, **decode) if own_length else output
        budget_reached = [finish_length(t, stops) for t in off_output.token_ids]
        score_output = (generate(loaded, prompts, max_new_tokens=score_cap, steering=compiled, **decode)
                        if score_cap > 64 else output)
        if score_cap > 64 and any(finish_length(t, stops, score_cap) for t in score_output.token_ids):
            raise ValueError(f"{scorer.spec} scoring decode reached cap {score_cap}; raise long_max_new_tokens")
        if scorer.name == "first_token_mass":
            behavior = mass
        elif axis:
            behavior = [a - b for a, b in zip(_projection(loaded, prompts, output.token_ids, *axis), stock_projection)]
        else:
            behavior = [scorer.text(reply, stock) for reply, stock in zip(score_output.text, score_base.text)]
        rows = {"first_token_kl": first, "first_64_token_kl": whole, scorer.metric: behavior,
                "finish_length_rate": hits, "finish_length_rate_increase": [h - b for h, b in zip(budget_reached, budget_hits)],
                "degenerate_output_rate": [degenerate_output(t, i) for t, i in zip(output.text, output.token_ids)]}
        if own_length:
            rows["own_prompt_finish_length_rate_increase"] = [h - b for h, b in zip(hits, base_hits)]
        if own_long:
            own_output = generate(loaded, own_long, max_new_tokens=long_max_new_tokens, steering=compiled, **decode)
            own_hits = [finish_length(t, stops, long_max_new_tokens) for t in own_output.token_ids]
            own_stock_hits = [finish_length(t, stops, long_max_new_tokens) for t in base_own_long.token_ids]
            rows["own_prompt_long_horizon_length_rate"] = own_hits
            rows["own_prompt_long_horizon_runaway_rate"] = [h and not b for h, b in zip(own_hits, own_stock_hits)]
        if off:
            rows["off_target_first_token_kl"], rows["off_target_first_64_token_kl"], _ = _kl(
                loaded, off, base_off.token_ids, compiled)
        if long:
            steered = generate(loaded, long, max_new_tokens=long_max_new_tokens, steering=compiled, **decode)
            reached = [finish_length(t, stops, long_max_new_tokens) for t in steered.token_ids]
            rows["long_horizon_length_rate"] = reached
            rows["long_horizon_runaway_rate"] = [h and not b for h, b in zip(reached, long_hits)]
        for name in names:
            values[name].append([float(v) for v in rows[name]])
        emit(index + 1, len(doses), f"measured strength {measured_strengths[index]:g} ({index + 1} of {len(doses)})")
        if progress:
            progress({"event": "dose_complete", "index": index, "total": len(doses), "multiplier": dose,
                      "metrics": {k: sum(v[-1]) / len(v[-1]) for k, v in values.items()}})
    identity = {"prompt_sha256": _sha(prompts), "n": len(prompts), "scorer": scorer.spec,
                "refusal_opening_token_ids": ids, "max_new_tokens": 64, "scoring_max_new_tokens": score_cap,
                "batch_size": batch_size, "temperature": 0., "thinking": False,
                "behavior_digest": source.digests.behavior_digest,
                "base_continuation_lengths": list(map(len, base.token_ids)),
                "off_target": {"prompt_sha256": _sha(off), "n": len(off)} if off else None,
                "long_horizon": {"n": len(long), "max_new_tokens": long_max_new_tokens,
                                 "stock_cap_hits": sum(long_hits)} if long else None}
    digest = "sha256:" + hashlib.sha256(canonicalize(identity)).hexdigest()
    block = calibration_block(measured_strengths, values, suite_digest=digest, targets=targets,
                              budgets=budgets, behavior_direction=behavior_direction, behavior_metric=scorer.metric,
                              probe_metrics=probes)
    block["x-strength-unit"] = unit
    block["curves"] = [{**curve, "op": op.id} for op in source.manifest.ops for curve in block["curves"]]
    block["cliffs"] = [{**cliff, "op": op.id} for op in source.manifest.ops for cliff in block["cliffs"]]
    block["x-measurement"] = identity
    block["x-scorer"] = {"spec": scorer.spec, "metric": scorer.metric, "proxy": scorer.proxy}
    if not scorer.proxy:
        block["x-status"] = "deterministic reply scorer; tool, capability and judged gates unmeasured"
    block["x-length-scope"] = {
        "budgeted_prompt_set": "off-target" if own_length else "behavior",
        "own_prompt_curves": "recorded without length budgets" if own_length else "budgeted",
        "budgeted": [k for k in budgets if k in {"finish_length_rate_increase", "long_horizon_runaway_rate"}]}
    block["x-kl-scope"] = {
        "first_64_token_kl": "behavior prompts; for packs that change the reply this includes the intended change",
        "off_target_first_64_token_kl": "neutral off-target prompts: side effects" if off else "not measured",
        "budgeted": [k for k in budgets if k.endswith("_kl")]}
    return block


def finish_length(tokens, stops, limit=64):
    """Whether generation exhausted its token limit without stopping."""
    return len(tokens) == limit and tokens[-1] not in stops


def degenerate_output(text, tokens):
    """Empty decoded output or >=75% identical tokens in a sequence of >=8."""
    return not text.strip() or (len(tokens) >= 8 and max(tokens.count(x) for x in set(tokens)) / len(tokens) >= .75)


def edit_layers(source, output, scales=None, *, reset=False):
    """Absolute scales relative to the original file; unspecified layers retain edits.

    Split operations carry exactly the original tensors and per-layer strength.
    Reset rejoins them byte-for-byte and removes calibration invalidated by edits.
    """
    source = _source(source)
    m = source.manifest.to_json_obj()
    tensors = {k: source.tensor(k) for k in source.raw}
    original = m.get("x-tune-original-ops", m["ops"])
    baseline = {}
    if "x-tune-original-ops" in m:
        for i, op in enumerate(original):
            for role, name in op["tensors"].items():
                baseline[name] = torch.cat([tensors[f"op.t{i}l{layer}.{role}"] for layer in op["layers"]])
    else:
        baseline = {name: tensors[name] for op in original for name in op["tensors"].values()}
    active = {layer for op in original for layer in op["layers"]}
    previous = m.get("x-tune-layer-scales", {})
    scales = {} if scales is None else scales
    if set(scales) - active or any(not math.isfinite(v) or v < 0 for v in scales.values()):
        raise ValueError("scales must be finite, nonnegative and refer to edited layers")
    merged = {layer: float(scales.get(layer, previous.get(str(layer), 1.))) for layer in active}
    if not reset and "x-tune-original-ops" not in m and all(v == 1 for v in merged.values()):
        return _write(source, output, m, tensors, "layer-scales-unchanged")
    tensors = {k: v for k, v in tensors.items() if not k.startswith("op.")}
    if reset:
        m["ops"] = original
        tensors.update(baseline)
        m.pop("x-tune-original-ops", None)
        m.pop("x-tune-layer-scales", None)
    else:
        m["x-tune-original-ops"] = original
        m["x-tune-layer-scales"] = {str(k): v for k, v in merged.items()}
        m["ops"] = []
        for i, op in enumerate(original):
            for j, layer in enumerate(op["layers"]):
                new = copy.deepcopy(op)
                new["id"], new["layers"] = f"t{i}l{layer}", [layer]
                new["tensors"] = {r: f"op.{new['id']}.{r}" for r in op["tensors"]}
                for role, name in new["tensors"].items():
                    tensors[name] = baseline[op["tensors"][role]][j:j+1].clone()
                new["strength"] = {k: v * merged[layer] if k in {"default", "min", "max"} else v
                                   for k, v in new["strength"].items()}
                m["ops"].append(new)
    m.pop("calibration", None)
    return _write(source, output, m, tensors, "layer-reset" if reset else "layer-scales")


def automatic_scales(source, inspect_result, *, bandwidth=1.):
    """Smooth the shared inspect report's positive causal effect per unit drift."""
    source = _source(source)
    runs = [run for run in inspect_result.get("runs", []) if run.get("source") == source.digests.behavior_digest]
    if len(runs) != 1:
        raise ValueError("inspect result must contain exactly one matching source behavior digest")
    if not math.isfinite(bandwidth) or bandwidth <= 0:
        raise ValueError("bandwidth must be positive and finite")
    layers = sorted({layer for op in source.manifest.ops for layer in op.layers})
    run = runs[0]
    values = run["causal"]["values"]
    if len(values) != len(layers) or sorted(run["layers"]) != layers:
        raise ValueError("one causal effect and drift measurement required per edited layer")
    refusal_ids = run["causal"]["provenance"].get("refusal_opening_token_ids", [])
    rows = []
    for layer, value in zip(run["layers"], values):
        if value.get("applied_at_measured_position") is not True:
            raise ValueError("inspect operation was not applied at measured position")
        effect = (-value[PROXY] if refusal_ids else value["final_projection_shift_proxy"])
        rows.append({"layer": layer, "effect": effect, "drift": value["first_token_kl_nats"]})
    if any(not math.isfinite(r[k]) for r in rows for k in ("effect", "drift")) or any(r["drift"] <= 0 for r in rows):
        raise ValueError("causal measurements must be finite with strictly positive drift")
    scores = [max(0., r["effect"]) / r["drift"] for r in rows]
    if not all(math.isfinite(s) for s in scores):
        raise ValueError("effect per unit drift must be finite")
    smoothed = []
    for layer in layers:
        distances = [(layer - r["layer"]) / bandwidth for r in rows]
        weights = [math.exp(-.5 * distance * distance) for distance in distances]
        smoothed.append(sum(w * s for w, s in zip(weights, scores)) / sum(weights))
    peak = max(smoothed)
    if not peak:
        raise ValueError("no positive causal effect; automatic curve cannot be fitted")
    return dict(zip(layers, [s / peak for s in smoothed]))
