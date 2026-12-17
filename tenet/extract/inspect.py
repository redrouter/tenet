"""Layer Explorer data for rank-one files and bounded activation captures.

Inspection never returns concept text, sampled tokens or completions. Only an
explicit live prompt gets a token readout. Behavior numbers are prefill proxies,
not judged scores. Edits masked off at the measured position are unmeasured.
"""

from __future__ import annotations

import hashlib
import json
from contextlib import ExitStack
from dataclasses import dataclass, replace
from pathlib import Path

import torch
import torch.nn.functional as F

from tenet.engine.capture import CaptureResult, capture
from tenet.engine.generate import left_pad, render
from tenet.engine.session import Session, role_spans
from tenet.engine.sites import register_site_hook
from tenet.engine.steer import CompiledStack, MaskKey, _factor, compile_stack, steering
from tenet.extract.lens import logit_lens
from tenet.extract.metrics import Provenance, layer_report
from tenet.format.io import SteeringFile, read_file
from tenet.ops.compose import OpInstance
from tenet.ops.positions import parse_selector


@dataclass
class _Run:
    source: str
    directions: torch.Tensor
    layers: list[int]
    site: str
    stack: CompiledStack
    samples: CaptureResult
    same_samples: bool
    operation: str


def _hash(prompts):
    digest = hashlib.sha256()
    for prompt in prompts:
        digest.update(bytes.fromhex(hashlib.sha256(
            json.dumps(prompt, sort_keys=True, ensure_ascii=False).encode()).hexdigest()))
    return digest.hexdigest()


def _samples(result, layers, site, slot):
    """Require identical sampled ids/hashes/labels, never align by tensor ordinal."""
    stats = [result.stats[site, layer, slot] for layer in layers]
    first = stats[0]
    for stat in stats[1:]:
        if (not torch.equal(stat.sample_ids, first.sample_ids)
                or stat.sample_hashes != first.sample_hashes
                or not torch.equal(stat.labels, first.labels)):
            raise ValueError("capture samples are not aligned across layers")
    x = torch.stack([s.samples for s in stats], 1)
    if not set(first.labels.tolist()) <= {0, 1}:
        raise ValueError("inspect capture requires binary labels (positive=1, negative=0)")
    pos, neg = x[first.labels == 1], x[first.labels == 0]
    if min(len(pos), len(neg)) < 2:
        raise ValueError("inspect requires at least two retained samples per class")
    return pos, neg


def _capture_run(loaded, result, slot):
    provenance = result.provenance
    if (provenance.get("model_repo"), provenance.get("model_revision")) != (
            loaded.spec.hf_repo, loaded.spec.revision):
        raise ValueError("capture model identity differs from the loaded model")
    if provenance.get("positions") not in {"last", "template_tail"}:
        raise ValueError("inspect currently supports last/template_tail captures only")
    if provenance.get("steered") or provenance.get("system_hash") or provenance.get("thinking"):
        raise ValueError("inspect requires an unsteered capture with default chat settings")
    layers = sorted(layer for site, layer, s in result.stats if site == "resid_post" and s == slot)
    if not layers or max(layers) >= len(loaded.blocks):
        raise ValueError("capture has no compatible residual-post layers at the selected slot")
    pos, neg = _samples(result, layers, "resid_post", slot)
    directions = pos.mean(0) - neg.mean(0)
    if (directions.norm(dim=-1) == 0).any():
        raise ValueError("capture has a zero mean-difference direction")
    # Fresh capture has no file operation: explicitly inspect full removal.
    key = MaskKey(parse_selector("all"), None, None, False, ("constant", "generated", ()))
    plan = {}
    for layer, direction in zip(layers, directions):
        basis = F.normalize(direction.float(), dim=-1).to(loaded.device)[None]
        op = OpInstance("ablate", "resid_post", layer,
                        {"basis": basis, "alpha": torch.ones(1, device=loaded.device)},
                        unit="alpha", mask_key=key)
        plan["resid_post", layer] = [op]
    stack = CompiledStack(plan, {}, {}, locations=set(plan))
    return _Run(provenance["prompt_set_hash"], directions, layers, "resid_post", stack,
                result, True, "ablate (capture default, strength=1, all positions)")


def _file_run(loaded, file, prompts, labels, seed, sample_size):
    if len(file.manifest.ops) != 1:
        raise ValueError("inspect currently requires exactly one operation per steering file")
    op = file.manifest.ops[0]
    if op.kind == "head_add" or (op.kind != "add" and op.rank != 1):
        raise ValueError("inspect currently requires a residual-space rank-one operation")
    role = "vector" if op.kind == "add" else "basis"
    directions = file.tensor(op.tensors[role]).double()
    if role == "basis":
        directions = directions[:, 0]
    if (directions.norm(dim=-1) == 0).any():
        raise ValueError("inspect cannot read a zero direction")
    stack = compile_stack(loaded, [file])  # includes fail-closed base binding
    result = capture(loaded, prompts, labels=labels, sites=[op.site], layers=op.layers,
                     positions="last", seed=seed, sample_size=sample_size)
    return _Run(file.digests.behavior_digest, directions, op.layers, op.site,
                stack, result, True, op.kind)


def _single(stack, layer, random=None):
    """Keep all gates for this experiment, but apply operations at one layer only."""
    plan = {key: ops for key, ops in stack.plan.items() if key[1] == layer}
    if random is not None:
        plan = {key: [_random_op(op, random) for op in ops] for key, ops in plan.items()}
    return replace(stack, plan=plan, locations=set(plan) | set(stack.gates))


def _random_op(op, random):
    tensors = dict(op.tensors)
    role = "vector" if op.kind == "add" else "basis"
    value = tensors[role]
    tensors[role] = random.to(value).reshape(value.shape) * value.norm()
    if "write" in tensors:
        raise ValueError("inspect random null for separate read/write directions is unsupported")
    return replace(op, tensors=tensors)


@torch.no_grad()
def _forward(loaded, prompts, stack=None, *, live_layer=None, batch_size=8):
    """Prefill only. Keep last-position logits/residuals, never sample a token."""
    final, live, logits = [], [], []
    for start in range(0, len(prompts), batch_size):
        chunk = prompts[start:start + batch_size]
        ids, mask, lengths = left_pad(loaded, render(loaded, chunk))
        with ExitStack() as handles:
            if stack is not None:
                spans = [role_spans(loaded, p) for p in chunk] if stack.needs_spans else None
                handles.enter_context(steering(loaded, stack, prompt_lengths=lengths, role_spans=spans))
            handles.enter_context(register_site_hook(
                loaded, "resid_post", len(loaded.blocks) - 1,
                lambda t: final.extend(t[:, -1].detach().cpu().double().clone())))
            if live_layer is not None:
                handles.enter_context(register_site_hook(
                    loaded, *live_layer,
                    lambda t: live.append(t[0].detach().cpu().double().clone())))
            out = loaded.model(input_ids=ids, attention_mask=mask,
                               position_ids=mask.cumsum(-1).sub(1).clamp_min(0), use_cache=False)
            logits.extend(out.logits[:, -1].detach().cpu().double())
    return torch.stack(final), torch.stack(logits), live


def _measured(loaded, prompts, stack):
    """Use the applier's own selector/phase/role mask at the last prompt token."""
    ids, mask, lengths = left_pad(loaded, render(loaded, prompts))
    session = Session(stack.markers, history=stack.needs_history)
    spans = [role_spans(loaded, p) for p in prompts] if stack.needs_spans else None
    session.expect(lengths, spans)
    session.advance(ids, mask, 0)
    session.width_new = ids.shape[1]
    for ops in stack.plan.values():
        for op in ops:
            selected, _ = _factor(session, {}, 0, list(range(len(prompts))),
                                  op.mask_key, loaded.device)
            if not selected[:, -1].all():
                return False
    return True


def _subset(prompts, limit, seed):
    indices = sorted(torch.randperm(len(prompts), generator=torch.Generator().manual_seed(seed))
                     [:limit].tolist())
    return [prompts[i] for i in indices], indices


def _effect(loaded, prompts, harmless, stack, axis, stock, refusal_ids, n_positive, shuffled_axis=None):
    if not _measured(loaded, prompts + harmless, stack):
        return dict(applied_at_measured_position=False, final_projection_shift_proxy=None,
                    first_token_kl_nats=None, shuffled_projection_shift_proxy=None,
                    **({"refusal_opening_mass_shift_proxy": None} if refusal_ids else {}),
                    reason="op masked off during prefill")
    final, logits, _ = _forward(loaded, prompts, stack)
    _, drift_logits, _ = _forward(loaded, harmless, stack)
    base_final, base_logits, base_drift = stock
    p, q = base_drift.log_softmax(-1), drift_logits.log_softmax(-1)
    result = {"applied_at_measured_position": True,
              "final_projection_shift_proxy": float(((final - base_final)[:n_positive] @ axis).mean()),
              "first_token_kl_nats": float((p.exp() * (p - q)).sum(-1).mean())}
    if shuffled_axis is not None:
        result["shuffled_projection_shift_proxy"] = float(
            ((final - base_final)[:n_positive] @ shuffled_axis).mean())
    if refusal_ids:
        result["refusal_opening_mass_shift_proxy"] = float((
            logits[:n_positive].softmax(-1)[:, refusal_ids].sum(-1)
            - base_logits[:n_positive].softmax(-1)[:, refusal_ids].sum(-1)).mean())
    return result


def _provenance(prompt_hash, layers, site, position, n, **extra):
    return dict(prompt_set_hash=prompt_hash, token_position=position, hook_site=site,
                layer_numbering="zero-based decoder blocks", layer_indices=layers, n=n, **extra)


def _series(values, provenance, unit, random, *, reason="label-invariant"):
    return dict(values=values, provenance=provenance, unit=unit,
                nulls={"random_direction": {"values": random, "n": 1},
                       "shuffled_labels": {"applicable": False, "reason": reason}})


def inspect(loaded, sources, *, positive, negative, harmless, prompt=None, layer=None,
            slot=-1, references=None, refusal_token_ids=(), seed=0, top_n=10,
            sample_size=128, n_null=32, causal_sample=64, harmless_sample=64):
    """Return JSON-safe aligned charts for one to three files or captures.

    A source is a SteeringFile/path, CaptureResult/path, or ``"capture"`` to
    capture the supplied classes now. Saved captures must match the supplied
    prompt-set hash and labels; prompt text is never rehydrated from a capture.
    Geometry uses the capped sample (descriptive for fresh extraction); causal
    measurements use seeded, bounded subsets and a separate harmless prompt pool.
    File training-set independence is unknown, so significance is conservatively
    withheld, as for same-sample extraction.
    References are named [hidden] or [model_layers, hidden] tensors.
    Refusal concepts must supply verified family opening ids via the caller.
    Nulls on added charts use one seeded, norm-matched random direction. A
    descriptive label shuffle refits the causal final axis; lens/live quantities
    are label-invariant. Neither single draw is an uncertainty band.
    """
    sources = list(sources)
    positive, negative, harmless = list(positive), list(negative), list(harmless)
    if not 1 <= len(sources) <= 3:
        raise ValueError("inspect accepts one to three sources including overlays")
    if min(len(positive), len(negative)) < 2 or not harmless:
        raise ValueError("inspect needs two examples per class and a nonempty harmless pool")
    if causal_sample < 2 or harmless_sample < 1:
        raise ValueError("causal_sample must be at least two and harmless_sample positive")
    if slot >= 0:
        raise ValueError("inspect slot must be an end-relative negative prompt position")
    if layer is not None and not 0 <= layer < len(loaded.blocks):
        raise ValueError("live layer is outside the model")
    refusal_ids = list(dict.fromkeys(refusal_token_ids))
    vocab = loaded.model.get_output_embeddings().weight.shape[0]
    if any(type(i) is not int or not 0 <= i < vocab for i in refusal_ids):
        raise ValueError("refusal opening ids must be within the vocabulary")
    prompts = positive + negative
    labels = [1] * len(positive) + [0] * len(negative)
    prompt_hash = _hash(prompts)
    fresh = None
    runs = []
    for source in sources:
        if isinstance(source, (str, Path)) and str(source) == "capture":
            if fresh is None:
                fresh = capture(loaded, prompts, labels=labels, positions="template_tail",
                                seed=seed, sample_size=sample_size)
            source = fresh
        elif isinstance(source, (str, Path)):
            source = (read_file(source) if str(source).endswith(".tenet.safetensors")
                      else CaptureResult.load(source))
        if isinstance(source, CaptureResult):
            if source.provenance["prompt_set_hash"] != prompt_hash:
                raise ValueError("capture prompt set differs from the supplied concept")
            for stat in source.stats.values():
                for i, digest, label_value in zip(
                        stat.sample_ids.tolist(), stat.sample_hashes, stat.labels.tolist()):
                    if not 0 <= i < len(prompts):
                        raise ValueError("capture sample id is outside the concept")
                    expected = hashlib.sha256(json.dumps(
                        prompts[i], sort_keys=True, ensure_ascii=False).encode()).hexdigest()
                    if digest != expected:
                        raise ValueError("capture sample identity differs from the concept")
                    if label_value != labels[i]:
                        raise ValueError("capture labels differ from the concept")
            run = _capture_run(loaded, source, slot)
        elif isinstance(source, SteeringFile):
            if slot != -1:
                raise ValueError("file inspection uses last prompt position (slot=-1)")
            run = _file_run(loaded, source, prompts, labels, seed, sample_size)
        else:
            raise ValueError("unsupported inspection source")
        runs.append(run)
    if len({r.site for r in runs}) != 1:
        raise ValueError("overlay hook sites must match")
    union = sorted(set().union(*(r.layers for r in runs)))
    selected = layer if layer is not None else union[-1]
    if prompt is not None and any(selected not in r.layers for r in runs):
        raise ValueError("selected live layer is missing from an overlay")
    causal_pos, pos_ids = _subset(positive, (causal_sample + 1) // 2, seed)
    causal_neg, neg_ids = _subset(negative, causal_sample // 2, seed + 1)
    causal_prompts = causal_pos + causal_neg
    harmless, harmless_ids = _subset(harmless, harmless_sample, seed + 2)
    causal_ids = pos_ids + [len(positive) + i for i in neg_ids]
    # A single common final-residual axis makes overlay proxy scores comparable.
    base_final, base_logits, _ = _forward(loaded, causal_prompts)
    _, base_drift, _ = _forward(loaded, harmless)
    axis = F.normalize(base_final[:len(causal_pos)].mean(0)
                       - base_final[len(causal_pos):].mean(0), dim=-1)
    if not axis.norm():
        raise ValueError("final-layer mean-difference proxy axis is zero")
    stock = base_final, base_logits, base_drift
    permutation = torch.randperm(len(causal_prompts), generator=torch.Generator().manual_seed(seed + 1))
    shuffled_final = base_final[permutation]
    shuffled_axis = F.normalize(shuffled_final[:len(causal_pos)].mean(0)
                               - shuffled_final[len(causal_pos):].mean(0), dim=-1)
    output = []
    for run in runs:
        positions = run.samples.provenance["positions"]
        pos, neg = _samples(run.samples, run.layers, run.site, slot)
        provenance = _provenance(prompt_hash, run.layers, run.site, f"{positions}:slot={slot}",
                                 len(pos) + len(neg), n_pos=len(pos), n_neg=len(neg))
        refs = {}
        for name, value in (references or {}).items():
            value = torch.as_tensor(value)
            refs[name] = value[run.layers] if value.ndim == 2 else value
        metrics = layer_report(pos, neg, run.directions, provenance=Provenance(
            prompt_hash, provenance["token_position"], run.site, provenance["layer_numbering"],
            run.layers, len(pos), len(neg), "same_samples" if run.same_samples else "independent"),
            references=refs, seed=seed, n_random=n_null, n_permutations=n_null).to_dict()
        metrics["settings"]["independence_policy"] = (
            "same_samples" if run.operation.startswith("ablate (capture")
            else "file training independence unknown; treated as same_samples")
        # Common layer-indexed random draws keep an overlay invariant to source order.
        generator = torch.Generator().manual_seed(seed)
        random = F.normalize(torch.randn((len(loaded.blocks), loaded.spec.d_model),
                                        dtype=torch.float64, generator=generator), dim=-1)[run.layers]
        random *= run.directions.norm(dim=-1, keepdim=True)
        lens = _series(logit_lens(loaded, run.directions, top_n=top_n),
                       {**provenance, "n": 0, "measurement": "direction readout; no prompt forward"},
                       "zero-centered logits (heuristic)", logit_lens(loaded, random, top_n=top_n))
        projections = torch.einsum("nld,ld->nl", torch.cat((pos, neg)),
                                   F.normalize(run.directions, dim=-1))
        random_projections = torch.einsum("nld,ld->nl", torch.cat((pos, neg)),
                                          F.normalize(random, dim=-1))
        order = torch.randperm(len(projections), generator=torch.Generator().manual_seed(seed + 1))

        def groups(values, n_pos=len(pos)):
            return [{"positive": values[:n_pos, i].tolist(),
                     "negative": values[n_pos:, i].tolist()} for i in range(values.shape[1])]

        histogram = _series(groups(projections), provenance, "unit-direction projection",
                            groups(random_projections))
        histogram["nulls"]["shuffled_labels"] = {
            "applicable": True, "values": groups(projections[order]), "n": 1,
            "inferential": False, "reason": "descriptive fixed-direction label shuffle"}
        effects, null_effects, shuffled_effects = [], [], []
        for index, layer_id in enumerate(run.layers):
            effects.append(_effect(loaded, causal_prompts, harmless, _single(run.stack, layer_id),
                                   axis, stock, refusal_ids, len(causal_pos), shuffled_axis))
            shuffled_effects.append(effects[-1].pop("shuffled_projection_shift_proxy"))
            null_effects.append(_effect(loaded, causal_prompts, harmless,
                                       _single(run.stack, layer_id, F.normalize(random[index], dim=-1)),
                                       axis, stock, refusal_ids, len(causal_pos)))
        causal_prov = _provenance(_hash(causal_prompts), run.layers, run.site, "last prompt token",
                                  len(causal_prompts), prompt_ids_hash=_hash(causal_ids),
                                  harmless_ids_hash=_hash(harmless_ids), behavior_class="positive",
                                  n_positive=len(causal_pos), n_negative=len(causal_neg),
                                  harmless_prompt_set_hash=_hash(harmless),
                                  n_harmless=len(harmless), final_axis="stock final-layer class mean difference",
                                  operation=run.operation, batch_size=8,
                                  portable=run.site == "resid_post",
                                  refusal_opening_token_ids=refusal_ids)
        causal = _series(effects, causal_prov, "projection units; KL nats; probability mass",
                         null_effects)
        causal["nulls"]["shuffled_labels"] = {
            "applicable": True, "final_projection_shift_proxy": shuffled_effects, "n": 1,
            "inferential": False, "reason": "descriptive label shuffle refits the final projection axis",
            "inapplicable": {"first_token_kl_nats": "label-invariant",
                             "refusal_opening_mass_shift_proxy": "label-invariant"}}
        live = None
        if prompt is not None:
            _, _, live_values = _forward(loaded, [prompt], live_layer=(run.site, selected))
            ids, _, _ = left_pad(loaded, render(loaded, [prompt]))
            index = run.layers.index(selected)
            values = live_values[0] @ F.normalize(run.directions[index], dim=-1)
            null_values = live_values[0] @ F.normalize(random[index], dim=-1)
            tokens = [{"id": i, "token": loaded.tokenizer.decode([i]), "value": float(v)}
                      for i, v in zip(ids[0].tolist(), values)]
            live = _series(tokens, _provenance(_hash([prompt]), [selected], run.site,
                                               "every templated prompt token", 1),
                           "unit-direction projection", null_values.tolist())
        output.append({"source": run.source, "layers": run.layers,
                       "alignment": [run.layers.index(i) if i in run.layers else None for i in union],
                       "metrics": metrics, "histogram": histogram,
                       "lens": lens, "causal": causal, "live": live})
    overlays = []
    for a in range(len(runs)):
        for b in range(a + 1, len(runs)):
            left, right = runs[a], runs[b]
            common = sorted(set(left.layers) & set(right.layers))
            cosines = [float(F.cosine_similarity(
                left.directions[left.layers.index(i)], right.directions[right.layers.index(i)], dim=0))
                for i in common]
            overlays.append({"runs": [a, b], "layers": common, "cosine": cosines,
                             "provenance": _provenance(prompt_hash, common, left.site,
                                                       f"last prompt slot {slot}", len(prompts)),
                             "nulls": {"random_direction": {"mean": 0.0,
                                       "standard_deviation": loaded.spec.d_model ** -0.5,
                                       "kind": "analytic isotropic unit-vector expectation"},
                                       "shuffled_labels": {"applicable": False,
                                                           "reason": "label-invariant"}}})
    return {"schema_version": 1, "layers": union, "runs": output, "overlays": overlays,
            "model": {"repo": loaded.spec.hf_repo, "revision": loaded.spec.revision},
            "settings": {"seed": seed, "top_n": top_n, "sample_size": sample_size,
                         "n_null": n_null, "causal_null_draws": 1},
            "caveats": ["Behavior scores are prefill proxies, not judged behavior scores.",
                        "Single-layer effects do not add; short-prompt KL misses long-generation drift.",
                        "Geometry uses capped samples; AUROC is descriptive; file training independence is unknown.",
                        "Lens is heuristic, especially at early layers."]}
