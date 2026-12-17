"""Quantization parity of one steering file on one base; bf16 is the reference.

The bf16 engine base is the reference. Engine variants are measured in process; a separate
runtime (llama.cpp) writes a directory that :func:`ingest_external` reads: ``meta.json``
(``n_vocab``, ``probe_layers``, ``identity``); ``<arm>/<id>.f32``, float32 logits with row
``j`` predicting token ``j`` of the reference arm's continuation; ``<arm>/generated.json``,
``{id: greedy ids through the first stop}``; ``probe.f32``, unsteered final-token resid_post
rows ``[probes, len(probe_layers), d_model]`` for the stored ``fp.probe_tokens``.
Only ids, token ids, scores and aggregates are written; prompts stay in the benign set.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch

from .stats import paired_bootstrap

ARMS = ("stock", "steered")
WIDTH = 64
_ID = re.compile(r"^[A-Za-z0-9._-]+$")
DEFINITION = (
    "Per item and arm (stock, steered): kl64 = KL(bf16 || variant) in nats, mean over the first "
    "min(64, n) positions of the bf16 arm's own greedy continuation teacher-forced under the variant "
    "(as tenet.eval.kl); kl1 = position 0. score = the concept scorer on the arm's own greedy "
    "reply; effect = steered - stock under one variant; retention = mean variant effect / mean bf16 "
    "effect. Intervals: paired bootstrap over items. An axis without a threshold is not_judged.")


@dataclass(frozen=True)
class Thresholds:
    """Pass/fail limits. None leaves an axis ``not_judged``; no default claims a pass."""
    max_kl64_stock: float | None = None
    max_kl64_steered: float | None = None
    min_retention: float | None = None


def _file(file):
    from tenet.format.io import read_file
    return file if hasattr(file, "tensor") else read_file(file)


def _scorer(file, spec=None):
    """The scorer named by the work directory, else the file's bundled concept's own."""
    from tenet.concepts.registry import load_concept
    from tenet.concepts.scorers import default_scorer, parse_scorer
    if spec is None:
        concept = file.manifest.provenance.method.params["concept"]["name"]
        spec = default_scorer(load_concept(concept))
    scorer = parse_scorer(spec)
    if scorer.proxy:
        raise ValueError(f"scorer {spec!r} is not a text scorer; parity needs a text behavior score")
    return scorer


def _write(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def _scores(scorer, texts):
    return {"stock": [scorer.text(t) for t in texts["stock"]],
            "steered": [scorer.text(t, s) for t, s in zip(texts["steered"], texts["stock"], strict=True)]}


# Probe metrics as tenet.format.fingerprint defines them, from any fresh values.
def probe_errors(file, fresh):
    """Per op: largest coordinate and norm errors relative to the stored norm, and sign agreement."""
    from tenet.format.fingerprint import SIGN_FLOOR
    file, result = _file(file), {}
    for op in file.manifest.ops:
        coords, norms = (file.tensor(f"fp.{k}.{op.id}").float() for k in ("coords", "resid_norms"))
        c, n = fresh[f"fp.coords.{op.id}"].float(), fresh[f"fp.resid_norms.{op.id}"].float()
        if c.shape != coords.shape or n.shape != norms.shape:
            raise ValueError(f"fresh probe values for op {op.id!r} have the wrong shape")
        if not all(t.isfinite().all() for t in (coords, norms, c, n)):
            raise ValueError("fingerprint_bad_tensor: expected finite probe values")
        scale = norms.clamp_min(1e-12)
        counted = coords.abs() >= SIGN_FLOOR * scale[..., None]
        agree = (c.sign() == coords.sign())[counted]
        result[op.id] = {"max_coord_rel": ((c - coords).norm(dim=-1) / scale).max().item(),
                         "max_norm_rel": ((n - norms).abs() / scale).max().item(),
                         "sign_agree": agree.float().mean().item() if agree.numel() else None,
                         "sign_counted": int(counted.sum())}
    return result


def probe_findings(errors, rel, sign_agree):
    """The verify_fingerprint decision on precomputed errors: finding codes, empty when accepted."""
    codes = []
    for values in errors.values():
        if any(not math.isfinite(values[k]) or not values[k] <= rel
               for k in ("max_coord_rel", "max_norm_rel")):
            codes.append("fingerprint_relative_mismatch")
        agree = values["sign_agree"]
        if agree is not None and (not math.isfinite(agree) or not agree >= sign_agree):
            codes.append("fingerprint_sign_mismatch")
    return codes


def fresh_from_activations(file, layers, activations):
    """Probe values from external resid_post rows ``[probes, len(layers), d_model]``."""
    from tenet.format.fingerprint import _basis
    file, fresh = _file(file), {}
    index = {layer: i for i, layer in enumerate(layers)}
    for op in file.manifest.ops:
        if op.site != "resid_post" or op.kind not in ("add", "ablate", "clamp"):
            raise NotImplementedError(f"external probes support resid_post add/ablate/clamp ops, not "
                                      f"{op.kind} at {op.site}")
        coords, norms = [], []
        for i, layer in enumerate(op.layers):
            if layer not in index:
                raise ValueError(f"external probes did not capture layer {layer}")
            rows = activations[:, index[layer]].float()
            mean = file.tensor(op.tensors["ref_mean"])[i].float() if "ref_mean" in op.tensors else 0
            coords.append((rows - mean) @ _basis(file, op, i).T)
            norms.append(rows.norm(dim=-1))
        fresh[f"fp.coords.{op.id}"], fresh[f"fp.resid_norms.{op.id}"] = torch.stack(coords), torch.stack(norms)
    return fresh


def with_fingerprint(loaded, file, out, *, rel, sign_agree, probes=8):
    """Copy binding quantized derivatives through probes measured on the exact bound base.

    ``rel`` and ``sign_agree`` are the producer's declared tolerance, not a claim about any format."""
    from tenet.format.binding import actual_binding, verify_binding
    from tenet.format.fingerprint import build_fingerprint
    from tenet.format.io import write_file
    file = _file(file)
    if findings := verify_binding(file.manifest.binding, actual_binding(loaded)):
        raise ValueError(f"probes must be measured on the bound base: {[f.code for f in findings]}")
    manifest = file.manifest.to_json_obj()
    manifest["binding"]["derivatives"] = {"policy": "fingerprint",
                                          "tolerance": {"rel": rel, "sign_agree": sign_agree}}
    tensors = {name: file.tensor(name) for name in file.raw if not name.startswith("fp.")}
    tensors.update(build_fingerprint(loaded, file, probes=probes))
    return write_file(out, manifest, tensors)


def _prompt_ids(loaded, items):
    from tenet.engine.generate import render
    return [loaded.tokenizer.encode(t, add_special_tokens=False)
            for t in render(loaded, list(items.values()), thinking=False)]


def _gate(loaded, file):
    """Findings with the probes run; compile_stack gets the probe result only after they pass."""
    from tenet.engine.steer import compile_stack
    from tenet.format.binding import actual_binding, verify_binding
    actual = actual_binding(loaded)
    findings = [f.code for f in verify_binding(file, actual)]
    stack = None if findings else compile_stack(loaded, [file], actual=replace(actual, fingerprint_findings=()))
    return actual, findings, stack


def build_reference(loaded, file, items, work, *, batch_size=8, max_new_tokens=WIDTH, scorer=None):
    """Generate both bf16 arms greedily, spool their log-probs and record scores and ids."""
    from tenet.engine.generate import generate
    file, work = _file(file), Path(work)
    if not items or max_new_tokens < 1 or not all(isinstance(k, str) and _ID.fullmatch(k) for k in items):
        raise ValueError("need items with ids of letters, digits, '.', '_' or '-', and max_new_tokens >= 1")
    _, findings, stack = _gate(loaded, file)
    if findings:
        raise ValueError(f"the file does not bind to the reference base: {findings}")
    keys, tokens, texts = list(items), {}, {}
    for arm in ARMS:
        out = generate(loaded, [items[k] for k in keys], max_new_tokens=max_new_tokens, temperature=0.0,
                       batch_size=batch_size, return_logits=True,
                       steering=stack if arm == "steered" else None)
        for key, logits in zip(keys, out.logits, strict=True):
            path = work / "logprobs" / arm / f"{key}.pt"
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(torch.stack([p.log_softmax(-1) for p in logits]), path)
        tokens[arm], texts[arm] = out.token_ids, out.text
    scorer = _scorer(file, scorer)
    scores = _scores(scorer, texts)
    prompt_ids = _prompt_ids(loaded, items)
    reference = {
        "behavior_digest": file.digests.behavior_digest, "scorer": scorer.spec,
        "base": {"repo": loaded.spec.hf_repo, "revision": loaded.spec.revision, "dtype": str(loaded.dtype)},
        "decoding": {"temperature": 0.0, "max_new_tokens": max_new_tokens, "thinking": False},
        "stop_ids": loaded.adapter.stop_token_ids(loaded.tokenizer),
        "items": {k: {"prompt_ids": prompt_ids[i],
                      **{arm: {"tokens": tokens[arm][i], "score": scores[arm][i]} for arm in ARMS}}
                  for i, k in enumerate(keys)},
    }
    _write(work / "reference.json", reference)
    return reference


def _reference(work, file):
    reference = json.loads((Path(work) / "reference.json").read_text())
    if reference["behavior_digest"] != file.digests.behavior_digest:
        raise ValueError("the work directory's reference was built for another steering file")
    return reference


def _record(work, name, record):
    if not _ID.fullmatch(name):
        raise ValueError("variant names use letters, digits, '.', '_' or '-'")
    _write(Path(work) / "variants" / f"{name}.json", {"name": name, **record})
    return record


def measure_loaded(loaded, file, work, name, items, *, identity, batch_size=8):
    """Gate an engine variant through the binding check; if accepted, measure it on ``items``."""
    from tenet.engine.generate import generate
    from tenet.eval.kl import _score
    from tenet.format.fingerprint import build_fingerprint
    file, work = _file(file), Path(work)
    reference = _reference(work, file)
    actual, findings, stack = _gate(loaded, file)
    try:  # raw errors for the record; a base the probes cannot run on has none
        errors = probe_errors(file, build_fingerprint(loaded, file, probes=file.tensor("fp.probe_tokens").shape[0]))
    except (ValueError, RuntimeError, IndexError):
        errors = None
    identity = {**identity, "quantized": actual.quantized, "weights_digest": actual.weights_digest}
    record = {"status": "measured" if not findings else "refused", "backend": "transformers", "identity": identity,
              "binding": {"accepted": not findings, "findings": findings, "probe_errors": errors}}
    if findings:
        return _record(work, name, record)
    keys = list(reference["items"])
    if list(items) != keys or _prompt_ids(loaded, items) != [reference["items"][k]["prompt_ids"] for k in keys]:
        raise ValueError("items do not render to the reference's prompt tokens")
    prompts = [items[k] for k in keys]
    rows, texts = {k: {} for k in keys}, {}
    for arm in ARMS:
        steering = stack if arm == "steered" else None
        for start in range(0, len(keys), batch_size):
            chunk = keys[start:start + batch_size]
            source = [torch.load(work / "logprobs" / arm / f"{k}.pt", weights_only=True) for k in chunk]
            values = _score(loaded, steering, [items[k] for k in chunk],
                            [reference["items"][k][arm]["tokens"] for k in chunk], False, source)
            for key, kl in zip(chunk, values, strict=True):
                rows[key][arm] = {"kl1": kl[0].item(), "kl64": kl[:WIDTH].mean().item()}
        out = generate(loaded, prompts, temperature=0.0, batch_size=batch_size,
                       max_new_tokens=reference["decoding"]["max_new_tokens"], steering=steering)
        texts[arm] = out.text
    return _record(work, name, {**record, "items": _with_scores(rows, keys, _scorer(file, reference["scorer"]), texts)})


def _with_scores(rows, keys, scorer, texts):
    scores = _scores(scorer, texts)
    return {key: {arm: {**rows[key][arm], "score": scores[arm][i]} for arm in ARMS} for i, key in enumerate(keys)}


def ingest_external(file, work, name, directory, tokenizer):
    """Turn a separate runtime's logits, greedy ids and probe rows into a variant record."""
    from tenet.eval.kl import _logprob_kl
    file, work, directory = _file(file), Path(work), Path(directory)
    reference = _reference(work, file)
    meta = json.loads((directory / "meta.json").read_text())
    tolerance = getattr(file.manifest.binding.derivatives, "tolerance", None)
    rel, sign = getattr(tolerance, "rel", None), getattr(tolerance, "sign_agree", None)
    errors = None
    if (rel is None or sign is None or not math.isfinite(rel) or rel <= 0
            or not math.isfinite(sign) or not 0 <= sign <= 1):
        findings = ["fingerprint_tolerance_required"]
    else:
        probes = file.tensor("fp.probe_tokens").shape[0]
        shape = (probes, len(meta["probe_layers"]), file.manifest.binding.dims.d_model)
        activations = torch.from_numpy(np.fromfile(directory / "probe.f32", dtype=np.float32).reshape(shape))
        if not activations.isfinite().all():
            findings = ["fingerprint_bad_tensor"]
        else:
            errors = probe_errors(file, fresh_from_activations(file, meta["probe_layers"], activations))
            findings = probe_findings(errors, rel, sign)
    record = {"status": "measured" if not findings else "refused", "backend": "external", "identity": meta["identity"],
              "binding": {"accepted": not findings, "findings": findings, "probe_errors": errors,
                          "check": "probe metrics only, computed from the runtime's resid_post rows"}}
    if findings:
        return _record(work, name, record)
    keys, vocab = list(reference["items"]), meta["n_vocab"]
    rows, texts = {k: {} for k in keys}, {}
    for arm in ARMS:
        generated = json.loads((directory / arm / "generated.json").read_text())
        texts[arm] = [tokenizer.decode(generated[k], skip_special_tokens=True) for k in keys]
        for key in keys:
            source = torch.load(work / "logprobs" / arm / f"{key}.pt", weights_only=True)
            if source.shape[-1] != vocab:
                raise ValueError(f"external vocabulary {vocab} differs from the reference's {source.shape[-1]}")
            logits = torch.from_numpy(np.fromfile(directory / arm / f"{key}.f32", dtype=np.float32)).reshape(-1, vocab)
            if logits.shape[0] != source.shape[0]:
                raise ValueError(f"external logits for {key!r} cover {logits.shape[0]} positions, "
                                 f"the reference continuation has {source.shape[0]}")
            kl = _logprob_kl(source, logits.log_softmax(-1))
            rows[key][arm] = {"kl1": kl[0].item(), "kl64": kl[:WIDTH].mean().item()}
    return _record(work, name, {**record, "items": _with_scores(rows, keys, _scorer(file, reference["scorer"]), texts)})


def not_measured(work, name, reason, *, identity=None):
    """Record a variant that could not be produced or run, with the exact reason; no estimate."""
    if not reason:
        raise ValueError("a not-measured variant needs its reason")
    return _record(work, name, {"status": "not_measured", "reason": reason, "identity": identity or {}})


def _mean_interval(values, **options):
    c = paired_bootstrap(np.zeros(len(values)), values, **options)
    return {"mean": c.estimate, "interval": list(c.interval), "n": c.n}


def _ratio(effect, base, *, confidence, resamples, seed):
    effect, base = np.asarray(effect, float), np.asarray(base, float)
    if base.mean() == 0:
        return {"estimate": None, "interval": None, "note": "reference steering effect is zero"}
    index = np.random.default_rng(seed).integers(len(base), size=(resamples, len(base)))
    values = [e / b for e, b in zip(effect[index].mean(1), base[index].mean(1), strict=True) if b != 0]
    alpha = (1 - confidence) / 2
    low, high = np.quantile(values, [alpha, 1 - alpha])
    return {"estimate": float(effect.mean() / base.mean()), "interval": [float(low), float(high)],
            "undefined_resamples": resamples - len(values), "method": "paired percentile bootstrap"}


def _verdict(value, limit, upper):
    if limit is None or value is None:
        return "not_judged"
    return "pass" if (value <= limit if upper else value >= limit) else "fail"


def build_report(work, thresholds=Thresholds(), *, confidence=0.95, resamples=10000, seed=0):
    """Assemble the JSON report from the reference and every recorded variant."""
    work = Path(work)
    reference = json.loads((work / "reference.json").read_text())
    keys = list(reference["items"])
    options = dict(confidence=confidence, resamples=resamples, seed=seed)
    ref = {arm: [reference["items"][k][arm]["score"] for k in keys] for arm in ARMS}
    ref_effect = paired_bootstrap(ref["stock"], ref["steered"], **options)
    report = {
        "definition": DEFINITION,
        "reference": {k: reference[k] for k in ("behavior_digest", "scorer", "base", "decoding")},
        "items": keys, "thresholds": asdict(thresholds), "confidence": confidence,
        "reference_behavior": {"stock_mean": float(np.mean(ref["stock"])),
                               "steered_mean": float(np.mean(ref["steered"])),
                               "effect": ref_effect.to_dict()},
        "variants": {},
    }
    for path in sorted((work / "variants").glob("*.json")):
        record = json.loads(path.read_text())
        entry = {k: record[k] for k in ("status", "identity", "reason", "backend", "binding") if k in record}
        if record["status"] == "measured":
            if list(record["items"]) != keys:
                raise ValueError(f"variant {record['name']!r} was measured on other items")
            rows = record["items"]
            kl = {arm: [rows[k][arm]["kl64"] for k in keys] for arm in ARMS}
            scores = {arm: [rows[k][arm]["score"] for k in keys] for arm in ARMS}
            effect = np.subtract(scores["steered"], scores["stock"])
            base_effect = np.subtract(ref["steered"], ref["stock"])
            retention = _ratio(effect, base_effect, **options)
            entry["kl64"] = {arm: _mean_interval(kl[arm], **options) for arm in ARMS}
            entry["kl64"]["steered_minus_stock"] = paired_bootstrap(kl["stock"], kl["steered"], **options).to_dict()
            entry["kl1"] = {arm: _mean_interval([rows[k][arm]["kl1"] for k in keys], **options) for arm in ARMS}
            entry["behavior"] = {
                "stock_mean": float(np.mean(scores["stock"])), "steered_mean": float(np.mean(scores["steered"])),
                "effect_mean": float(effect.mean()),
                "effect_minus_reference": paired_bootstrap(base_effect, effect, **options).to_dict(),
                "retention": retention}
            judged_retention = retention["interval"][0] if retention["interval"] and ref_effect.significant else None
            entry["verdict"] = {
                "kl64_stock": _verdict(entry["kl64"]["stock"]["interval"][1], thresholds.max_kl64_stock, True),
                "kl64_steered": _verdict(entry["kl64"]["steered"]["interval"][1], thresholds.max_kl64_steered, True),
                "retention": _verdict(judged_retention, thresholds.min_retention, False),
                "rule": "KL passes when the interval's upper bound is at or below the limit; retention "
                        "when its lower bound is at or above the limit and the reference effect is significant",
            }
        report["variants"][record["name"]] = entry
    return report


def failed(report):  # variant names with any judged axis failing
    return sorted(n for n, v in report["variants"].items()
                  if any(x == "fail" for x in v.get("verdict", {}).values()))
