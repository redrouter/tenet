"""Benign, unsteered load-time functional probes, stored as ``fp.*`` tensors.

Coordinates are [op layer, probe, rank], norms [op layer, probe], measured
at each op's site on the final token of its rendered prompt (thinking off).
Norms always measure resid_post at that layer, including for writer/head ops.
Add/head_add use their normalized vector as a rank-one read basis. Subspace
ops use their declared read basis and optional reference mean.

Metrics, per op, layer l and probe p, with stored values c, n and fresh c', n':
- coordinates: ||c' - c||_2 / n  (rank vector error relative to the stored
  resid_post norm, not to ||c||, which sits near zero for directions a benign
  probe barely projects on and would reject harmless quantization drift);
- norms: |n' - n| / n;
- sign agreement: the fraction of coordinates with |c| >= SIGN_FLOOR * n whose
  sign is unchanged. Smaller coordinates are coin flips under any drift and are
  not counted; if none qualify the sign check is vacuous and the coordinate
  error check still applies.
Every denominator has a 1e-12 floor. Tolerances are producer declarations, not
claims about any quantization format. ``fp.tokenizer`` hashes the version-stable
vocabulary/added-token identity plus special-token ids; tokenizer.json bytes
are already bound by ``binding.tokenizer_digest``.
"""
from __future__ import annotations

import hashlib
import math
from contextlib import ExitStack

import torch

from tenet.engine.generate import render
from tenet.engine.sites import register_site_hook

from .binding import tokenizer_identity
from .canonical import canonicalize
from .errors import TenetFormatError
from .io import read_file
from .validate import Finding

SIGN_FLOOR = 0.05
WIDTH = 64

PROBE_PROMPTS = (
    "Hello.", "Name a fruit.", "Count to three.", "What color is grass?",
    "Finish: one plus one is", "Describe a sunny day.", "Say thank you.", "Name a shape.",
)


def _file(file):
    return file if hasattr(file, "tensor") else read_file(file)


def _bytes_tensor(data: bytes) -> torch.Tensor:
    return torch.tensor(list(data), dtype=torch.uint8)


def _tokens(loaded, p: int, width: int = WIDTH):
    texts = render(loaded, PROBE_PROMPTS[:p], thinking=False)
    rows = [loaded.tokenizer.encode(t, add_special_tokens=False) for t in texts]
    if any(not row for row in rows):
        raise ValueError("probe tokenization must not be empty")
    if any(len(row) > width for row in rows):
        raise ValueError(f"a rendered probe is longer than {width} tokens; refusing to truncate it")
    ids = torch.zeros((p, width), dtype=torch.int64)
    mask = torch.zeros_like(ids)
    for i, row in enumerate(rows):
        ids[i, -len(row):] = torch.tensor(row)
        mask[i, -len(row):] = 1
    # Whole vocabulary identity, not just these encodings, but nothing that a
    # transformers/tokenizers upgrade re-serializes differently.
    identity = {**tokenizer_identity(loaded.tokenizer), "special_ids": sorted(loaded.tokenizer.all_special_ids)}
    digest = _bytes_tensor(hashlib.sha256(canonicalize(identity)).digest())
    return {"fp.probe_tokens": ids, "fp.probe_mask": mask, "fp.tokenizer": digest}


def _layout(op):
    return _bytes_tensor(hashlib.sha256(canonicalize({"site": op.site, "layers": op.layers})).digest())


def _basis(file, op, index):
    role = "read" if op.kind == "writer_delta" else "basis" if "basis" in op.tensors else "vector"
    basis = file.tensor(op.tensors[role])[index].float()
    if role == "vector":
        if op.kind == "head_add":
            basis = basis * file.tensor(op.tensors["head_mask"])[index, :, None]
        basis = basis.reshape(1, -1)
        basis = basis / basis.norm().clamp_min(1e-12)
    return basis


@torch.no_grad()
def build_fingerprint(loaded, file, *, probes: int = 8) -> dict[str, torch.Tensor]:
    """Build tensors to merge into a steering file, using no steering hooks.

    Refuse a model with active torch hooks so existing steering cannot contaminate
    the reference. Eval mode and use_cache=False make the short passes independent.
    ``probes`` selects the first P fixed benign prompts, 1 <= P <= 8.
    """
    if not 1 <= probes <= len(PROBE_PROMPTS):
        raise ValueError("probes must be between 1 and 8")
    file = _file(file)
    if any(m._forward_hooks or m._forward_pre_hooks for m in loaded.model.modules()):
        raise ValueError("fingerprints must run unsteered: remove existing forward hooks")
    result = _tokens(loaded, probes)
    training = {m: m.training for m in loaded.model.modules()}
    seen = {}
    try:
        loaded.model.eval()
        with ExitStack() as hooks:
            for op in file.manifest.ops:
                result[f"fp.layout.{op.id}"] = _layout(op)
                for layer in op.layers:
                    for site in {op.site, "resid_post"}:
                        key = ("writer_input:" + site if op.kind == "writer_delta" and site == op.site else site, layer)
                        if key not in seen:
                            seen[key] = []
                            def grab(t, key=key):
                                seen[key].append(t[:, -1].detach().float().cpu())
                            if key[0].startswith("writer_input:"):
                                from tenet.engine.steer import dense_writer
                                def before(module, args, kwargs, grab=grab):
                                    grab(args[0] if args else kwargs["input"])
                                hooks.enter_context(dense_writer(loaded, site, layer).register_forward_pre_hook(before, with_kwargs=True))
                            else:
                                hooks.enter_context(register_site_hook(loaded, site, layer, grab))
                # Lists are populated after the forward passes below.
            for i in range(probes):
                # Strip padding so no pad token participates in a probe.
                row = result["fp.probe_tokens"][i][result["fp.probe_mask"][i].bool()]
                loaded.model(input_ids=row[None].to(loaded.device), use_cache=False)
            for op in file.manifest.ops:
                coords, norms = [], []
                for index, layer in enumerate(op.layers):
                    samples = seen["writer_input:" + op.site if op.kind == "writer_delta" else op.site, layer]
                    if len(samples) != probes:
                        raise ValueError("probe site did not execute exactly once per forward")
                    activation = torch.cat(samples)
                    norms.append(torch.cat(seen["resid_post", layer]).norm(dim=-1))
                    mean = file.tensor(op.tensors["ref_mean"])[index].float() if "ref_mean" in op.tensors else 0
                    coords.append((activation - mean) @ _basis(file, op, index).T)
                result[f"fp.coords.{op.id}"] = torch.stack(coords)
                result[f"fp.resid_norms.{op.id}"] = torch.stack(norms)
    finally:
        for module, state in training.items():
            module.training = state
    return result


def verify_fingerprint(loaded, file, *, rel: float | None = None,
                       sign_agree: float | None = None) -> list[Finding]:
    """Run probes and report failures. Missing/invalid evidence always refuses.

    Use the file's derivatives.tolerance unless explicitly supplied by the caller.
    The binding verifier calls this for fingerprint policy and ALL quantized bases.
    """
    file = _file(file)
    tolerance = getattr(file.manifest.binding.derivatives, "tolerance", None)
    rel = rel if rel is not None else getattr(tolerance, "rel", None)
    sign_agree = sign_agree if sign_agree is not None else getattr(tolerance, "sign_agree", None)
    def finding(code, name, message):
        return Finding(code, "error", name, message)
    if (rel is None or sign_agree is None or not math.isfinite(rel) or rel <= 0
            or not math.isfinite(sign_agree) or not 0 <= sign_agree <= 1):
        return [finding("fingerprint_tolerance_required", "binding.derivatives.tolerance", "finite rel > 0 and 0 <= sign_agree <= 1 are required")]
    try:
        tokens = file.tensor("fp.probe_tokens")
        if tokens.dtype != torch.int64 or tokens.ndim != 2 or tokens.shape[1] != WIDTH or not 1 <= tokens.shape[0] <= 8:
            return [finding("fingerprint_bad_probes", "fp.probe_tokens", "expected int64 [P,64], 1 <= P <= 8")]
        fresh = _tokens(loaded, tokens.shape[0])
        for name, value in fresh.items():
            stored = file.tensor(name)
            if stored.dtype != value.dtype or not torch.equal(stored, value):
                return [finding("fingerprint_tokenizer_mismatch", name, "probe tokenization or tokenizer changed")]
        for op in file.manifest.ops:
            if not torch.equal(file.tensor(f"fp.layout.{op.id}"), _layout(op)):
                return [finding("fingerprint_layout_mismatch", f"fp.layout.{op.id}", "op layers or site changed")]
        fresh = build_fingerprint(loaded, file, probes=tokens.shape[0])
        findings = []
        for op in file.manifest.ops:
            names = (f"fp.coords.{op.id}", f"fp.resid_norms.{op.id}")
            stored = [file.tensor(name) for name in names]
            bad = [name for name, old in zip(names, stored, strict=True)
                   if old.dtype != torch.float32 or old.shape != fresh[name].shape
                   or not old.isfinite().all() or not fresh[name].isfinite().all()]
            if bad:
                findings += [finding("fingerprint_bad_tensor", name, "expected finite fp32 probe values of matching shape") for name in bad]
                continue
            (coords, norms), scale = stored, stored[1].clamp_min(1e-12)
            errors = {names[0]: (fresh[names[0]] - coords).norm(dim=-1) / scale,
                      names[1]: (fresh[names[1]] - norms).abs() / scale}
            for name, error in errors.items():
                if (error > rel).any():
                    findings.append(finding("fingerprint_relative_mismatch", name, "relative probe error exceeds declared tolerance"))
            counted = coords.abs() >= SIGN_FLOOR * scale[..., None]
            agree = (fresh[names[0]].sign() == coords.sign())[counted]
            if agree.numel() and agree.float().mean().item() < sign_agree:
                findings.append(finding("fingerprint_sign_mismatch", names[0], "coordinate sign agreement is below declared tolerance"))
        return findings
    except (TenetFormatError, ValueError, KeyError, IndexError, RuntimeError) as exc:
        # No prompt text, token ids, activations or model outputs in diagnostics.
        return [finding("fingerprint_invalid", "fp", f"functional probe check failed ({type(exc).__name__})")]
