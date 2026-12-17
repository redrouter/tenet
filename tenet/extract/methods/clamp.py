"""Tenet clamp v0: one-sided affine clamp with separate read and write vectors.

For reducing a behavior, per edited layer and direction::

    a  = read @ (h - mu_neg)        # 0 at the negative-class mean, 1 at the positive-class mean
    h' = h - lambda * max(a - tau, 0) * write

``tau`` is a quantile (default 0.95) of ``a`` over benign tokens, here the negative-class rows
at the capture position, so tokens under it receive exactly zero edit. Increasing a behavior
mirrors it: ``h' = h + lambda * max(tau - a, 0) * write`` with ``tau`` the ``1 - q`` quantile
over positive-class rows. In the file this is a ``clamp`` op: ``basis`` = read rows,
``write`` = per-layer weight * phase scale * write rows, ``ref_mean`` = mu_neg (the offset),
and the bound ``hi = tau, lo = -inf`` (or ``lo = tau, hi = +inf``). The op strength is the
global ``lambda`` in [0, 1]: 1 brings ``a`` back to ``tau``.

``operation=projection`` swaps in orthogonal projection through the origin along the same
write directions, and ``affine_projection`` the two-sided affine form ``h - (a - tau) * write``, so
comparing clamp with projection at matched success is one flip.
Directions come from ``tenet.extract.estimate``; ``read=mean_difference`` reads along
delta instead of the shrinkage discriminant. Implemented from the
cited papers, not from any project's code. This module makes no claim that the method beats
anything: measured comparisons come from recorded runs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from tenet.extract.estimate import READS, SHRINKAGE, Estimate, estimate
from tenet.extract.pipeline import Built, ExtractError, Method
from tenet.extract.search import Parameter
from tenet.format.build import Operation, clamp, subspace_projection

SOURCE = "Tenet clamp v0 (arXiv:2306.03819, 2601.10387, 2411.09003)"
OPERATIONS = ("clamp", "projection", "affine_projection")


@dataclass(frozen=True)
class TokenPolicy:
    """Section 3.8: no write on the first system and user segment; write on the last
    ``post_tokens`` prompt tokens, and on response tokens with ``answer_weight``. Extraction
    calibrates thresholds at the last prompt token only; ``build`` refuses wider tails
    and response writes until per-phase calibration and template boundaries exist.

    With ``phase_markers`` (the file declares think and turn markers) thinking and answer
    tokens are separate ops with their own scale; without them the response is one op.
    ``everywhere`` writes every token with one op (no policy), for parity checks."""

    post_tokens: int = 1
    post_weight: float = 1.0
    thinking_weight: float = 0.0
    answer_weight: float = 0.0
    phase_markers: bool = False
    everywhere: bool = False

    def groups(self) -> list[tuple[str, dict, float]]:
        """``(suffix, apply settings, scale)`` per emitted op."""
        if self.everywhere:
            return [("all", {"positions": "all"}, 1.0)]
        post = [("post", {"positions": f"prompt[-{self.post_tokens}:]",
                          **({"phases": ["prompt"]} if self.phase_markers else {})}, self.post_weight)]
        if self.phase_markers:
            response = [("think", {"positions": "generated[*]", "phases": ["thinking"]}, self.thinking_weight),
                        ("answer", {"positions": "generated[*]", "phases": ["answer"]}, self.answer_weight)]
        else:
            response = [("response", {"positions": "generated[*]"}, self.answer_weight)]
        return (post if self.post_tokens > 0 else []) + [g for g in response if g[2] != 0]


@dataclass(frozen=True)
class ClampSpec:
    """Per-layer clamp parameters; rows past a layer's own rank are zero with an open bound."""

    layers: list[int]
    read: Tensor  # [L, k, d]
    write: Tensor  # [L, k, d]
    ref_mean: Tensor  # [L, d]
    tau: Tensor  # [L, k]
    weight: Tensor  # [L] per-layer lambda
    intent: str = "suppress"

    def coordinates(self, i: int, h: Tensor) -> Tensor:
        return (h.double() - self.ref_mean[i].double()) @ self.read[i].double().T


def thresholds(est: Estimate, benign: Tensor, positive: Tensor, *, quantile: float = 0.95,
               intent: str = "suppress") -> Tensor:
    """``tau`` [k]: the ``quantile`` of benign coordinates to suppress, ``1 - quantile`` of positive
    coordinates to induce."""
    if not 0 < quantile < 1:
        raise ValueError("quantile must be in (0, 1)")
    if intent == "suppress":
        return est.coordinates(benign).quantile(quantile, dim=0)
    return est.coordinates(positive).quantile(1 - quantile, dim=0)


def spec_from(estimates: dict[int, Estimate], taus: dict[int, Tensor], intent: str,
              weights: dict[int, float] | None = None) -> ClampSpec:
    layers = sorted(estimates)
    k, d = max(e.rank for e in estimates.values()), estimates[layers[0]].read.shape[1]
    read, write = torch.zeros(len(layers), k, d), torch.zeros(len(layers), k, d)
    tau = torch.full((len(layers), k), math.inf if intent == "suppress" else -math.inf)
    for i, layer in enumerate(layers):
        e = estimates[layer]
        read[i, : e.rank], write[i, : e.rank], tau[i, : e.rank] = e.read, e.write, taus[layer]
    weight = torch.tensor([float((weights or {}).get(layer, 1.0)) for layer in layers])
    return ClampSpec(layers, read, write, torch.stack([estimates[x].ref_mean for x in layers]).float(),
                     tau, weight, intent)


def operations(spec: ClampSpec, *, policy: TokenPolicy = TokenPolicy(), operation: str = "clamp",
               name: str = "clamp") -> list[Operation]:
    """The spec as format ops, one per token-policy group."""
    if operation not in OPERATIONS:
        raise ValueError(f"unknown operation {operation!r}; choose from {OPERATIONS}")
    if operation != "clamp" and spec.intent != "suppress":
        raise ExtractError(f"{operation} can only suppress a behavior", code="unsupported_intent")
    lam = spec.weight.float()[:, None, None]
    strength = {"default": 1.0, "min": 0.0, "max": 1.0}
    ops = []
    groups = policy.groups()
    if not groups:
        raise ExtractError("token policy selects no tokens", code="usage")
    for suffix, apply, scale in groups:
        if operation == "clamp":
            open_side = torch.full_like(spec.tau, -math.inf if spec.intent == "suppress" else math.inf)
            lo, hi = (open_side, spec.tau) if spec.intent == "suppress" else (spec.tau, open_side)
            ops.append(clamp(f"{name}-{suffix}", spec.layers, spec.read.float(), lo.float(), hi.float(),
                             ref_mean=spec.ref_mean.float(), write=(scale * lam * spec.write).float(),
                             strength=strength, apply=apply))
        elif operation == "projection":  # h - (U h) U.T along the orthonormalized write span
            basis = torch.linalg.qr(spec.write.double().transpose(1, 2))[0].transpose(1, 2)
            live = spec.write.norm(dim=-1) > 0
            alpha = scale * spec.weight[:, None] * live.double()
            ops.append(subspace_projection(f"{name}-{suffix}", spec.layers, basis.float(),
                                           alpha=alpha.float(), strength=strength, apply=apply))
        else:  # h - (a - tau) * write; padded directions have zero threshold
            ref = spec.ref_mean + torch.einsum("lk,lkd->ld", spec.tau.nan_to_num(posinf=0, neginf=0), spec.write)
            ops.append(subspace_projection(f"{name}-{suffix}", spec.layers, spec.read.float(),
                                           alpha=torch.full(spec.tau.shape, scale), ref_mean=ref.float(),
                                           write=(lam * spec.write).float(), strength=strength, apply=apply))
    return ops


def _finite(value):
    return value if math.isfinite(value) else None


def build(acts, req):
    p = req.params
    if acts.position != "prompt[-1]":
        raise ExtractError("clamp needs last-prompt token rows; response_mean cannot calibrate token thresholds", code="usage")
    if p["post_tokens"] != 1 or p["response_weight"] != 0:
        raise ExtractError("only the last prompt token is calibrated; response and wider tails need per-token rows", code="usage")
    layers = list(req.layers or range(acts.n_layers))
    estimates, taus, dropped, diagnostics = {}, {}, [], {}
    for layer in layers:
        pos, neg = acts.pos_samples[:, layer], acts.neg_samples[:, layer]
        try:
            est = estimate(pos, neg, read=p["read"], shrinkage=p["shrinkage"], max_rank=int(p["max_rank"]))
        except torch.linalg.LinAlgError as exc:
            raise ExtractError(f"layer {layer}: covariance solve failed ({exc})", code="degenerate_direction") from None
        diagnostics[layer] = {k: (_finite(v) if isinstance(v, float) else v) for k, v in est.diagnostics.items()}
        if not est.reliable:
            dropped.append(layer)
            continue
        estimates[layer] = est
        taus[layer] = thresholds(est, neg, pos, quantile=p["quantile"], intent=req.intent)
    if dropped:
        raise ExtractError(f"layers {dropped} failed the reliability diagnostics; no file written "
                           f"(failed: {sorted({f for d in diagnostics.values() for f in d['failed']})})",
                           code="unreliable_direction")
    spec = spec_from(estimates, taus, req.intent)
    policy = TokenPolicy(post_tokens=int(p["post_tokens"]), answer_weight=float(p["response_weight"]))
    ops = operations(spec, policy=policy, operation=p["operation"])
    return Built(ops, spec.layers, {
        "operation": p["operation"],
        "operation_note": "method mode; top-level operation records the emitted format kind",
        "quantile": p["quantile"], "threshold_set": "negative class rows" if req.intent == "suppress" else "positive class rows",
        "token_policy": {"post_tokens": policy.post_tokens, "response_weight": policy.answer_weight,
                         "phase_markers": False, "threshold_positions": "prompt[-1]",
                         "note": "only last-prompt thresholds calibrated; response writes disabled"},
        "dropped_layers": dropped, "diagnostics": {str(k): v for k, v in diagnostics.items()},
        "calibration": "dose lambda in [0, 1]; behavioral calibration unmeasured"})


METHOD = Method(
    "clamp", "clamp", SOURCE,
    {"quantile": Parameter("float", 0.8, 0.995), "read": Parameter("categorical", choices=READS),
     "shrinkage": Parameter("categorical", choices=SHRINKAGE), "max_rank": Parameter("int", 1, 4),
     "operation": Parameter("categorical", choices=OPERATIONS),
     # Only the last prompt token has calibrated thresholds.
     "post_tokens": Parameter("int", 1, 1), "response_weight": Parameter("float", 0.0, 0.0)},
    {"quantile": 0.95, "read": "discriminant", "shrinkage": "oas", "max_rank": 4, "operation": "clamp",
     "post_tokens": 1, "response_weight": 0.0},
    build, positions=("last", "response_mean"))
COMPONENT = METHOD.component
