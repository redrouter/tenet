"""Tensor-only strength arithmetic, independent of the file format.

Callers validate finite inputs and gate ranges before device execution. Step
indices are supplied by the runtime in the schedule's chosen coordinate system.
"""

import math

import torch
from torch import Tensor


def effective_strength(
    request_multiplier, default, layer_scale=1.0, dir_scale=1.0, schedule_value=1.0
):
    """Combine scales with distinct position and direction axes.

    Request/default/layer/schedule values broadcast over positions ([B] or
    [B,T]). A tensor dir_scale must be [k] and appends a direction axis:
    [B,k] or [B,T,k]. Such a result describes coordinate strengths, not kernel
    ``s``. To call a kernel, omit dir_scale here and pass it separately as the
    kernel's ``dir_scale`` argument. Scalar dir_scale keeps position-only shape.
    """
    positional = request_multiplier * default * layer_scale * schedule_value
    if isinstance(dir_scale, Tensor):
        if dir_scale.ndim != 1:
            raise ValueError("dir_scale must have shape [k]")
        if isinstance(positional, Tensor):
            positional = positional.unsqueeze(-1)
    return positional * dir_scale


def clamp_multiplier(m, lo, hi, force=False):
    """Return (multiplier, changed), elementwise for tensors; force bypasses bounds.

    Nonfinite Python multipliers raise, even with force. Tensor NaNs become lo
    and report clamped, even with force; other tensor values retain clamp semantics.
    """
    if lo > hi:
        raise ValueError("lo must not exceed hi")
    if isinstance(m, Tensor):
        bounded = m if force else m.clamp(lo, hi)
        value = torch.where(torch.isnan(m), lo, bounded)
        return value, value != m
    if not math.isfinite(m):
        raise ValueError("multiplier must be finite")
    value = m if force else min(max(m, lo), hi)
    return value, value != m


def schedule(
    t: Tensor, kind="constant", *, start=None, end=None, knots=None, half_life=None, floor=0.0
) -> Tensor:
    """Evaluate a schedule in float32 with the same shape/device as ``t``.

    Negative steps use step zero for every kind. Windows are [start, end),
    with no upper bound when end is omitted. A single knot is constant.
    Piecewise linear knots are (step, value) pairs
    with strictly increasing steps; values outside the knots hold the nearest
    endpoint. Exponential decay starts at one at step zero and is bounded below
    by floor: max(floor, 2**(-t / half_life)).
    Only Python configuration is inspected; no tensor values reach the host.
    """
    t = t.float().clamp_min(0)
    if kind == "constant":
        return torch.ones_like(t)
    if kind == "window":
        if start is None or start < 0 or (end is not None and start > end):
            raise ValueError("window requires start >= 0 and start <= end when end is given")
        return ((t >= start) & (True if end is None else t < end)).float()
    if kind == "piecewise_linear":
        if knots is None or len(knots) < 1:
            raise ValueError("piecewise_linear requires at least one knot")
        if any(a[0] >= b[0] for a, b in zip(knots, knots[1:])):
            raise ValueError("knot steps must be strictly increasing")
        # Fixed configuration loop: unrolled by torch.compile, graph safe.
        value = torch.full_like(t, knots[0][1])
        for (x0, y0), (x1, y1) in zip(knots, knots[1:]):
            fraction = ((t - x0) / (x1 - x0)).clamp(0, 1)
            value = value + fraction * (y1 - y0)
        return value
    if kind == "exp_decay":
        if half_life is None or half_life <= 0 or not 0 <= floor <= 1:
            raise ValueError("exp_decay requires half_life > 0 and floor in [0, 1]")
        return torch.exp2(-t / half_life).clamp_min(floor)
    raise ValueError(f"unknown schedule: {kind}")


def _position_value(value, h: Tensor):
    """Broadcast a scalar, [B], or [B,T] over the feature axes of h."""
    if not isinstance(value, Tensor):
        return value
    value = value.to(device=h.device, dtype=torch.float32)
    if value.ndim == 1:
        if value.shape != h.shape[:1]:
            raise ValueError("per-row value must have shape [B]")
        value = value[:, None]
    elif value.ndim == 2:
        if value.shape != h.shape[:2]:
            raise ValueError("per-position value must have shape [B, T]")
    elif value.ndim != 0:
        raise ValueError("expected scalar, [B], or [B, T]")
    while value.ndim < h.ndim:
        value = value.unsqueeze(-1)
    return value


def add_vector(h: Tensor, vector: Tensor, unit="abs", resid_norm=None) -> Tensor:
    """Return a float32 additive vector scaled in the requested units.

    Relative units normalize with epsilon 1e-6 (zero stays zero and has finite
    gradients). Static residual norms are supplied by the caller; live norms
    are per position.
    """
    vector = vector.float()
    if unit == "abs":
        return vector
    if unit not in ("resid_norm_rel_static", "resid_norm_rel_live"):
        raise ValueError(f"unknown add unit: {unit}")
    norm = torch.linalg.vector_norm(vector, dim=-1, keepdim=True)
    vector = vector / norm.clamp_min(1e-6)
    if unit == "resid_norm_rel_static":
        if resid_norm is None:
            raise ValueError("static relative units require resid_norm")
        scale = _position_value(resid_norm, h)
    else:
        scale = torch.linalg.vector_norm(h.float(), dim=-1, keepdim=True)
    return vector * scale
