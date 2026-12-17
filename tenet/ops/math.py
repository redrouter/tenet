"""Pure reference kernels for per-layer tensors, without format dependencies.

Activations are [B,T,d], except head_add's [B,T,heads,head_dim]. Parameters
must be on the activation device. Callers validate tensor values (including
finite strengths, gates in [0,1], and orthonormal read rows when write is absent)
prior to execution. Shape/configuration branches never inspect tensor values.
All arithmetic, including under autocast, uses float32 and returns the input
activation dtype. Inputs are never modified.
"""

import torch
from torch import Tensor

from tenet.ops.strength import _position_value, add_vector


def _shape(value, expected, name):
    if value.shape != expected:
        raise ValueError(f"{name} must have shape {expected}")


def _subspace(h, basis, ref_mean=None, write=None):
    if basis.ndim != 2 or basis.shape[1] != h.shape[-1]:
        raise ValueError("basis must have shape [k, d]")
    if ref_mean is not None:
        _shape(ref_mean, (h.shape[-1],), "ref_mean")
    if write is not None:
        _shape(write, basis.shape, "write")


def _direction_value(dir_scale, basis):
    if dir_scale is None:
        return 1.0
    _shape(dir_scale, (basis.shape[0],), "dir_scale")
    return dir_scale.float()


def _finish(h, delta, s, mask, gate):
    factor = _position_value(s, h)
    if gate is not None:
        factor = factor * _position_value(gate, h)
    correction = factor * delta
    if mask is not None:
        if mask.dtype != torch.bool or mask.shape != h.shape[:2]:
            raise ValueError("mask must be bool [B, T]")
        selected = mask.reshape(*mask.shape, *((1,) * (h.ndim - 2)))
        correction = torch.where(selected, correction, 0.0)
    return (h.float() + correction).to(h.dtype)


def apply_add(
    h: Tensor, v: Tensor, s, *, mask=None, gate=None, unit="abs", resid_norm=None
) -> Tensor:
    """h + gate * s * v, with optional residual-norm-relative units."""
    _shape(v, (h.shape[-1],), "v")
    with torch.autocast(device_type=h.device.type, enabled=False):
        return _finish(h, add_vector(h, v, unit, resid_norm), s, mask, gate)


def apply_ablate(
    h: Tensor,
    basis: Tensor,
    alpha: Tensor,
    s,
    *,
    ref_mean=None,
    write=None,
    mask=None,
    gate=None,
    dir_scale=None,
) -> Tensor:
    """Subtract read coordinates * alpha * dir_scale[k] along the write rows."""
    _subspace(h, basis, ref_mean, write)
    _shape(alpha, (basis.shape[0],), "alpha")
    with torch.autocast(device_type=h.device.type, enabled=False):
        centered = h.float() if ref_mean is None else h.float() - ref_mean.float()
        z = centered @ basis.float().T
        output_basis = basis if write is None else write
        delta = -(z * alpha.float() * _direction_value(dir_scale, basis)) @ output_basis.float()
        return _finish(h, delta, s, mask, gate)


def apply_affine(
    h: Tensor, basis: Tensor, A: Tensor, c: Tensor, s, *, mask=None, gate=None, dir_scale=None
) -> Tensor:
    """Scale (A @ h + c - basis @ h) per direction, then write via basis.T."""
    _subspace(h, basis)
    _shape(A, basis.shape, "A")
    _shape(c, (basis.shape[0],), "c")
    with torch.autocast(device_type=h.device.type, enabled=False):
        x = h.float()
        coordinates = x @ A.float().T + c.float() - x @ basis.float().T
        delta = (coordinates * _direction_value(dir_scale, basis)) @ basis.float()
        return _finish(h, delta, s, mask, gate)


def apply_clamp(
    h: Tensor,
    basis: Tensor,
    lo,
    hi,
    s,
    *,
    ref_mean=None,
    write=None,
    mask=None,
    gate=None,
    dir_scale=None,
) -> Tensor:
    """Clip read coordinates, scale correction by dir_scale[k], then write."""
    _subspace(h, basis, ref_mean, write)
    for name, bound in (("lo", lo), ("hi", hi)):
        if isinstance(bound, Tensor) and bound.shape not in ((), (basis.shape[0],)):
            raise ValueError(f"{name} must be scalar or have shape [k]")
    with torch.autocast(device_type=h.device.type, enabled=False):
        centered = h.float() if ref_mean is None else h.float() - ref_mean.float()
        z = centered @ basis.float().T
        # Scalar clamp uses device scalar arithmetic without host-to-device copies.
        clipped = z.clamp_min(lo.float() if isinstance(lo, Tensor) else lo)
        clipped = clipped.clamp_max(hi.float() if isinstance(hi, Tensor) else hi)
        output_basis = basis if write is None else write
        delta = ((clipped - z) * _direction_value(dir_scale, basis)) @ output_basis.float()
        return _finish(h, delta, s, mask, gate)


def apply_head_add(
    o: Tensor, vector: Tensor, head_mask: Tensor, s, *, mask=None, gate=None
) -> Tensor:
    """Add [n_heads,head_dim] vectors to the selected attention heads."""
    _shape(vector, o.shape[2:], "vector")
    _shape(head_mask, (o.shape[2],), "head_mask")
    with torch.autocast(device_type=o.device.type, enabled=False):
        delta = vector.float() * head_mask.float().unsqueeze(-1)
        return _finish(o, delta, s, mask, gate)


def apply_writer_delta(h, x, read, write, bias, s, *, mask=None, gate=None):
    """Add a low-rank weight delta using the dense writer's original input."""
    if x is None or read.ndim != 2 or write.shape != (read.shape[0], h.shape[-1]):
        raise ValueError("writer_delta requires writer input and matching read/write shapes")
    _shape(x, (*h.shape[:2], read.shape[-1]), "writer input")
    _shape(bias, (h.shape[-1],), "writer bias delta")
    with torch.autocast(device_type=h.device.type, enabled=False):
        delta = (x.float() @ read.float().T) @ write.float() + bias.float()
        return _finish(h, delta, s, mask, gate)
