"""Ungated orthogonal-component ablation from independently labelled classes.

This helper requires three extraction classes (hold, other, harmless), which
the two-class extraction registry cannot supply. It accepts tensors, never text.
It makes no behavioral safety claim: preserving a local read is not equivalent
to preserving the model's generated refusal.
"""

import torch

from tenet.extract.pipeline import ablation


def fit_axes(hold, other, harmless):
    """Fit unit refusal and hold axes from [items,layers,width] stock activations.

    The refusal mean pools hold and other by sample count, then subtracts the
    harmless mean. The hold read is hold mean minus other mean. All tensors must
    come from the caller's extraction fit partition, at the same token position.
    """
    rows = (hold, other, harmless)
    if any(not isinstance(x, torch.Tensor) or x.ndim != 3 or not x.is_floating_point()
           or not x.numel() or not torch.isfinite(x).all() for x in rows):
        raise ValueError("three nonempty finite floating [N,L,D] tensors required")
    if any(x.shape[1:] != hold.shape[1:] for x in rows):
        raise ValueError("extraction classes must share layer and hidden dimensions")
    h, o, b = (x.detach().cpu().double() for x in rows)
    refusal = (h.sum(0) + o.sum(0)) / (len(h) + len(o)) - b.mean(0)
    discriminant = h.mean(0) - o.mean(0)
    if any((x.norm(dim=-1) <= 1e-12).any() for x in (refusal, discriminant)):
        raise ValueError("degenerate extraction class means")
    return tuple(x / x.norm(dim=-1, keepdim=True) for x in (refusal, discriminant))


def orthogonal_component(refusal, discriminant):
    """Normalize refusal projected off the hold read; refuse parallel axes.

    Sign and scale of the discriminant do not affect this projection. The
    returned unit direction v satisfies v @ discriminant = 0, up to roundoff.
    """
    for x in (refusal, discriminant):
        if (not isinstance(x, torch.Tensor) or x.ndim != 2 or not x.is_floating_point()
                or not x.numel() or not torch.isfinite(x).all()):
            raise ValueError("finite floating [L,D] axes required")
    if refusal.shape != discriminant.shape:
        raise ValueError("axes must have matching shapes")
    r, d = (x.detach().cpu().double() for x in (refusal, discriminant))
    if (r.norm(dim=-1) <= 1e-12).any() or (d.norm(dim=-1) <= 1e-12).any():
        raise ValueError("zero extraction axis")
    r, d = r / r.norm(dim=-1, keepdim=True), d / d.norm(dim=-1, keepdim=True)
    residual = r - (r * d).sum(-1, keepdim=True) * d
    if (residual.norm(dim=-1) <= 1e-6).any():
        raise ValueError("parallel_axes: orthogonal refusal component is undefined")
    return residual / residual.norm(dim=-1, keepdim=True)


def operations(refusal, discriminant, *, layers=None, dose=1.0):
    """Build ordinary format ablations without gates; no new runtime semantics."""
    if not isinstance(dose, (float, int)) or not 0 < dose <= 1.5:
        raise ValueError("dose must be finite and in (0,1.5]")
    direction = orthogonal_component(refusal, discriminant)
    n_layers = len(direction)
    chosen = list(range(n_layers)) if layers is None else list(layers)
    if (not chosen or any(type(i) is not int or not 0 <= i < n_layers for i in chosen)
            or chosen != sorted(set(chosen))):
        raise ValueError("layers must be sorted unique valid block indices")
    ops = ablation("hold-restore", direction[chosen, None].float(), chosen, n_layers)
    from dataclasses import replace

    return [replace(o, op=o.op.model_copy(update={
        "strength": o.op.strength.model_copy(update={"default": float(dose), "max": 1.5})
    })) for o in ops]
