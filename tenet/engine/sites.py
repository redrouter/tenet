"""Hook points at the named sites of the steering-format coordinate conventions.

``layer`` is the 0-based decoder block as executed. With ``h_L^in`` the
residual entering block L and ``h_L`` the residual leaving it:

- ``resid_pre:L``  = ``h_L^in``; ``resid_pre:0`` is the embedding output (with any
  image features merged in), and ``resid_pre:L`` equals ``resid_post:L-1``.
- ``resid_post:L`` = ``h_L``, the decoder block's output.
- ``attn_out:L``   = the token mixer's output before it is added to the
  residual (softmax attention or, on hybrid models, linear attention).
- ``mlp_out:L``    = the MLP output before it is added to the residual.
- ``attn_heads:L`` = concatenated per-query-head outputs entering ``o_proj``,
  shape ``(batch, seq, n_heads * head_dim)``; head ``h`` is the slice
  ``[h * head_dim, (h + 1) * head_dim)``. Only blocks with softmax attention
  have it.

The supported families are plain pre-norm stacks, so ``attn_out`` and
``mlp_out`` are exactly the tensors added to the residual and
``resid_post:L - resid_pre:L == attn_out:L + mlp_out:L``.

A hook ``fn(tensor)`` sees every forward pass while live (in cached generation: the
prompt, then one position per step). It returns ``None`` to keep the activation or a
same-shape tensor to replace it (cast back to the activation's dtype and device).
Inside-block sites are less portable than residual sites.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch.utils.hooks import RemovableHandle

from .families import SiteUnavailable

SITES = ("resid_pre", "resid_post", "attn_out", "mlp_out", "attn_heads")

SiteFn = Callable[[torch.Tensor], torch.Tensor | None]


class SiteError(ValueError):
    """An unknown site, an out-of-range layer, or a bad replacement tensor."""


def parse_site(site: str, layer: int | None = None) -> tuple[str, int]:
    """Split ``"resid_post:3"`` into ``("resid_post", 3)``; or pass ``site, layer``."""
    kind, sep, rest = site.partition(":")
    if sep:
        if not rest.isdigit():
            raise SiteError(f"bad layer in site {site!r}")
        if layer is not None and layer != int(rest):
            raise SiteError(f"site {site!r} disagrees with layer={layer}")
        layer = int(rest)
    if kind not in SITES:
        raise SiteError(f"unknown site {kind!r}; expected one of {', '.join(SITES)}")
    if layer is None:
        raise SiteError(f"site {kind!r} needs a layer")
    return kind, layer


def _apply(fn: SiteFn, tensor: torch.Tensor) -> torch.Tensor:
    out = fn(tensor)
    if out is None or out is tensor:
        return tensor
    if not isinstance(out, torch.Tensor) or out.shape != tensor.shape:
        got = tuple(out.shape) if isinstance(out, torch.Tensor) else type(out).__name__
        raise SiteError(f"hook must return None or a tensor of shape {tuple(tensor.shape)}: {got}")
    return out.to(dtype=tensor.dtype, device=tensor.device)


def _input_hook(fn: SiteFn):
    def hook(module, args, kwargs):
        if args:
            new = _apply(fn, args[0])
            return None if new is args[0] else ((new, *args[1:]), kwargs)
        key = next((k for k in ("hidden_states", "input", "x") if k in kwargs), None)
        if key is None:
            raise SiteError(f"cannot find the input tensor of {type(module).__name__}")
        new = _apply(fn, kwargs[key])
        return None if new is kwargs[key] else (args, {**kwargs, key: new})

    return hook


def _output_hook(fn: SiteFn):
    def hook(module, args, output):
        if isinstance(output, tuple):
            new = _apply(fn, output[0])
            return None if new is output[0] else (new, *output[1:])
        new = _apply(fn, output)
        return None if new is output else new

    return hook


def register_site_hook(loaded, site: str, layer: int | None, fn: SiteFn) -> RemovableHandle:
    """Attach ``fn`` at ``site`` (a kind with ``layer``, or ``"kind:L"`` with ``layer=None``).

    Returns a removable handle that also works as a context manager."""
    kind, layer = parse_site(site, layer)
    blocks = loaded.adapter.blocks(loaded.model)
    if not 0 <= layer < len(blocks):
        raise SiteError(f"layer {layer} out of range: the model has {len(blocks)} blocks")
    block = blocks[layer]
    if kind == "resid_pre":
        return block.register_forward_pre_hook(_input_hook(fn), with_kwargs=True)
    if kind == "resid_post":
        return block.register_forward_hook(_output_hook(fn))
    if kind == "attn_out":
        return loaded.adapter.attn(block).register_forward_hook(_output_hook(fn))
    if kind == "mlp_out":
        return loaded.adapter.mlp(block).register_forward_hook(_output_hook(fn))
    try:
        proj = loaded.adapter.head_projection(block)
    except SiteUnavailable as exc:
        raise SiteError(f"attn_heads:{layer}: {exc}") from exc
    return proj.register_forward_pre_hook(_input_hook(fn), with_kwargs=True)
