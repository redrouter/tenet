"""Token selectors on logical, unpadded sequence positions.

Indices and half-open slices use Python indexing within their region. Out-of-range
indices select nothing. ``prompt[-1]+n`` selects one absolute position, n >= 0.
"""

import re
from dataclasses import dataclass

import torch


class SelectorError(ValueError):
    """Invalid selector; ``code`` is stable for callers."""

    code = "invalid_selector"


def batch_layout(prompt_lengths, total_lengths, width, padding="right", device=None):
    """Return validated lengths and each row's physical start in a padded batch."""
    if padding not in {"left", "right"}:
        raise ValueError("padding must be left or right")
    p = torch.as_tensor(prompt_lengths, device=device)
    t = torch.as_tensor(total_lengths, device=device)
    noninteger = p.is_floating_point() or t.is_floating_point() or p.is_complex() or t.is_complex()
    if p.ndim != 1 or t.shape != p.shape or (p.numel() > 0 and noninteger):
        raise ValueError("lengths must be equally sized integer vectors")
    if p.dtype == torch.bool or t.dtype == torch.bool:
        raise ValueError("lengths must be integers")
    if width < 0 or torch.any((p < 0) | (t < p) | (t > width)):
        raise ValueError("require 0 <= prompt length <= total length <= width")
    return p.long(), t.long(), (width - t if padding == "left" else torch.zeros_like(t))


@dataclass(frozen=True)
class Selector:
    region: str
    index: int | None = None
    bounds: tuple[int | None, int | None] | None = None
    offset: int | None = None

    def mask(self, prompt_len: int, total_len: int, *, device=None) -> torch.Tensor:
        """Return bool [T], excluding no positions for padding (use batch_mask)."""
        batch_layout([prompt_len], [total_len], total_len)
        result = torch.zeros(total_len, dtype=torch.bool, device=device)
        if self.region == "all":
            result[:] = True
        elif self.region == "sampled":
            result[max(0, prompt_len - 1):] = True
        elif self.offset is not None:
            pos = prompt_len - 1 + self.offset
            if prompt_len and 0 <= pos < total_len:
                result[pos] = True
        else:
            start, end = (0, prompt_len) if self.region == "prompt" else (prompt_len, total_len)
            length = end - start
            if self.index is not None:
                index = self.index if self.index >= 0 else length + self.index
                if 0 <= index < length:
                    result[start + index] = True
            elif self.bounds is not None:
                a, b, _ = slice(*self.bounds).indices(length)
                result[start + a:start + b] = True
            else:
                result[start:end] = True
        return result

    def batch_mask(self, prompt_lengths, total_lengths, width=None, *, padding="right", device=None):
        """Return bool [B,T]; lengths exclude padding, which is always false."""
        if width is None:
            width = max(total_lengths, default=0)
        p, t, starts = batch_layout(prompt_lengths, total_lengths, width, padding, device)
        result = torch.zeros((len(p), width), dtype=torch.bool, device=p.device)
        for row, (prompt, total, start) in enumerate(zip(p.tolist(), t.tolist(), starts.tolist())):
            result[row, start:start + total] = self.mask(prompt, total, device=p.device)
        return result


def parse_selector(text: str) -> Selector:
    """Parse the exact selector grammar; whitespace and slice steps are invalid."""
    if not isinstance(text, str):
        raise SelectorError("selector must be text")
    if text in {"all", "sampled"}:
        return Selector(text)
    offset = re.fullmatch(r"prompt\[-1\]\+(\d+)", text)
    if offset:
        return Selector("prompt", offset=int(offset[1]))
    match = re.fullmatch(r"(prompt|generated)\[(\*|-?\d+|-?\d*:-?\d*)\]", text)
    if not match:
        raise SelectorError("invalid token position selector")
    region, body = match.groups()
    if body == "*":
        return Selector(region)
    try:
        if ":" in body:
            return Selector(region, bounds=tuple(int(x) if x else None for x in body.split(":")))
        return Selector(region, index=int(body))
    except ValueError as exc:
        raise SelectorError("invalid token position selector") from exc
