"""Per-sequence marker tracking and independent phase/role mask composition."""

from dataclasses import dataclass
from enum import IntEnum

import torch

from tenet.ops.positions import batch_layout


class PhaseError(RuntimeError):
    """Phase policy failure with a stable machine-readable code."""

    def __init__(self, code):
        self.code = code
        super().__init__(code)


class Phase(IntEnum):
    prompt = 0
    thinking = 1
    answer = 2
    tool_call = 3


def _phase(value):
    return Phase[value] if isinstance(value, str) else Phase(value)


class PhaseTracker:
    """One request's state. Whole-sequence calls reset and prime subsequent step().

    Default generated phase is answer. Turn boundaries reset to answer during
    decode and the role default during history. Thinking/tool close transitions
    to answer.
    With include_history=True, role spans are required: assistant history
    defaults to answer, with thinking/tool markers overriding that default.
    Spans use unpadded half-open offsets, as in role_mask().
    """

    def __init__(self, markers, *, include_history=False):
        allowed = {"think_open", "think_close", "tool_open", "tool_close", "turn_open", "turn_close"}
        if set(markers) - allowed:
            raise ValueError("unknown phase marker")
        if any(not isinstance(v, int) or isinstance(v, bool) or v < 0 for v in markers.values()):
            raise ValueError("marker ids must be nonnegative integers")
        if len(set(markers.values())) != len(markers):
            raise ValueError("marker ids must be distinct")
        self.markers = dict(markers)
        self.include_history = include_history
        self.reset()

    def reset(self):
        self.phase = Phase.answer

    def step(self, token_id: int) -> Phase:
        """Consume a generated token, assigning marker positions after transition."""
        if token_id == self.markers.get("think_open"):
            self.phase = Phase.thinking
        elif token_id == self.markers.get("tool_open"):
            self.phase = Phase.tool_call
        elif token_id in [self.markers.get(k) for k in ("think_close", "tool_close", "turn_open", "turn_close")]:
            self.phase = Phase.answer
        return self.phase

    def phases_for(self, token_ids, prompt_len: int, *, role_spans=None) -> torch.Tensor:
        tokens = torch.as_tensor(token_ids)
        if (tokens.ndim != 1 or tokens.is_complex()
                or (tokens.numel() and (tokens.is_floating_point() or tokens.dtype == torch.bool))):
            raise ValueError("token ids must be an integer vector")
        batch_layout([prompt_len], [len(tokens)], len(tokens))
        if self.include_history and role_spans is None:
            raise PhaseError("phase_role_spans_required")
        assistant = (role_mask(role_spans, len(tokens), ["assistant"], device=tokens.device)
                     if role_spans is not None else torch.zeros_like(tokens, dtype=torch.bool))
        self.reset()
        self.phase = Phase.prompt if prompt_len else Phase.answer
        result = torch.empty_like(tokens, dtype=torch.long)
        for i, token in enumerate(tokens.tolist()):
            if i < prompt_len:
                baseline = Phase.answer if assistant[i] else Phase.prompt
                if i == 0 or assistant[i] != assistant[i - 1]:
                    self.phase = baseline
            elif i == prompt_len and self.phase == Phase.prompt:
                self.phase = Phase.answer
            phase = self.step(token)
            if i < prompt_len and token in [self.markers.get(k) for k in ("turn_open", "turn_close")]:
                self.phase = phase = baseline
            result[i] = Phase.prompt if i < prompt_len and not self.include_history else phase
        if self.phase == Phase.prompt:
            self.phase = Phase.answer
        return result

    def batch_phases_for(self, token_ids, prompt_lengths, total_lengths, *, padding="right",
                         role_spans=None):
        """Return (phase_ids [B,T], primed trackers), with -1 at padding.

        Pass the returned trackers to batch_step for subsequent decoding.
        role_spans is one unpadded span list per row.
        """
        tokens = torch.as_tensor(token_ids)
        if tokens.ndim != 2:
            raise ValueError("token ids must be [B,T]")
        p, t, starts = batch_layout(prompt_lengths, total_lengths, tokens.shape[1], padding, tokens.device)
        if len(p) != len(tokens):
            raise ValueError("one length per row required")
        if role_spans is not None and len(role_spans) != len(tokens):
            raise ValueError("one role span list per row required")
        trackers = []
        result = torch.full_like(tokens, -1, dtype=torch.long)
        for row, (prompt, total, start) in enumerate(zip(p.tolist(), t.tolist(), starts.tolist())):
            tracker = PhaseTracker(self.markers, include_history=self.include_history)
            result[row, start:start + total] = tracker.phases_for(
                tokens[row, start:start + total], prompt,
                role_spans=None if role_spans is None else role_spans[row])
            trackers.append(tracker)
        return result, trackers

    @staticmethod
    def batch_step(token_ids, trackers):
        """Consume one token per independent request tracker, returning [B]."""
        tokens = torch.as_tensor(token_ids)
        if tokens.ndim != 1 or len(tokens) != len(trackers):
            raise ValueError("one token per tracker required")
        if len({id(t) for t in trackers}) != len(trackers):
            raise ValueError("each row requires a distinct tracker")
        return torch.tensor([t.step(v) for t, v in zip(trackers, tokens.tolist())], device=tokens.device)


def role_mask(spans, total_len, allowed_roles, *, device=None):
    """Build bool [T] from unpadded half-open (start, end, role) spans."""
    roles = {"system", "user", "assistant", "tool"}
    if set(allowed_roles) - roles or total_len < 0:
        raise ValueError("invalid roles or length")
    result = torch.zeros(total_len, dtype=torch.bool, device=device)
    for start, end, role in spans:
        if role not in roles or not 0 <= start <= end <= total_len:
            raise ValueError("invalid role span")
        if role in allowed_roles:
            result[start:end] = True
    return result


def batch_role_mask(spans, total_lengths, width, allowed_roles, *, padding="right", device=None):
    _, totals, starts = batch_layout([0] * len(total_lengths), total_lengths, width, padding, device)
    if len(spans) != len(totals):
        raise ValueError("one span list per row required")
    result = torch.zeros((len(totals), width), dtype=torch.bool, device=totals.device)
    for row, (total, start) in enumerate(zip(totals.tolist(), starts.tolist())):
        result[row, start:start + total] = role_mask(spans[row], total, allowed_roles, device=totals.device)
    return result


def combine_masks(selector_mask, phase_ids, allowed_phases, role_mask=None):
    """AND position, phase and optional role masks, excluding padding phase -1."""
    if selector_mask.dtype != torch.bool or selector_mask.shape != phase_ids.shape:
        raise ValueError("selector and phase tensors must have matching shapes")
    allowed = torch.tensor([int(_phase(p)) for p in allowed_phases], device=phase_ids.device)
    result = selector_mask & torch.isin(phase_ids, allowed)
    if role_mask is not None:
        if role_mask.shape != result.shape or role_mask.dtype != torch.bool:
            raise ValueError("role mask must match selector mask")
        result = result & role_mask
    return result


@dataclass(frozen=True)
class FallbackResult:
    mask: torch.Tensor
    downgraded: bool
    report: str | None


def fallback_mask(prompt_len, total_len, allowed_phases, *, fallback="refuse", device=None):
    """Resolve phase policy without a tracker; explicitly report generated downgrade.

    Prompt remains exact; any requested non-prompt phase becomes generated[*].
    Missing role spans must be handled separately by the runtime, never inferred.
    """
    if fallback not in {"refuse", "generated"}:
        raise ValueError("fallback must be refuse or generated")
    phases = {_phase(p) for p in allowed_phases}
    downgrade = bool(phases - {Phase.prompt})
    if downgrade and fallback == "refuse":
        raise PhaseError("phase_tracker_required")
    batch_layout([prompt_len], [total_len], total_len)
    mask = torch.zeros(total_len, dtype=torch.bool, device=device)
    mask[:prompt_len] = Phase.prompt in phases
    mask[prompt_len:] = downgrade
    return FallbackResult(mask, downgrade, "phases downgraded to generated[*]" if downgrade else None)
