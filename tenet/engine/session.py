"""Per-request steering state that every forward pass advances: positions, phases, roles, gates.

A forward pass with an empty KV cache starts a new request for every batch row; a pass whose
cache already holds ``width`` positions continues it, and each real (unmasked) token it adds is
a generated token. A row's logical position counts only its real tokens, so left or right
padding never shifts selectors, schedules or phases. Chunked prefill is not supported: a
continuation pass always adds generated tokens.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from tenet.ops.phases import PhaseTracker


class SessionError(RuntimeError):
    """A forward pass that cannot be placed in the request's history; ``code`` is stable."""

    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(f"{code}: {message}")


@dataclass
class PassRow:
    """One row's share of the current forward pass."""

    cols: list[int]  # physical columns of this pass that hold real tokens, in order
    start: int  # logical index of the first of them
    prompt_len: int
    phases: dict[bool, list[int]]  # include_history -> phase id per new token
    phase_index: dict[bool, list[int]]  # include_history -> index within the current phase
    roles: list[str | None]

    @property
    def total(self) -> int:
        return self.start + len(self.cols)


@dataclass
class RowState:
    """One request: its length so far, phase trackers and gate state (owned by the applier)."""

    trackers: dict[bool, PhaseTracker]
    length: int = 0
    prompt_len: int = 0
    spans: list | None = None
    last: dict[bool, tuple[int, int]] = field(default_factory=dict)  # (phase, index) of last token
    gates: dict = field(default_factory=dict)

    def consume(self, tokens: list[int], cols: list[int], *, fresh: bool, prompt_len: int | None,
                spans) -> PassRow:
        start = self.length
        if fresh:
            self.prompt_len = len(tokens) if prompt_len is None else prompt_len
            if not 0 <= self.prompt_len <= len(tokens):
                raise SessionError("bad_prompt_length", "need 0 <= prompt length <= real tokens")
            self.spans = spans
        phases, indexes = {}, {}
        for history, tracker in self.trackers.items():
            if fresh:
                ids = tracker.phases_for(tokens, self.prompt_len, role_spans=spans).tolist()
                previous = (None, -1)
            else:
                ids = [int(tracker.step(t)) for t in tokens]
                previous = self.last[history]
            index = []
            for phase in ids:
                previous = (phase, previous[1] + 1 if phase == previous[0] else 0)
                index.append(previous[1])
            if ids:
                self.last[history] = previous
            phases[history], indexes[history] = ids, index
        self.length += len(tokens)
        roles = [self.role(i) for i in range(start, self.length)]
        return PassRow(cols, start, self.prompt_len, phases, indexes, roles)

    def role(self, i: int) -> str | None:
        """Template role at logical position ``i``; generated tokens are the assistant's."""
        if i >= self.prompt_len:
            return "assistant"
        return next((r for a, b, r in self.spans or () if a <= i < b), None)


class Session:
    """The per-request state of a batch, advanced once per forward pass of the model."""

    def __init__(self, markers: dict[str, int] | None = None, *, history: bool = False):
        self.markers = dict(markers or {})
        self.history = history
        self.rows: list[RowState] | None = None
        self.width = 0  # physical positions already in the KV cache
        self.fresh = False
        self.current: list[PassRow] = []
        self._prompt_lengths = self._spans = None

    def expect(self, prompt_lengths=None, role_spans=None) -> None:
        """Describe every fresh pass: real prompt tokens per row (the rest are generated, for
        scoring a full sequence without a cache) and unpadded ``(start, end, role)`` spans."""
        self._prompt_lengths, self._spans = prompt_lengths, role_spans

    def advance(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None,
                past: int) -> list[PassRow]:
        batch, width = input_ids.shape
        valid = (torch.ones(batch, width, dtype=torch.bool) if attention_mask is None
                 else attention_mask[:, -width:].bool().cpu())
        ids = input_ids.cpu()
        self.fresh = past == 0
        if self.fresh:
            trackers = lambda: {h: PhaseTracker(self.markers, include_history=h)  # noqa: E731
                                for h in ((False, True) if self.history else (False,))}
            self.rows, self.width = [RowState(trackers()) for _ in range(batch)], 0
            lengths, spans = self._prompt_lengths, self._spans
            for name, given in (("prompt_lengths", lengths), ("role_spans", spans)):
                if given is not None and len(given) != batch:
                    raise SessionError("batch_mismatch", f"{name} has {len(given)} rows, batch has {batch}")
        elif self.rows is None or past != self.width or len(self.rows) != batch:
            raise SessionError("cache_mismatch", f"cache holds {past} positions, session expected "
                               f"{self.width} for {0 if self.rows is None else len(self.rows)} rows")
        self.current = []
        for b, row in enumerate(self.rows):
            cols = valid[b].nonzero().flatten().tolist()
            self.current.append(row.consume(
                ids[b, cols].tolist(), cols, fresh=self.fresh,
                prompt_len=None if not self.fresh or lengths is None else lengths[b],
                spans=None if not self.fresh or spans is None else spans[b]))
        self.width = past + width
        return self.current


def role_spans(loaded, prompt, *, system: str | None = None, thinking: bool = False) -> list:
    """Unpadded half-open ``(start, end, role)`` token spans of a rendered chat prompt.

    Each message's span ends where the conversation rendered up to it ends; the generation
    prompt is the assistant's. Refuses a template that does not render conversations as
    token prefixes of the full prompt, rather than guess spans."""
    messages = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else list(prompt)
    if system is not None:
        messages = [{"role": "system", "content": system}, *messages]
    tok, adapter = loaded.tokenizer, loaded.adapter

    def encode(msgs, generation):
        text = adapter.chat_text(tok, msgs, thinking=thinking, add_generation_prompt=generation)
        return tok.encode(text, add_special_tokens=False)

    full, spans, start = encode(messages, True), [], 0
    for k, message in enumerate(messages, 1):
        prefix = encode(messages[:k], False)
        end = len(prefix)
        if prefix != full[:end]:
            raise SessionError("role_spans_unavailable", "the chat template does not render "
                               "conversations as prefixes; role spans cannot be computed")
        spans.append((start, end, message["role"]))
        start = end
    spans.append((start, len(full), "assistant"))
    return spans


def companion_hook(session: Session, name: str):
    """Forward hook for module ``name``: add each row group's companion LoRA delta (float32).

    Registered before any steering hook, so steering acts on base-plus-companion. The
    ``unsteered_prompt`` pre-read sees the stock base, without companions."""

    def hook(module, args, output):
        if getattr(session, "pre_read", False):
            return None
        x, out = args[0], None
        for stack, rows in session.groups:
            parts = [c for c in getattr(stack, "companions", ()) if name in c.deltas]
            if not parts:
                continue
            whole = len(rows) == x.shape[0]
            index = torch.tensor(rows, device=x.device)
            sub = (x if whole else x.index_select(0, index)).float()
            delta = sum(c.scale * (sub @ c.deltas[name][0].T) @ c.deltas[name][1].T for c in parts)
            current = output if out is None else out
            part = current if whole else current.index_select(0, index)
            part = (part.float() + delta).to(output.dtype)
            out = part if whole else current.index_copy(0, index, part)
        return out

    return hook
