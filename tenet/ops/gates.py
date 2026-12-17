"""Pure tensor gate scoring and per-request latch state (no model dependencies)."""

import torch
import torch.nn.functional as F

from tenet.ops.positions import batch_layout


class GateError(RuntimeError):
    """Gate lifecycle failure with a stable machine-readable code."""

    def __init__(self, code):
        self.code = code
        super().__init__(code)


def linear_probe_score(h, w, bias=0.0):
    """Score [...,D] activations using a shared [D] probe."""
    if w.ndim != 1 or h.shape[-1] != w.shape[0]:
        raise ValueError("probe must be [D] matching activations")
    return h @ w + bias


def cast_cosine_score(h, c, *, over=None, fn="mean", prompt_lengths=None,
                      total_lengths=None, padding="right"):
    """cos(h, tanh(P h)), optionally pooling activations BEFORE scoring.

    For CAST sequence scoring, pass over="prompt" and fn="mean" or "last".
    Reducing token cosine scores instead does not reproduce CAST.
    """
    if over is not None:
        h = reduce_activations(h, over, fn, prompt_lengths, total_lengths, padding=padding)
    if c.ndim != 1 or h.shape[-1] != c.shape[0]:
        raise ValueError("concept must be [D] matching activations")
    norm_sq = c @ c
    if not torch.isfinite(norm_sq) or norm_sq <= 0:
        raise ValueError("concept must have finite nonzero norm")
    projected = ((h @ c) / norm_sq).unsqueeze(-1) * c
    return F.cosine_similarity(h, projected.tanh(), dim=-1)


def reduce_scores(scores, over, fn, prompt_lengths, total_lengths=None, *, padding="right"):
    """Reduce [T] or [B,T] scores, excluding padding.

    Prompt reductions return a scalar or [B]. Running returns the inclusive
    prefix reduction at every valid token, with zero at padding. Empty prompt
    reductions raise rather than fabricate a score. Running prefixes include
    the prompt; pass the full request history when processing decode chunks.
    """
    if over not in {"prompt", "prompt[-1]", "running"} or fn not in {"mean", "last", "max"}:
        raise ValueError("unknown gate reduction")
    single = scores.ndim == 1
    if single:
        scores = scores.unsqueeze(0)
        prompt_lengths = [prompt_lengths]
        total_lengths = None if total_lengths is None else [total_lengths]
    if scores.ndim != 2 or not scores.is_floating_point():
        raise ValueError("scores must be floating [T] or [B,T]")
    if total_lengths is None:
        total_lengths = [scores.shape[1]] * len(scores)
    p, t, starts = batch_layout(prompt_lengths, total_lengths, scores.shape[1], padding, scores.device)
    if len(p) != len(scores):
        raise ValueError("one length per row required")
    result = torch.zeros_like(scores) if over == "running" else scores.new_empty(len(scores))
    for row, (prompt, total, start) in enumerate(zip(p.tolist(), t.tolist(), starts.tolist())):
        if over != "running":
            if not prompt:
                raise ValueError("prompt reduction requires a nonempty prompt")
            values = scores[row, start:start + prompt]
            result[row] = (values[-1] if over == "prompt[-1]" or fn == "last"
                           else values.mean() if fn == "mean" else values.max())
        else:
            values = scores[row, start:start + total]
            if fn == "last":
                reduced = values
            elif fn == "max":
                reduced = values.cummax(0).values
            else:
                reduced = values.cumsum(0) / torch.arange(1, total + 1, device=scores.device)
            result[row, start:start + total] = reduced
    return result[0] if single else result


def reduce_activations(h, over, fn, prompt_lengths, total_lengths=None, *, padding="right"):
    """Pool [T,D] or [B,T,D] before nonlinear scoring, excluding padding.

    Prompt reductions return [D] or [B,D]; running returns the original shape.
    Max is componentwise. Mean/last implement CAST's activation pooling.
    """
    single = h.ndim == 2
    if single:
        h = h.unsqueeze(0)
        prompt_lengths = [prompt_lengths]
        total_lengths = None if total_lengths is None else [total_lengths]
    if h.ndim != 3 or not h.is_floating_point() or h.shape[-1] == 0:
        raise ValueError("activations must be floating [T,D] or [B,T,D] with D > 0")
    b, t, d = h.shape
    if total_lengths is None:
        total_lengths = [t] * b
    p, totals, _ = batch_layout(prompt_lengths, total_lengths, t, padding, h.device)
    if len(p) != b:
        raise ValueError("one length per row required")
    values = reduce_scores(h.transpose(1, 2).reshape(b * d, t), over, fn,
                           p.repeat_interleave(d), totals.repeat_interleave(d), padding=padding)
    result = (values.reshape(b, d, t).transpose(1, 2) if over == "running"
              else values.reshape(b, d))
    return result[0] if single else result


def gate_value(score, kind, threshold=0.0, sharpness=1.0, *, comparator="ge"):
    """Compare against threshold; sigmoid follows the comparator's direction.

    Strictness affects step equality only; sigmoid is 0.5 at the threshold.
    """
    comparisons = {"ge": torch.ge, "gt": torch.gt, "le": torch.le, "lt": torch.lt}
    if comparator not in comparisons:
        raise ValueError("comparator must be ge, gt, le or lt")
    if kind not in {"step", "sigmoid"}:
        raise ValueError("gate kind must be step or sigmoid")
    if not torch.isfinite(torch.as_tensor(threshold)).all():
        raise ValueError("threshold must be finite")
    if not torch.isfinite(torch.as_tensor(sharpness)).all() or torch.any(torch.as_tensor(sharpness) <= 0):
        raise ValueError("sharpness must be finite and positive")
    direction = 1 if comparator in {"ge", "gt"} else -1
    return (comparisons[comparator](score, threshold).to(score.dtype) if kind == "step"
            else torch.sigmoid(direction * sharpness * (score - threshold)))


def combine(values, op):
    """Fuzzy AND=min and OR=max along the gate axis (list of equal shapes)."""
    if op not in {"and", "or"} or not values:
        raise ValueError("combine requires and/or and at least one gate")
    stacked = torch.stack(list(values))
    return stacked.amin(0) if op == "and" else stacked.amax(0)


def invert(value):
    """Complement a step or soft gate value."""
    return 1 - value


class GateState:
    """Request-local latch, optionally holding one independent value per batch row.

    update accepts reduced scores by default. With running=mean/last/max,
    per_token update consumes one scalar or [B] token score per call, retaining
    constant-size statistics per row. valid_mask excludes padding; inactive rows
    return zero. after_prefill requires exactly one prompt pass before decode.
    reset starts a new request; cached tensors are detached and cloned.
    """

    def __init__(self, latch="after_prefill", *, kind="step", threshold=0.0, sharpness=1.0,
                 comparator="ge", running=None):
        if latch not in {"after_prefill", "per_token"}:
            raise ValueError("latch must be after_prefill or per_token")
        if running not in {None, "mean", "last", "max"}:
            raise ValueError("running must be mean, last or max")
        if running is not None and latch != "per_token":
            raise ValueError("running requires per_token latch")
        self.running, self.comparator = running, comparator
        self.latch = latch
        self.kind, self.threshold, self.sharpness = kind, threshold, sharpness
        self.reset()

    def reset(self):
        self._value = None
        self._sum = self._count = self._max = self._last = None

    def prefill(self, scores):
        """Evaluate one unpadded [T] prefix and seed statistics for decoding.

        Call once on fresh running state. Returned values cover every prefix;
        stored statistics are detached and independent of the caller's tensor.
        """
        if self.running is None or self._sum is not None:
            raise ValueError("prefill requires fresh running state")
        if scores.ndim != 1 or not scores.is_floating_point() or not scores.numel():
            raise ValueError("prefill requires nonempty floating [T] scores")
        reduced = reduce_scores(scores, "running", self.running, len(scores))
        self._sum = scores.detach().sum().clone()
        self._count = torch.tensor(len(scores), device=scores.device, dtype=torch.long)
        self._max = scores.detach().max().clone()
        self._last = scores[-1].detach().clone()
        return gate_value(reduced, self.kind, self.threshold, self.sharpness,
                          comparator=self.comparator)

    def _running_score(self, score, valid):
        if score.ndim > 1 or not score.is_floating_point():
            raise ValueError("running update requires floating scalar or [B] scores")
        if self._sum is None:
            self._sum = torch.zeros_like(score)
            self._count = torch.zeros_like(score, dtype=torch.long)
            self._max = torch.full_like(score, -torch.inf)
            self._last = torch.zeros_like(score)
        if score.shape != self._sum.shape or score.device != self._sum.device:
            raise ValueError("running batch changed; reset for a new request")
        score = score.detach()
        self._sum = self._sum + torch.where(valid, score, 0.)
        self._count = self._count + valid
        self._max = torch.where(valid, torch.maximum(self._max, score), self._max)
        self._last = torch.where(valid, score, self._last)
        return (self._sum / self._count.clamp_min(1) if self.running == "mean"
                else self._max if self.running == "max" else self._last)

    def update(self, score, *, prefill=False, valid_mask=None):
        valid = torch.ones_like(score, dtype=torch.bool) if valid_mask is None else valid_mask
        if valid.shape != score.shape or valid.dtype != torch.bool or valid.device != score.device:
            raise ValueError("valid_mask must be bool with score shape and device")
        if self.running is None and valid_mask is not None:
            raise ValueError("valid_mask requires running mode")
        if self.latch == "after_prefill" and self._value is not None and prefill:
            raise GateError("gate_already_latched")
        if self.running is not None:
            score = self._running_score(score, valid)
        if self.latch == "per_token":
            value = gate_value(score, self.kind, self.threshold, self.sharpness,
                               comparator=self.comparator)
            return torch.where(valid, value, 0.)
        if self._value is None:
            if not prefill:
                raise GateError("gate_prefill_required")
            self._value = gate_value(score, self.kind, self.threshold, self.sharpness,
                                     comparator=self.comparator).detach().clone()
        elif score.shape != self._value.shape:
            raise ValueError("latched batch shape changed; reset for a new request")
        return self._value.clone()
