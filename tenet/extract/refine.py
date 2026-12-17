"""End-to-end gradient refinement of a clamp spec with the base frozen.

Trainable: read and write rows, thresholds and per-layer weights, initialised from the closed
form (``tenet.extract.estimate`` and ``tenet.extract.methods.clamp``). The reference means
stay fixed. The loss is::

    L = L_behavior + beta * L_retain + eta * L_hold + rho * sum_l |lambda_l|
        + zeta * sum_l (|delta_l - delta_l0|^2 / |delta_l0|^2 + |w_l - w_l0|^2 / |w_l0|^2)

``L_behavior`` is a differentiable scorer of the first-answer-position logits [B, V]; the
default is the log-odds of a token set (for refusal concepts, the family's refusal-opening
tokens, supplied by the caller), lowered to suppress and raised to induce. ``L_retain`` and
``L_hold`` are per-token KL(base || steered) over the base model's own greedy continuations
of benign and protected prompts. Optimiser: AdamW, cosine decay, learning rate 1e-3 on
directions and 1e-2 on scalars, batch 16, 300 steps (starting settings); beta,
eta, rho and zeta defaults are unmeasured starting points. The run checkpoints to
``workdir/state.pt`` and resumes from it, and writes ``workdir/trace.json``.
Prompts are passed straight to the model; nothing here logs or stores their text.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import torch
from torch import Tensor

from tenet.engine.generate import generate, render
from tenet.engine.sites import register_site_hook
from tenet.extract.methods.clamp import ClampSpec, TokenPolicy


@dataclass(frozen=True)
class RefineConfig:
    steps: int = 300
    batch_size: int = 16
    lr_directions: float = 1e-3
    lr_scalars: float = 1e-2
    beta: float = 1.0
    eta: float = 1.0
    rho: float = 1e-3
    zeta: float = 1e-2
    max_new_tokens: int = 32
    checkpoint_every: int = 25
    seed: int = 0


@dataclass(frozen=True)
class TokenLogOdds:
    token_ids: tuple[int, ...]
    increase: bool = False

    def __call__(self, logits: Tensor) -> Tensor:
        chosen = torch.zeros(logits.shape[-1], dtype=torch.bool, device=logits.device)
        chosen[list(self.token_ids)] = True
        odds = logits[:, chosen].logsumexp(-1) - logits[:, ~chosen].logsumexp(-1)
        return (-odds if self.increase else odds).mean()


def token_log_odds(token_ids: Sequence[int], *, increase: bool = False) -> TokenLogOdds:
    """First-answer log-odds loss with explicit intent and resumable identity."""
    if not len(token_ids):
        raise ValueError("token_ids must not be empty")
    return TokenLogOdds(tuple(int(i) for i in token_ids), increase)


class _Params(torch.nn.Module):
    def __init__(self, spec: ClampSpec, device):
        super().__init__()
        f = dict(device=device, dtype=torch.float32)
        self.read = torch.nn.Parameter(spec.read.to(**f).clone())
        self.write = torch.nn.Parameter(spec.write.to(**f).clone())
        self.tau = torch.nn.Parameter(torch.nan_to_num(spec.tau.to(**f), posinf=1e4, neginf=-1e4))
        self.weight = torch.nn.Parameter(spec.weight.to(**f).clone())
        self.register_buffer("ref_mean", spec.ref_mean.to(**f).clone())
        self.register_buffer("open", ~torch.isfinite(spec.tau.to(device)))


def _hook(params, i, sign, scale):
    def fn(h):
        a = (h.float() - params.ref_mean[i]) @ params.read[i].T
        excess = torch.relu(sign * (a - params.tau[i])).masked_fill(params.open[i], 0.0)
        return h.float() - sign * params.weight[i] * scale.value[..., None] * (excess @ params.write[i])
    return fn


class _Scale:
    value: Tensor  # [B, T] per-position phase scale for the current batch


def _rows(loaded, prompts, continuations=None):
    """Token rows: rendered prompt, plus the base continuation when given."""
    tok = loaded.tokenizer
    rows = [tok.encode(t, add_special_tokens=False) for t in render(loaded, prompts)]
    lengths = [len(r) for r in rows]
    return [r + list(c) for r, c in zip(rows, continuations)] if continuations else rows, lengths


def _batch(loaded, rows, lengths, policy: TokenPolicy):
    width = max(len(r) for r in rows)
    pad = loaded.tokenizer.pad_token_id or 0
    ids = torch.full((len(rows), width), pad, dtype=torch.long)
    mask, scale = torch.zeros_like(ids), torch.zeros(len(rows), width)
    targets = torch.zeros(len(rows), width, dtype=torch.bool)
    for b, (row, n) in enumerate(zip(rows, lengths)):
        start = width - len(row)
        ids[b, start:], mask[b, start:] = torch.tensor(row), 1
        end = start + n  # first response position
        scale[b, max(start, end - policy.post_tokens):end] = policy.post_weight
        scale[b, end:] = policy.answer_weight
        targets[b, end - 1:width - 1] = True  # positions predicting response tokens
    dev = loaded.device
    return ids.to(dev), mask.to(dev), scale.to(dev), targets.to(dev)


def _kl(base_logits, logits, targets):
    p = base_logits[targets].float().log_softmax(-1)
    q = logits[targets].float().log_softmax(-1)
    return (p.exp() * (p - q)).sum(-1).mean()


class Refiner:
    """Holds the frozen model, data and trainable spec; ``run`` trains, ``evaluate`` scores.

    ``behavior_loss`` must return a scalar mean over prompts, not a sum. Chunked
    evaluation combines these means weighted by the number of prompts.
    """

    def __init__(self, loaded, spec: ClampSpec, *, behavior_prompts, retain_prompts, hold_prompts=(),
                 behavior_loss: Callable[[Tensor], Tensor], policy: TokenPolicy = TokenPolicy(),
                 config: RefineConfig = RefineConfig(), continuations: dict | None = None, behavior_loss_id: str | None = None):
        self.loaded, self.init, self.policy, self.config = loaded, spec, policy, config
        if isinstance(behavior_loss, TokenLogOdds):
            if behavior_loss.increase != (spec.intent == "induce"):
                raise ValueError("behavior loss direction disagrees with spec intent")
            behavior_loss_id = asdict(behavior_loss)
        elif not behavior_loss_id:
            raise ValueError("custom scorers need a stable behavior_loss_id covering their configuration")
        self.behavior_loss, self.behavior_loss_id = behavior_loss, behavior_loss_id
        for p in loaded.model.parameters():
            p.requires_grad_(False)
        loaded.model.eval()
        self.params = _Params(spec, loaded.device)
        self.sign = 1.0 if spec.intent == "suppress" else -1.0
        self.sets = {"behavior": list(behavior_prompts), "retain": list(retain_prompts), "hold": list(hold_prompts)}
        if not self.sets["behavior"] or not self.sets["retain"]:
            raise ValueError("refinement needs behavior and retain prompts")
        self.continuations = continuations or {
            k: generate(loaded, v, max_new_tokens=config.max_new_tokens).token_ids
            for k, v in self.sets.items() if k != "behavior" and v}

    def _forward(self, ids, mask, scale, steered=True):
        holder = _Scale()
        holder.value = scale
        with ExitStack() as stack:
            if steered:
                for i, layer in enumerate(self.init.layers):
                    stack.enter_context(register_site_hook(
                        self.loaded, "resid_post", layer, _hook(self.params, i, self.sign, holder)))
            return self.loaded.model(input_ids=ids, attention_mask=mask).logits

    def _set_loss(self, name: str, picks: list[int]) -> tuple[Tensor, int]:
        """Loss on one set and its weight: prompts for behavior, scored tokens for retain/hold."""
        if name == "behavior":
            rows, lengths = _rows(self.loaded, [self.sets[name][j] for j in picks])
            ids, mask, scale, _ = _batch(self.loaded, rows, lengths, self.policy)
            return self.behavior_loss(self._forward(ids, mask, scale)[:, -1].float()), len(picks)
        rows, lengths = _rows(self.loaded, [self.sets[name][j] for j in picks],
                              [self.continuations[name][j] for j in picks])
        ids, mask, scale, targets = _batch(self.loaded, rows, lengths, self.policy)
        with torch.no_grad():
            base = self._forward(ids, mask, scale, steered=False)
        return _kl(base, self._forward(ids, mask, scale), targets), int(targets.sum())

    def _total(self, out: dict[str, Tensor]) -> dict[str, Tensor]:
        p, init = self.params, self.init
        out["l1"] = p.weight.abs().sum()
        out["trust"] = sum(((x - x0.to(x)).square().sum((-1, -2)) / x0.to(x).square().sum((-1, -2)).clamp_min(1e-12)).sum()
                           for x, x0 in ((p.write, init.write), (p.read, init.read)))
        c = self.config
        out["loss"] = (out["behavior"] + c.beta * out["retain"] + c.eta * out["hold"]
                       + c.rho * out["l1"] + c.zeta * out["trust"])
        return out

    def _losses(self, picks: dict[str, list[int]]) -> dict[str, Tensor]:
        zero = torch.zeros((), device=self.loaded.device)
        return self._total({name: self._set_loss(name, picks[name])[0] if picks.get(name) else zero
                            for name in ("behavior", "retain", "hold")})

    @torch.no_grad()
    def evaluate(self, batch_size: int | None = None) -> dict[str, float]:
        """Losses over every prompt of each set (no sampling).

        Runs in chunks of ``batch_size`` (default ``config.batch_size``) so a large set
        fits in memory; chunks are weighted as one batch would weigh them (behavior per
        prompt, retain and hold per scored token).
        """
        size = batch_size or self.config.batch_size
        out = {}
        for name in ("behavior", "retain", "hold"):
            n = len(self.sets[name])
            parts = [self._set_loss(name, list(range(i, min(i + size, n)))) for i in range(0, n, size)]
            total = sum(w for _, w in parts)
            out[name] = (sum(v * w for v, w in parts) / total if total
                         else torch.zeros((), device=self.loaded.device))
        return {k: float(v) for k, v in self._total(out).items()}

    def spec(self) -> ClampSpec:
        p = self.params
        tau = torch.where(p.open, self.init.tau.to(p.tau.device), p.tau.detach())
        return replace(self.init, read=p.read.detach().cpu(), write=p.write.detach().cpu(),
                       tau=tau.cpu(), weight=p.weight.detach().cpu())

    def run(self, workdir) -> tuple[ClampSpec, list[dict]]:
        c, workdir = self.config, Path(workdir)
        workdir.mkdir(parents=True, exist_ok=True)
        p = self.params
        opt = torch.optim.AdamW([{"params": [p.read, p.write], "lr": c.lr_directions},
                                 {"params": [p.tau, p.weight], "lr": c.lr_scalars}], weight_decay=0.0)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, c.steps) / c.steps)))
        def digest(value):
            return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()

        tensors = []
        for name in ("read", "write", "tau", "weight", "ref_mean"):
            t = getattr(self.init, name).detach().cpu().contiguous()
            tensors.append([str(t.dtype), list(t.shape), hashlib.sha256(t.view(torch.uint8).numpy().tobytes()).hexdigest()])
        key = digest([asdict(c), asdict(self.policy), self.init.layers, self.init.intent, tensors,
                      {k: digest(v) for k, v in self.sets.items()}, digest(self.continuations), self.behavior_loss_id])
        state_path, trace, step = workdir / "state.pt", [], 0
        if state_path.exists():
            state = torch.load(state_path, map_location=self.loaded.device, weights_only=False)
            if state["key"] != key:
                raise ValueError(f"{state_path} belongs to a run with other settings; use a new workdir")
            p.load_state_dict(state["params"])
            opt.load_state_dict(state["opt"])
            sched.load_state_dict(state["sched"])
            trace, step, self.continuations = state["trace"], state["step"], state["continuations"]

        def save():
            torch.save({"key": key, "params": p.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "trace": trace, "step": step, "continuations": self.continuations}, state_path)
            (workdir / "trace.json").write_text(json.dumps({"config": asdict(c), "trace": trace}, indent=1) + "\n")

        while step < c.steps:
            g = torch.Generator().manual_seed(c.seed * 1_000_003 + step)
            picks = {k: torch.randperm(len(v), generator=g)[: c.batch_size].tolist() for k, v in self.sets.items()}
            losses = self._losses(picks)
            opt.zero_grad()
            losses["loss"].backward()
            opt.step()
            with torch.no_grad():
                p.weight.clamp_(min=0)
            sched.step()
            step += 1
            trace.append({"step": step, "lr": sched.get_last_lr()[0], **{k: float(v.detach()) for k, v in losses.items()}})
            if step % c.checkpoint_every == 0 or step == c.steps:
                save()
        return self.spec(), trace
