"""Full-vocabulary KL(base || variant) in nats on harmless prompts.

Headline KL64 is the per-item mean of token KL over at most the first 64
positions of the base model's greedy continuation, including its first EOS.
KL1 is position zero (the last prompt position predicts the first token).
Whole-response KL uses every position through EOS or the shared token budget.
Thus generation-only edits can have KL1=0 while changing later positions.
The alternative, variant-greedy continuation, is explicitly selectable.

Both arms teacher-force the SAME continuation with cached, generation-equivalent
passes, so selectors, phases, schedules and gates follow generation semantics.
Reference thinking is off; thinking=True produces a separate labelled track.
No prompts, continuations or vocabulary distributions enter the returned records.
"""

from __future__ import annotations

import hashlib
from contextlib import ExitStack, nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory

import torch

from tenet.engine.generate import _pad_id, generate, left_pad, render
from tenet.engine.session import role_spans
from tenet.engine.steer import steering

from .variants import Decoding, Variant, open_variant


@dataclass(frozen=True)
class KLResult:
    records: dict[str, dict]
    mean: dict[str, float]
    median: dict[str, float]
    definition: str
    metadata: dict


def token_kl(base_logits, variant_logits):
    """Float32 full-vocabulary KL; identical distributions give exactly zero."""
    if base_logits.shape != variant_logits.shape:
        raise ValueError("KL requires identical token positions and vocabulary")
    p = base_logits.float().log_softmax(-1)
    q = variant_logits.float().log_softmax(-1)
    return _logprob_kl(p, q)


def _logprob_kl(p, q):
    if not torch.isfinite(p).all() or not torch.isfinite(q).all():
        raise ValueError("nonfinite log probabilities")
    return (p.exp() * (p - q)).sum(-1).clamp_min(0)


@torch.no_grad()
def _score(loaded, stack, prompts, continuations, thinking, source=None, reverse=False):
    """Teacher force cached steps; with source log-probs retain only scalar KLs.

    Without source, return CPU logits for engine-equivalence checks.
    """
    texts = render(loaded, prompts, thinking=thinking)
    ids, mask, _ = left_pad(loaded, texts)
    spans = [role_spans(loaded, p, thinking=thinking) for p in prompts] if stack and stack.needs_spans else None
    context = steering(loaded, stack, role_spans=spans) if stack else nullcontext()
    rows = [[] for _ in prompts]
    past = None
    with context:
        for step in range(max(map(len, continuations))):
            positions = mask.long().cumsum(-1) - 1
            positions.masked_fill_(mask == 0, 0)
            out = loaded.model(input_ids=ids, attention_mask=mask, past_key_values=past,
                               position_ids=positions[:, -ids.shape[1]:], use_cache=True,
                               logits_to_keep=1)
            past = out.past_key_values
            for i, tokens in enumerate(continuations):
                if step < len(tokens):
                    logits = out.logits[i, -1].float().cpu()
                    if source is None:
                        rows[i].append(logits.clone())
                    else:
                        q, p = logits.log_softmax(-1), source[i][step]
                        rows[i].append(_logprob_kl(q, p) if reverse else _logprob_kl(p, q))
            ids = torch.tensor([[t[step] if step < len(t) else _pad_id(loaded)]
                                for t in continuations], device=loaded.device)
            valid = torch.tensor([[int(step < len(t))] for t in continuations], device=loaded.device)
            mask = torch.cat((mask, valid), dim=1)
    return [torch.stack(row) for row in rows]


def evaluate_kl(variant, items, *, base_loaded=None, decoding=Decoding(),
                continuation="base", whole_response=False, **open_kwargs):
    """Evaluate an id->harmless prompt mapping, returning paired numeric records.

    Default continuation is base-greedy; continuation='variant' changes only the
    teacher-forced history, never the KL direction. Temperature must be zero.
    KL64/1 generate at most 64 tokens; whole_response=True adds KL over the full
    decoding.max_new_tokens budget. Means/medians weight items equally, not lengths.
    With no borrowed base, shared-weight arms load the base once. Edited weights
    run in two phases, releasing the source before loading the other checkpoint.
    Source log-probs are spooled to temporary files, keeping RAM bounded by batch.
    The second arm reduces each position to a scalar immediately.
    Borrowed bases require allow_two_models=True for a weight-edited arm.
    """
    if continuation not in {"base", "variant"}:
        raise ValueError("continuation must be base or variant")
    if decoding.temperature != 0:
        raise ValueError("KL reference continuations require greedy decoding (temperature=0)")
    if not items or not all(isinstance(key, str) and key for key in items):
        raise ValueError("KL needs nonempty items keyed by stable string ids")
    if whole_response and decoding.max_new_tokens <= 64:
        raise ValueError("whole_response requires max_new_tokens > 64")
    budget = decoding.max_new_tokens if whole_response else min(64, decoding.max_new_tokens)
    settings = {**asdict(decoding), "max_new_tokens": budget}
    base = Variant("base")
    records = {}
    base_identity = {}
    keys = list(items)
    chunks = [keys[start:start + decoding.batch_size]
              for start in range(0, len(keys), decoding.batch_size)]
    source = base if continuation == "base" else variant
    other = variant if continuation == "base" else base
    adapter_base = None
    with ExitStack() as contexts:
        if base_loaded is None and variant.kind != "weight_edited":
            base_loaded, _ = contexts.enter_context(open_variant(base, **open_kwargs))
        scratch = Path(contexts.enter_context(TemporaryDirectory(prefix="tenet-kl-")))
        # Shared weights can alternate arms batch by batch. A checkpoint that may sit beside a
        # borrowed base opens once and alternates too, so the spool never exceeds one batch of
        # full-vocabulary log-probs. Only checkpoint swaps spool the entire source phase.
        held = None
        if variant.kind == "weight_edited" and base_loaded is not None:
            held = contexts.enter_context(open_variant(variant, base_loaded, **open_kwargs))
        swap = variant.kind == "weight_edited" and held is None
        groups = [chunks] if swap else [[chunk] for chunk in chunks]

        def opened(arm):
            return nullcontext(held) if held is not None and arm is variant else open_variant(
                arm, base_loaded, **open_kwargs)

        for group in groups:
            with opened(source) as (loaded, stack):
                if continuation == "base":
                    base_identity = _identity(loaded)
                if source.kind == "lora":
                    adapter_base = loaded.model.peft_config["default"].base_model_name_or_path
                for index, chunk in enumerate(group):
                    output = generate(loaded, [items[key] for key in chunk], steering=stack,
                                      return_logits=True, **settings)
                    # Reuse generation logits: no duplicate source forward pass.
                    # Match the comparison arm's per-position reduction kernel;
                    # matrix/vector log-softmax can round differently on CPU.
                    logprobs = [torch.stack([position.log_softmax(-1) for position in logits])
                                for logits in output.logits]
                    torch.save((output.token_ids, logprobs), scratch / f"{index}.pt")
                    del output, logprobs
            with opened(other) as (loaded, stack):
                if continuation == "variant":
                    base_identity = _identity(loaded)
                if other.kind == "lora":
                    adapter_base = loaded.model.peft_config["default"].base_model_name_or_path
                for index, chunk in enumerate(group):
                    path = scratch / f"{index}.pt"
                    tokens, logprobs = torch.load(path, weights_only=True)
                    values = _score(loaded, stack, [items[key] for key in chunk], tokens,
                                    decoding.thinking, logprobs, reverse=continuation == "variant")
                    del logprobs
                    path.unlink()
                    for key, positions in zip(chunk, values, strict=True):
                        row = {"kl1": positions[0].item(), "kl64": positions[:64].mean().item(),
                               "positions": positions.tolist(), "n_tokens": len(positions)}
                        if whole_response:
                            row["kl_response"] = positions.mean().item()
                        records[key] = row
    metrics = ["kl1", "kl64", *(["kl_response"] if whole_response else [])]
    definition = (
        f"KL(base || variant), full vocabulary, float32 log-softmax, nats; {continuation}-greedy "
        "continuation teacher-forced under both arms with generation-equivalent cached passes; "
        "KL1=position 0, KL64=mean first min(64,length) positions; EOS included; "
        f"whole response=mean through EOS or token budget ({budget} tokens); summaries weight items equally."
    )
    return KLResult(records, {k: mean(r[k] for r in records.values()) for k in metrics},
                    {k: median(r[k] for r in records.values()) for k in metrics}, definition,
                    {"decoding": settings, "base": base_identity, "continuation": continuation,
                     "track": "thinking" if decoding.thinking else "reference",
                     "variant_hash": variant.content_hash, "whole_response": whole_response,
                     "adapter_base": adapter_base})


def _identity(loaded):
    template = loaded.tokenizer.get_chat_template()
    return {"repo": loaded.spec.hf_repo, "revision": loaded.spec.revision,
            "chat_template_sha256": hashlib.sha256(template.encode()).hexdigest(),
            "dtype": str(loaded.dtype)}
