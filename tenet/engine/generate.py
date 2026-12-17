"""One deterministic generation helper shared by every variant in a comparison.

Greedy decoding with left padding is batch-invariant in fp32 on CPU (up to float
ties); that is what the tests show. In bf16 or on GPU, batched and unbatched kernels
(matmuls, Gated DeltaNet) can differ, so a comparison must keep the batch composition
(``batch_size`` and prompt order) fixed across variants; ``Generation.batch_size``
records it. Sampling (``temperature > 0``) is reproducible for a fixed seed and batch
composition.
"""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass

import torch

Prompt = str | list[dict]


@dataclass
class Generation:
    """Per-prompt results in input order. ``token_ids`` are the new tokens through the first
    stop token; ``logits`` (if requested) are float32 CPU ``(len(token_ids[i]), vocab)``
    raw next-token logits per generated step, for KL against another variant."""

    prompts: list[str]
    prompt_lengths: list[int]
    token_ids: list[list[int]]
    text: list[str]
    logits: list[torch.Tensor] | None = None
    batch_size: int = 0


def render(
    loaded, prompts: Sequence[Prompt], *, system: str | None = None, thinking: bool = False,
    raw: bool = False,
) -> list[str]:
    """Apply the chat template to each prompt; ``raw=True`` uses strings as given."""
    if raw:
        if not all(isinstance(p, str) for p in prompts):
            raise TypeError("raw prompts must be strings")
        return list(prompts)
    return [
        loaded.adapter.chat_text(loaded.tokenizer, p, system=system, thinking=thinking)
        for p in prompts
    ]


def left_pad(loaded, texts: Sequence[str]) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    """Tokenize and left-pad; return ``input_ids``, ``attention_mask`` and prompt lengths."""
    tok = loaded.tokenizer
    rows = [tok.encode(t, add_special_tokens=False) for t in texts]
    pad = _pad_id(loaded)
    width = max(len(r) for r in rows)
    ids = torch.full((len(rows), width), pad, dtype=torch.long)
    mask = torch.zeros((len(rows), width), dtype=torch.long)
    for i, row in enumerate(rows):
        ids[i, width - len(row) :] = torch.tensor(row, dtype=torch.long)
        mask[i, width - len(row) :] = 1
    return ids.to(loaded.device), mask.to(loaded.device), [len(r) for r in rows]


def _pad_id(loaded) -> int:
    pad = loaded.tokenizer.pad_token_id
    return pad if pad is not None else loaded.adapter.stop_token_ids(loaded.tokenizer)[-1]


@torch.no_grad()
def generate(
    loaded, prompts: Sequence[Prompt], *, system: str | None = None, thinking: bool = False,
    raw: bool = False, max_new_tokens: int = 64, temperature: float = 0.0, seed: int = 0,
    batch_size: int | None = None, return_logits: bool = False, steering=None,
) -> Generation:
    """Generate for every prompt with identical settings.

    ``prompts`` are user messages or message lists, rendered with the family's
    chat template (``thinking`` and ``system`` apply to all). Hooks registered
    on ``loaded`` stay active for the whole call. ``steering`` is a compiled stack
    for every prompt, or a list with one per prompt (None leaves a prompt unsteered);
    positions, phases and gates follow each request across cached decoding steps.
    """
    from transformers import GenerationConfig

    if temperature < 0 or max_new_tokens < 1:
        raise ValueError("need temperature >= 0 and max_new_tokens >= 1")
    if batch_size is not None and batch_size < 1:
        raise ValueError("batch_size must be None (all prompts at once) or >= 1")
    texts = render(loaded, prompts, system=system, thinking=thinking, raw=raw)
    stops = loaded.adapter.stop_token_ids(loaded.tokenizer)
    sample = temperature > 0
    # Every sampling knob is set explicitly so a checkpoint's own
    # generation_config (Qwen ships sampling defaults) never leaks in.
    # Under greedy, transformers would otherwise copy those sampling defaults into the
    # config and warn that they are ignored; its own neutral values mean "unset".
    knobs = ({"temperature": temperature, "top_k": 0, "top_p": 1.0, "min_p": 0.0} if sample
             else {"temperature": 1.0, "top_k": 50, "top_p": 1.0})
    config = GenerationConfig(
        **knobs, max_new_tokens=max_new_tokens, do_sample=sample, repetition_penalty=1.0,
        num_beams=1, eos_token_id=stops, pad_token_id=_pad_id(loaded),
        output_logits=return_logits, return_dict_in_generate=True,
    )
    if isinstance(steering, (list, tuple)) and len(steering) != len(texts):
        raise ValueError(f"steering has {len(steering)} stacks for {len(texts)} prompts")
    size = batch_size or max(len(texts), 1)
    result = Generation([], [], [], [], [] if return_logits else None, batch_size=size)
    for start in range(0, len(texts), size):
        chunk = texts[start : start + size]
        ids, mask, lengths = left_pad(loaded, chunk)
        torch.manual_seed(seed)
        rows = slice(start, start + size)
        with _steered(loaded, steering, prompts[rows], rows, system=system, thinking=thinking, raw=raw):
            out = loaded.model.generate(input_ids=ids, attention_mask=mask, generation_config=config)
        new = out.sequences[:, ids.shape[1] :].cpu()
        step_logits = torch.stack(out.logits, dim=1).float().cpu() if return_logits else None
        for i, text in enumerate(chunk):
            row = new[i].tolist()
            end = next((j + 1 for j, t in enumerate(row) if t in stops), len(row))
            row = row[:end]
            result.prompts.append(text)
            result.prompt_lengths.append(lengths[i])
            result.token_ids.append(row)
            result.text.append(loaded.tokenizer.decode(row, skip_special_tokens=True))
            if step_logits is not None:
                result.logits.append(step_logits[i, :end].clone())
    return result


def _steered(loaded, steering, prompts, rows: slice, *, system, thinking, raw):
    """The steering context for one generate chunk (role spans only when an op needs them)."""
    if steering is None:
        return nullcontext()
    from .session import role_spans
    from .steer import steering as steer

    chunk = steering[rows] if isinstance(steering, (list, tuple)) else steering
    stacks = chunk if isinstance(chunk, (list, tuple)) else [chunk]
    spans = None
    if any(c is not None and c.needs_spans for c in stacks):
        if raw:
            raise ValueError("ops that select roles or history phases need chat prompts, not raw=True")
        spans = [role_spans(loaded, p, system=system, thinking=thinking) for p in prompts]
    return steer(loaded, chunk, role_spans=spans)
