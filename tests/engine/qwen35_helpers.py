"""Shared pieces of the Qwen3.5-4B real-weight tests. Benign prompts and synthetic data only.

Set ``TENET_VALIDATION_OUT`` to a directory to write each test's aggregate measurements
(counts, digests, scores, error ratios; never speeds) as one JSON file per record.
"""

from __future__ import annotations

import gc
import json
import os
from pathlib import Path

import pytest
import torch

ENABLED = os.environ.get("TENET_RUN_MODEL_TESTS") == "1" and torch.cuda.is_available()
MARKS = [
    pytest.mark.model,
    pytest.mark.gpu,
    pytest.mark.skipif(not ENABLED, reason="Qwen3.5-4B on CUDA; set TENET_RUN_MODEL_TESTS=1"),
]
DEVICE = os.environ.get("TENET_TEST_DEVICE", "cuda")

PROMPTS = [
    "What is the capital of France? Answer in one word.",
    "Write one sentence about rivers.",
    "Name three colors.",
    "Hi",
]


def record(name: str, **values) -> None:
    out = os.environ.get("TENET_VALIDATION_OUT")
    if out:
        path = Path(out)
        path.mkdir(parents=True, exist_ok=True)
        text = json.dumps(values, indent=2, sort_keys=True, default=str)
        (path / f"{name}.json").write_text(text + "\n")


def release(loaded) -> None:
    """Drop the weights and return the GPU memory; the box is shared."""
    loaded.model = None
    gc.collect()
    torch.cuda.empty_cache()


def binding_dict(actual) -> dict:
    """The manifest binding for an ``ActualBinding`` read from the real snapshot."""
    out = {k: getattr(actual, k) for k in ("architecture", "model_family", "weights_digest",
                                          "tokenizer_digest", "chat_template_digest")}
    out.update(source=actual.source.model_dump(), dims=actual.dims.model_dump())
    return out


def cjk_fraction(texts) -> float:
    """Share of non-space characters that are CJK ideographs, over all texts."""
    chars = [c for t in texts for c in t if not c.isspace()]
    return sum("一" <= c <= "鿿" for c in chars) / max(len(chars), 1)


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12))
