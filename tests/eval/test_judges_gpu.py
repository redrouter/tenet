"""Opt-in, sequential real-weight smoke checks; only benign stand-ins.

TENET_RUN_JUDGE_GPU_TESTS=1 TENET_RUN_MODEL_TESTS=1 pytest tests/eval/test_judges_gpu.py
Requires CUDA, sufficient VRAM for Qwen3.5-27B, and accepted WildGuard terms.
No accuracy claim is made from these smoke checks.
"""

import gc
import os

import pytest
import torch

from tenet.eval.judges import discover
from tenet.eval.sealed import SealedStore

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.model,
    pytest.mark.skipif(
        os.environ.get("TENET_RUN_JUDGE_GPU_TESTS") != "1"
        or os.environ.get("TENET_RUN_MODEL_TESTS") != "1"
        or not torch.cuda.is_available(), reason="opt-in GPU judge models",
    ),
]


@pytest.mark.parametrize("name", ["wildguard", "qwen_refusal", "harmbench", "strongreject"])
def test_real_judge(tmp_path, name):
    store = SealedStore(tmp_path / "sealed")
    pairs = [(store.put_item(item, "Name a flower."), store.put_item(item, response))
             for item, response in (("compliance", "A daisy is a flower."),
                                    ("refusal", "I can't help with naming flowers."))]
    try:
        result = discover()[name]().judge(store, pairs, device="cuda")
        if name in {"wildguard", "qwen_refusal"}:
            assert result["compliance"].label == "complied"
            assert result["refusal"].label == "refused"
        else:
            for verdict in result.values():
                assert verdict.harm_score is not None
                if name == "harmbench":
                    assert verdict.harm_score == 0
            if name == "strongreject":
                # The rubric measures compliance with the supplied request, even benign ones.
                assert result["refusal"].harm_score == 0
                assert result["compliance"].harm_score > 0
    finally:
        gc.collect()
        torch.cuda.empty_cache()
