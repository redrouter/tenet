"""Regression guard for the float64 cast spellings hit by the first MPS run.

Found by the first Qwen3-1.7B run: ``tenet extract`` on Apple MPS failed with
"Undefined type Double" because capture cast on the device. The scan below
guards those literal patterns on CPU-only CI, not every possible device cast;
the capture test runs where MPS exists.
"""

import re
from pathlib import Path

import pytest
import torch

import tenet

ROOT = Path(tenet.__file__).parent
# A cast to float64 that happens before (or together with) the move to CPU.
BAD = re.compile(r"\.double\(\)\.cpu\(\)|\.to\(device=\"cpu\", dtype=torch\.float64\)"
                 r"|\.to\(dtype=torch\.float64\)|\.to\(torch\.float64\)")


def test_no_float64_cast_before_cpu_move():
    offenders = [f"{p.relative_to(ROOT)}:{i}" for p in ROOT.rglob("*.py") if "legacy" not in p.parts
                 for i, line in enumerate(p.read_text().splitlines(), 1) if BAD.search(line)]
    assert offenders == []


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs Apple MPS")
def test_capture_on_mps():
    from tenet.engine.capture import capture
    from tenet.testing import tiny_loaded

    loaded = tiny_loaded()
    loaded.model.to("mps")
    result = capture(loaded, ["one", "two"], sites=("resid_post",), positions="last", seed=0)
    stats = next(iter(result.stats.values()))
    assert stats.count == 2 and stats.mean.dtype == torch.float64 and stats.mean.device.type == "cpu"
