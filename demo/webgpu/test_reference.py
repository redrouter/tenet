"""Checks for reference.py and compare.py without a model download.

Run: python -m pytest demo/webgpu/test_reference.py (needs onnxruntime and
tokenizers; skipped otherwise, and outside the default test paths).
"""

from __future__ import annotations

import json

import numpy as np
import pytest

pytest.importorskip("onnxruntime")
pytest.importorskip("tokenizers")
from compare import compare_run  # noqa: E402
from reference import check_steer, dose, eos_ids, load_vector  # noqa: E402

H = 4
UNIT = np.array([1, 0, 0, 0], np.float32)


def test_unknown_layer_fails_closed():
    # resid_post:23 is a valid Tenet site but the patch has no tenet_add.23 input.
    with pytest.raises(ValueError, match="steer layer 23 is not a patched block"):
        check_steer(range(23), H, {23: UNIT}, None)
    with pytest.raises(ValueError, match="ablate layer 9"):
        check_steer([8], H, None, {9: UNIT})
    with pytest.raises(ValueError, match="not a patched block"):
        check_steer([], H, {8: UNIT}, None)


def test_non_unit_ablate_and_wrong_shape_rejected():
    with pytest.raises(ValueError, match="is not 1"):
        check_steer([8], H, None, {8: 2 * UNIT})
    with pytest.raises(ValueError, match="shape"):
        check_steer([8], H, {8: np.zeros(3)}, None)
    check_steer([0, 8], H, {8: 5 * UNIT}, {0: UNIT})


def test_rank_k_ablate_rows():
    rows = np.eye(H, dtype=np.float32)[:2]
    check_steer([8], H, None, {8: rows})
    check_steer([8], H, None, {8: np.stack([UNIT, np.zeros(H, np.float32)])})  # zero row is off
    with pytest.raises(ValueError, match="at least one live row"):
        check_steer([8], H, None, {8: np.zeros((2, H), np.float32)})
    with pytest.raises(ValueError, match="not orthonormal"):
        check_steer([8], H, None, {8: np.array([[1, 0, 0, 0], [1, 0, 0, 0]], np.float32)})
    with pytest.raises(ValueError, match="shape"):
        check_steer([8], H, None, {8: np.zeros((2, 3), np.float32)})


def test_dose_uses_alpha_and_median(tmp_path):
    spec = {"alpha": 0.5, "resid_norm_median": 10.0, "layers": [8], "vector": UNIT.tolist()}
    assert dose(spec) == 5.0
    assert dose(spec, 0.7) == pytest.approx(7.0)
    p = tmp_path / "v.json"
    p.write_text(json.dumps(spec))
    _, steer = load_vector(str(p), 0.7)
    np.testing.assert_allclose(steer[8], 7 * UNIT)


def test_eos_from_generation_config(tmp_path):
    (tmp_path / "generation_config.json").write_text(json.dumps({"eos_token_id": [5, 6]}))
    assert eos_ids(str(tmp_path)) == {5, 6}
    (tmp_path / "generation_config.json").write_text("{}")
    with pytest.raises(SystemExit):
        eos_ids(str(tmp_path))


class _FakeRunner:
    def __init__(self, tokens, stop):
        self.tokens, self.stop, self.max_new = tokens, stop, None

    def generate(self, text, max_new, steer=None, ablate=None):
        self.max_new = max_new
        return self.tokens[:max_new], None, self.stop

    class tok:
        decode = staticmethod(lambda ids: " ".join(map(str, ids)))


def test_compare_runs_cpu_to_max_new_and_checks_stop():
    spec = {"alpha": 0.5, "resid_norm_median": 1.0, "layers": [8], "vector": UNIT.tolist()}
    run = {"steered": False, "layers": [], "alpha": 0, "tokens": [1, 2], "stop": "eos"}
    # WebGPU stopped on EOS after 2 tokens; the CPU kept going. That must not count as equal.
    cpu = _FakeRunner([1, 2, 3, 4], "max_new")
    row = compare_run(cpu, "t", 4, run, spec, [1, 2])
    assert cpu.max_new == 4
    assert not row["webgpu_equals_cpu"]
    assert row["common_prefix"] == 2 and row["n_cpu_tokens"] == 4
    row = compare_run(_FakeRunner([1, 2], "eos"), "t", 4, run, spec, [1, 2])
    assert row["webgpu_equals_cpu"]
