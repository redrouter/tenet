"""Synthetic byte ranges for dense and block-scaled floating-point weights."""

import numpy as np
import pytest

from tenet.diff.decode import read_rows
from tenet.diff.remote import TensorInfo


class MemoryModel(dict):
    def names(self):
        return self.keys()

    def info(self, name):
        dtype, arr = self[name]
        return TensorInfo("memory", arr.shape, dtype, 0, arr.nbytes)

    def read(self, name, offset, length):
        return self[name][1].tobytes()[offset : offset + length]


@pytest.mark.parametrize("dtype", ["F16", "BF16", "F32"])
def test_dense_range(dtype):
    arr = np.arange(-6, 6, dtype=np.float32).reshape(4, 3)
    encoded = {"F16": arr.astype("<f2"), "BF16": (arr.view("<u4") >> 16).astype("<u2"), "F32": arr}
    model = MemoryModel(w=(dtype, encoded[dtype]))
    values = read_rows(model, "w", 1, 2)
    assert values.dtype == np.float32
    np.testing.assert_array_equal(values, arr[1:3])
    with pytest.raises(ValueError):
        read_rows(model, "w", 3, 2)


@pytest.mark.parametrize("block", [32, 128])
def test_fp8_across_block_edges(block):
    raw = np.full((block * 2 + 1, block + 1), 56, dtype=np.uint8)
    raw[-1, :4] = [0, 1, 184, 126]
    model = MemoryModel({"w.weight": ("F8_E4M3", raw)})
    if block == 32:
        model["w.scale"] = "F8_E8M0", np.array([[127, 127], [126, 127], [128, 129]], "u1")
    else:
        model["w.weight_scale_inv"] = "F32", np.array([[1, 1], [0.5, 1], [2, 4]], "<f4")
    result = read_rows(model, "w.weight", block * 2 - 1, 2)
    assert result.dtype == np.float32
    np.testing.assert_array_equal(result[:, [0, -1]], [[0.5, 1], [0, 4]])
    np.testing.assert_array_equal(result[1, :4], [0, 2**-8, -2, 896])


def test_fp8_rejects_missing_malformed_or_nonfinite_scale_and_nan():
    raw = np.ones((3, 4), dtype=np.uint8)
    model = MemoryModel({"w.weight": ("F8_E4M3", raw)})
    with pytest.raises(ValueError, match="scale"):
        read_rows(model, "w.weight", 0, 1)
    for bad in ([[127, 128]], [[255]]):
        model["w.scale"] = "F8_E8M0", np.array(bad, "u1")
        with pytest.raises(ValueError, match="scale"):
            read_rows(model, "w.weight", 0, 1)
    model["w.scale"] = "F8_E8M0", np.array([[127]], "u1")
    raw[0, 0] = 127
    with pytest.raises(ValueError, match="Non-finite"):
        read_rows(model, "w.weight", 0, 1)
