"""Decode selected Safetensors matrix rows, including supported FP8 block scales."""

import numpy as np

from .remote import RemoteModel

_DTYPES = {"F32": "<f4", "F16": "<f2", "BF16": "<u2", "F8_E4M3": "u1", "F8_E8M0": "u1"}


def _raw(model, name, start, count):
    info = model.info(name)
    rows, cols = info.shape
    dtype = np.dtype(_DTYPES[info.dtype])
    stride = cols * dtype.itemsize
    if rows * stride != info.nbytes or cols <= 0 or not (0 <= start < start + count <= rows):
        raise ValueError(f"Invalid row range or tensor size for {name}")
    data = model.read(name, start * stride, count * stride)
    return np.frombuffer(data, dtype=dtype).reshape(count, cols)


def _e4m3_table():
    code = np.arange(256, dtype=np.int16)
    exp, frac = (code >> 3) & 15, code & 7
    # E4M3FN uses exponent 15 for finite values except the two NaN encodings.
    value = np.ldexp(frac + 8.0 * (exp != 0), np.maximum(exp, 1) - 10)
    value[(code & 127) == 127] = np.nan
    return np.where(code < 128, value, -value).astype(np.float32)


_E4M3 = _e4m3_table()


def _scaled(model, name, start, count):
    rows, cols = model.info(name).shape
    prefix = name.removesuffix(".weight")
    formats = [(prefix + ".scale", "F8_E8M0", 32), (prefix + ".weight_scale_inv", "F32", 128)]
    names = model.names()
    matches = [entry for entry in formats if entry[0] in names]
    if len(matches) != 1:
        raise ValueError(f"Expected one supported FP8 scale tensor for {name}")
    key, dtype, block = matches[0]
    scale = model.info(key)
    expected = ((rows + block - 1) // block, (cols + block - 1) // block)
    if scale.dtype != dtype or scale.shape != expected:
        raise ValueError(f"Invalid FP8 scale layout for {name}")
    weights = _E4M3[_raw(model, name, start, count)]
    first = start // block
    last = (start + count - 1) // block
    factors = _raw(model, key, first, last - first + 1)
    if dtype == "F8_E8M0":
        if (factors == 255).any():
            raise ValueError(f"Invalid E8M0 scale for {name}")
        factors = np.ldexp(np.float32(1), factors.astype(np.int16) - 127)
    if not np.isfinite(factors).all() or (factors <= 0).any():
        raise ValueError(f"Invalid FP8 scale for {name}")
    row = np.arange(start, start + count) // block - first
    weights *= factors[row[:, None], np.arange(cols) // block]
    return weights


def read_rows(model: RemoteModel, name: str, start: int, count: int) -> np.ndarray:
    """Read count consecutive rows starting at start, returning decoded float32."""
    info = model.info(name)
    if len(info.shape) != 2 or info.dtype not in {"F32", "F16", "BF16", "F8_E4M3"}:
        raise ValueError(f"Unsupported matrix {name}: {info.dtype} {info.shape}")
    if info.dtype == "F8_E4M3":
        values = _scaled(model, name, start, count)
    else:
        raw = _raw(model, name, start, count)
        if info.dtype == "BF16":
            values = (raw.astype(np.uint32) << 16).view(np.float32)
        else:
            values = raw.astype(np.float32, copy=False)
    if not np.isfinite(values).all():
        raise ValueError(f"Non-finite values in {name}")
    return values
