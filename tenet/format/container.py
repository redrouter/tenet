"""Byte-level safetensors container: a deterministic writer and a strict, pickle-free parser."""

from __future__ import annotations

import json
import math
import os
import sys
from collections.abc import Mapping
from typing import Any, NamedTuple

import numpy as np
import torch

from .canonical import canonicalize
from .errors import TenetFormatError

MAX_MANIFEST_BYTES = 1 << 20
MAX_FILE_BYTES = 256 << 20
DTYPES = {"F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16,
          "I64": torch.int64, "I32": torch.int32, "U8": torch.uint8}
FLOAT_DTYPES = frozenset({"F32", "F16", "BF16"})
_TORCH_TO_ST = {t: name for name, t in DTYPES.items()}
assert sys.byteorder == "little", "tenet.format requires a little-endian host"

class RawTensor(NamedTuple):
    dtype: str
    shape: tuple[int, ...]
    data: bytes | memoryview

def to_raw(name: str, value: Any) -> RawTensor:
    """Convert a torch tensor or numpy array to the dtype, shape and little-endian bytes stored."""
    if isinstance(value, np.ndarray):
        value = torch.from_numpy(np.ascontiguousarray(value))
    if not isinstance(value, torch.Tensor):
        raise TenetFormatError("bad_tensor", f"{name}: expected a torch tensor or numpy array")
    value = value.detach().cpu().contiguous()
    if (dtype := _TORCH_TO_ST.get(value.dtype)) is None:
        raise TenetFormatError("unsupported_dtype", f"{name}: dtype {value.dtype} is not allowed")
    data = (value.view(torch.int16) if dtype == "BF16" else value).numpy().tobytes()
    return RawTensor(dtype, tuple(value.shape), data)

def to_tensor(raw: RawTensor) -> torch.Tensor:
    """Decode stored bytes into a new torch tensor."""
    if not raw.data:
        return torch.empty(raw.shape, dtype=DTYPES[raw.dtype])
    return torch.frombuffer(bytearray(raw.data), dtype=DTYPES[raw.dtype]).reshape(raw.shape)

def serialize(metadata: Mapping[str, str], tensors: Mapping[str, RawTensor]) -> bytes:
    """Lay out a safetensors file: name-sorted tensors, canonical header, space padding to 8 bytes."""
    header: dict[str, Any] = {"__metadata__": dict(metadata)}
    offset = 0
    for name in sorted(tensors):
        size = len(tensors[name].data)
        header[name] = {"dtype": tensors[name].dtype, "shape": list(tensors[name].shape),
                        "data_offsets": [offset, offset + size]}
        offset += size
    head = canonicalize(header)
    head += b" " * (-len(head) % 8)
    return len(head).to_bytes(8, "little") + head + b"".join(tensors[n].data for n in sorted(tensors))

def _unique_keys(items: list[tuple[str, Any]]) -> dict[str, Any]:
    if len(out := dict(items)) != len(items):
        raise ValueError("duplicate key")
    return out

def _no_constant(name: str) -> Any:
    raise ValueError(f"{name} is not valid JSON")

def strict_json(text: str | bytes) -> Any:
    """Parse JSON, refusing duplicate keys, NaN and Infinity."""
    return json.loads(text, object_pairs_hook=_unique_keys, parse_constant=_no_constant)

def read_capped(path: str | os.PathLike[str], max_file_bytes: int) -> bytes:
    with open(path, "rb") as f:
        buf = f.read(max_file_bytes + 1)  # read past the cap rather than trust a size checked earlier
    if len(buf) > max_file_bytes:
        raise TenetFormatError("file_too_large", f"file exceeds {max_file_bytes} bytes")
    return buf

def _bad(message: str) -> TenetFormatError:
    return TenetFormatError("not_safetensors", message)

def parse(buf: bytes, *, max_header_bytes: int) -> tuple[dict[str, str], dict[str, RawTensor]]:
    """Parse a safetensors buffer into string metadata and zero-copy tensor views, fully checked."""
    if buf[8:9] != b"{" and (buf[:1] == b"\x80" or buf[:2] == b"PK"):  # a safetensors header opens with '{'
        raise TenetFormatError("pickle_refused", "pickle and torch zip files are never loaded")
    if (n := int.from_bytes(buf[:8], "little")) > max_header_bytes:
        raise TenetFormatError("manifest_too_large", f"header of {n} bytes exceeds {max_header_bytes}")
    try:
        if len(buf) < 8 + n:
            raise ValueError("file is truncated")
        header = strict_json(buf[8 : 8 + n])
        metadata = header.pop("__metadata__", {})
        if not all(isinstance(v, str) for v in metadata.values()):
            raise ValueError("__metadata__ must map strings to strings")
    except (ValueError, UnicodeDecodeError, AttributeError, TypeError, RecursionError) as exc:
        raise _bad(f"bad header: {exc}") from None
    data, tensors, spans = memoryview(buf)[8 + n :], {}, []
    for name, entry in header.items():
        if not (isinstance(entry, dict) and set(entry) == {"dtype", "shape", "data_offsets"}):
            raise _bad(f"{name}: entry must hold exactly dtype, shape and data_offsets")
        dtype, shape, offs = entry["dtype"], entry["shape"], entry["data_offsets"]
        if not isinstance(dtype, str) or dtype not in DTYPES:
            raise TenetFormatError("unsupported_dtype", f"{name}: dtype {dtype!r} is not allowed")
        if not (isinstance(shape, list) and all(type(d) is int and d >= 0 for d in shape)
                and isinstance(offs, list) and len(offs) == 2 and all(type(o) is int and o >= 0 for o in offs)
                and offs[1] - offs[0] == math.prod(shape) * DTYPES[dtype].itemsize):
            raise _bad(f"{name}: shape and data_offsets are inconsistent")
        spans.append(tuple(offs))
        tensors[name] = RawTensor(dtype, tuple(shape), data[offs[0] : offs[1]])
    position = 0
    for start, end in sorted(spans):
        if start != position:
            raise _bad("tensor data overlaps or leaves gaps")
        position = end
    if position != len(data):
        raise _bad("tensor data does not cover the data section exactly")
    return metadata, tensors
