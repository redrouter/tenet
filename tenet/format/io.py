"""Write and read `*.tenet.safetensors` files."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from pydantic import ValidationError

from . import container as ct
from .canonical import canonicalize
from .digest import compute_digests
from .errors import TenetFormatError
from .manifest import FORMAT, Digests, Manifest
from .validate import check_bytes, schema_report

EXTENSION = ".tenet.safetensors"

@dataclass
class SteeringFile:
    """A checked steering file. Tensors decode on access from the same bytes that were verified."""

    manifest: Manifest
    digests: Digests | None
    metadata: dict[str, str]
    raw: dict[str, ct.RawTensor] = field(repr=False)
    path: Path | None = field(default=None, compare=False)  # where it was read; companion paths resolve beside it

    def tensor(self, name: str) -> torch.Tensor:
        if name not in self.raw:
            raise TenetFormatError("missing_tensor", f"no tensor named {name!r}")
        return ct.to_tensor(self.raw[name])

def to_bytes(manifest: Manifest | Mapping[str, Any], tensors: Mapping[str, Any], *, max_manifest_bytes: int =
             ct.MAX_MANIFEST_BYTES, max_file_bytes: int = ct.MAX_FILE_BYTES) -> tuple[bytes, Digests]:
    """Build a conformant file in memory. Input digests are ignored and recomputed."""
    try:
        obj = Manifest.model_validate(manifest).to_json_obj()  # a Manifest instance passes through as is
    except ValidationError as exc:
        raise schema_report(exc).to_error() from None
    obj.pop("digests", None)
    raws = {name: ct.to_raw(name, value) for name, value in tensors.items()}
    digests = compute_digests(obj, raws)
    obj["digests"] = digests.model_dump()
    if len(text := canonicalize(obj)) > max_manifest_bytes:
        raise TenetFormatError("manifest_too_large", f"manifest of {len(text)} bytes exceeds {max_manifest_bytes}")
    buf = ct.serialize({"format": FORMAT, "spec_version": obj["spec_version"],
                        "behavior_digest": digests.behavior_digest, "tenet": text.decode("utf-8")}, raws)
    if len(buf) > max_file_bytes:
        raise TenetFormatError("file_too_large", f"file of {len(buf)} bytes exceeds {max_file_bytes}")
    check_bytes(buf, max_manifest_bytes=max_manifest_bytes).report.raise_for_errors()
    return buf, digests

def write_file(path: str | os.PathLike[str], manifest: Manifest | Mapping[str, Any], tensors: Mapping[str, Any],
               **caps: int) -> Digests:
    """Check and atomically write a file; same inputs, same bytes. `caps`: max_manifest_bytes, max_file_bytes."""
    path = Path(path)
    if not path.name.endswith(EXTENSION):
        raise TenetFormatError("bad_extension", f"steering file path must end in {EXTENSION}")
    buf, digests = to_bytes(manifest, tensors, **caps)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_bytes(buf)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return digests

def read_file(path: str | os.PathLike[str], *, verify: bool = True,
              max_manifest_bytes: int = ct.MAX_MANIFEST_BYTES, max_file_bytes: int = ct.MAX_FILE_BYTES) -> SteeringFile:
    """Read and check a file, raising `TenetFormatError` on any error. `verify=False` skips only digest recomputation."""
    result = check_bytes(ct.read_capped(path, max_file_bytes), verify=verify, max_manifest_bytes=max_manifest_bytes)
    result.report.raise_for_errors()
    return SteeringFile(result.manifest, result.manifest.digests, result.metadata, result.tensors, Path(path))
