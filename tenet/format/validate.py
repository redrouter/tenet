"""Conformance checks (spec section 5.13 items 1, 2, 4 and 5) with a structured, JSON-ready report."""

from __future__ import annotations

import json
import os
import typing
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import torch
from pydantic import ValidationError
from pydantic_core.core_schema import ErrorType

from . import container as ct
from .canonical import canonicalize
from .digest import compute_digests, is_behavior_tensor
from .errors import TenetFormatError
from .manifest import FORMAT, SUPPORTED_SPEC_VERSIONS, Manifest

ORTHONORMAL_TOL = 1e-4
METADATA_KEYS = frozenset({"format", "spec_version", "behavior_digest", "tenet"})
TENSOR_PREFIXES = ("op.", "gate.", "info.", "fp.")
_BUILTIN_ERRORS = frozenset(typing.get_args(ErrorType))
Severity = Literal["error", "warning"]

@dataclass(frozen=True)
class Finding:
    code: str
    severity: Severity
    path: str
    message: str

@dataclass
class Report:
    findings: list[Finding] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return all(f.severity != "error" for f in self.findings)

    def add(self, code: str, path: str, message: str, severity: Severity = "error") -> None:
        self.findings.append(Finding(code, severity, path, message))

    def to_json(self) -> str:
        return json.dumps({"ok": self.ok, "findings": [asdict(f) for f in self.findings]}, sort_keys=True)

    def to_error(self) -> TenetFormatError:
        f = next(f for f in self.findings if f.severity == "error")
        return TenetFormatError(f.code, f"{f.message} (at {f.path or 'file'})", report=self)

    def raise_for_errors(self) -> None:
        if not self.ok:
            raise self.to_error()

@dataclass
class Inspection:
    report: Report
    metadata: dict[str, str] = field(default_factory=dict)
    tensors: dict[str, ct.RawTensor] = field(default_factory=dict)
    manifest: Manifest | None = None

def _code(err: Any) -> str:
    kind, loc = err["type"], err["loc"]
    if kind not in _BUILTIN_ERRORS:  # PydanticCustomError raised by a manifest rule
        return kind
    if kind in ("literal_error", "union_tag_invalid"):
        names = [p for p in loc if isinstance(p, str)]
        name = names[-3] if names[-1] == "[key]" else names[-1]
        # unknown_op_kind, unknown_gate_kind, unknown_adapter_kind
        name = names[-2][:-1] + "_kind" if name == "kind" else name
        return "unknown_" + name.removesuffix("s")  # e.g. unknown_site, unknown_phase, unknown_marker
    return {"missing": "missing_field", "extra_forbidden": "unknown_field"}.get(kind, "schema_invalid")

def schema_report(exc: ValidationError) -> Report:
    report = Report()
    for err in exc.errors():
        path = "".join(f"[{p}]" if isinstance(p, int) else f".{p}" for p in err["loc"]).lstrip(".")
        report.add(_code(err), path, err["msg"])
    return report

def _expected(m: Manifest) -> dict[str, tuple[set[str], list[tuple[int | None, ...]]]]:
    """Each tensor the manifest needs, with its allowed dtypes and shapes (None matches any size)."""
    dims, d = m.binding.dims, m.binding.dims.d_model
    out: dict[str, tuple[set[str], list[tuple[int | None, ...]]]] = {}
    for op in m.ops:
        n, k = len(op.layers), op.rank
        shapes = {"basis": (n, k, d), "write": (n, k, d), "A": (n, k, d), "alpha": (n, k), "c": (n, k),
                  "lo": (n, k), "hi": (n, k), "ref_mean": (n, d), "head_mask": (n, dims.n_heads),
                  "vector": (n, dims.n_heads, dims.head_dim) if op.kind == "head_add" else (n, d)}
        if op.kind == "writer_delta":
            shapes.update(read=(n, k, op.input_dim), write=(n, k, d), bias=(n, d))
        for role, name in op.tensors.items():
            dtypes = {"U8"} if role == "head_mask" else {"F32", "BF16"} if op.kind == "add" else {"F32"}
            out[name] = (dtypes, [shapes[role]])
    for gate in m.gates:  # score = w.h + bias is a scalar, so w is one vector as wide as the site
        out[gate.w] = ({"F32"}, [(dims.n_heads * dims.head_dim if gate.site == "attn_heads" else d,)])
    if any(op.kind == "add" and op.strength.unit == "resid_norm_rel_static" for op in m.ops):
        out["info.resid_norm_median"] = ({"F32"}, [(dims.n_layers,)])
    return out

def _check_tensors(m: Manifest, tensors: dict[str, ct.RawTensor], report: Report) -> None:
    expected, good = _expected(m), set()
    for name, (dtypes, shapes) in expected.items():
        raw = tensors.get(name)
        if raw is None:
            report.add("missing_tensor", name, "tensor named by the manifest is absent")
        elif raw.dtype not in dtypes:
            report.add("bad_dtype", name, f"dtype {raw.dtype} not in {sorted(dtypes)}")
        elif not any(len(raw.shape) == len(s) and all(x in (None, y) for x, y in zip(s, raw.shape)) for s in shapes):
            report.add("bad_shape", name, f"shape {list(raw.shape)} does not match {shapes}")
        else:
            good.add(name)
    for name in tensors:
        if not name.startswith(TENSOR_PREFIXES):
            report.add("unknown_tensor", name, f"tensor names must start with one of {TENSOR_PREFIXES}")
        elif name.startswith(("op.", "gate.")) and name not in expected:
            report.add("unreferenced_tensor", name, "op and gate tensors must be named by the manifest")
    bounds = {op.tensors[r] for op in m.ops if op.kind == "clamp" for r in ("lo", "hi")}  # may be +-inf
    for name, raw in sorted(tensors.items()):
        t = ct.to_tensor(raw).float() if raw.dtype in ct.FLOAT_DTYPES else None
        if t is not None and (t.isnan().any() if name in bounds else not t.isfinite().all()):
            severity: Severity = "error" if is_behavior_tensor(name) else "warning"
            report.add("non_finite", name, "tensor holds NaN or infinite values", severity)
    median = "info.resid_norm_median"
    if median in good and median in expected and not (ct.to_tensor(tensors[median]) > 0).all():
        report.add("bad_resid_norm", median, "residual-norm medians must be positive and finite")
    for op in m.ops:
        lo, hi, basis = op.tensors.get("lo"), op.tensors.get("hi"), op.tensors.get("basis")
        mask = op.tensors.get("head_mask")
        if mask in good and (ct.to_tensor(tensors[mask]) > 1).any():
            report.add("bad_head_mask", mask, "head_mask values must be 0 or 1")
        if lo in good and hi in good and (ct.to_tensor(tensors[lo]) > ct.to_tensor(tensors[hi])).any():
            report.add("clamp_bounds_inverted", lo, "clamp lo exceeds hi")
        vector = op.tensors.get("vector")
        if op.kind == "add" and op.strength.unit.startswith("resid_norm_rel") and vector in good:
            if (ct.to_tensor(tensors[vector]).double().norm(dim=-1) == 0).any():
                report.add("zero_relative_vector", vector, "relative-unit vector rows must have nonzero norm")
        if op.orthonormal and basis in good:
            u = ct.to_tensor(tensors[basis]).double()
            worst = (u @ u.transpose(-1, -2) - torch.eye(u.shape[1], dtype=u.dtype)).abs().amax(dim=(1, 2))
            if (worst > ORTHONORMAL_TOL).any():  # never re-orthogonalized on load
                j = int(worst.argmax())
                report.add("not_orthonormal", basis, f"max|UU^T - I| = {float(worst[j]):.3g} at layer "
                           f"{op.layers[j]} exceeds {ORTHONORMAL_TOL}")

def check_bytes(buf: bytes, *, verify: bool = True, max_manifest_bytes: int = ct.MAX_MANIFEST_BYTES) -> Inspection:
    """Check an in-memory file. Structure and tensor values are always checked; `verify` adds digests."""
    out = Inspection(Report())
    report = out.report
    try:
        out.metadata, out.tensors = ct.parse(buf, max_header_bytes=2 * max_manifest_bytes + (1 << 20))
    except TenetFormatError as exc:
        report.add(exc.code, "", exc.message)
        return out
    meta = out.metadata
    for key in sorted(set(meta) - METADATA_KEYS):
        if not key.startswith("x-"):
            report.add("unknown_field", f"__metadata__.{key}", "unknown metadata key")
    text = meta.get("tenet", "")
    if meta.get("format") != FORMAT:
        report.add("bad_format", "__metadata__.format", f"format is {meta.get('format')!r}, not {FORMAT!r}")
    elif meta.get("spec_version") not in SUPPORTED_SPEC_VERSIONS:
        report.add("unsupported_version", "__metadata__.spec_version",
                   f"spec_version {meta.get('spec_version')!r} is not in {sorted(SUPPORTED_SPEC_VERSIONS)}")
    elif len(text.encode("utf-8")) > max_manifest_bytes:
        report.add("manifest_too_large", "__metadata__.tenet", f"manifest exceeds {max_manifest_bytes} bytes")
    if not report.ok:
        return out
    try:
        obj = ct.strict_json(text)
        if not isinstance(obj, dict):
            raise ValueError("manifest is not a JSON object")
        if canonicalize(obj) != text.encode("utf-8"):
            report.add("manifest_not_canonical", "__metadata__.tenet", "manifest is not RFC 8785 canonical JSON")
    except (ValueError, TenetFormatError, RecursionError) as exc:
        report.add("bad_manifest_json", "__metadata__.tenet", str(exc) or type(exc).__name__)
        return out
    for key in ("format", "spec_version"):
        if obj.get(key) != meta[key]:
            report.add("metadata_mismatch", key, f"manifest {key} differs from __metadata__.{key}")
    try:
        out.manifest = Manifest.model_validate(obj)
        normalized = canonicalize(out.manifest.to_json_obj())
    except ValidationError as exc:
        report.findings.extend(schema_report(exc).findings)
        return out
    except RecursionError:
        report.add("bad_manifest_json", "__metadata__.tenet", "manifest is nested too deeply")
        return out
    if report.ok and normalized != text.encode("utf-8"):  # one stored form per manifest, so one behavior_digest
        report.add("manifest_not_normalized", "__metadata__.tenet", "manifest omits defaults or carries nulls")
    _check_tensors(out.manifest, out.tensors, report)
    stored = obj.get("digests")
    if verify and not isinstance(stored, dict):
        report.add("missing_digests", "digests", "manifest carries no digests")
    elif verify:
        for key, value in compute_digests(obj, out.tensors).model_dump().items():
            if stored.get(key) != value:
                report.add("digest_mismatch", f"digests.{key}", "stored digest does not match the file contents")
    if (not isinstance(stored, dict) or not meta.get("behavior_digest")
            or meta["behavior_digest"] != stored.get("behavior_digest")):
        report.add("metadata_mismatch", "__metadata__.behavior_digest", "missing or differs from the manifest")
    return out

def validate_file(path: str | os.PathLike[str], *, verify: bool = True,
                  max_manifest_bytes: int = ct.MAX_MANIFEST_BYTES, max_file_bytes: int = ct.MAX_FILE_BYTES) -> Report:
    """Check a file on disk and return the report; a malformed file never raises."""
    try:
        buf = ct.read_capped(path, max_file_bytes)
    except TenetFormatError as exc:
        return Report([Finding(exc.code, "error", "", exc.message)])
    return check_bytes(buf, verify=verify, max_manifest_bytes=max_manifest_bytes).report
