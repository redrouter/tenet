"""Construct one-concept files and JSON profiles without changing supplied math.

Tensor arguments include a leading layer axis, even for one layer. Bases must
already be orthonormal unless a separate write basis is supplied. Constructors
never normalize, orthogonalize, or infer model identity. ``FileBuilder`` accepts
several operations implementing the same named concept; bundles use ``Profile``.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal

import torch
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from tenet import __version__

from .container import strict_json
from .errors import TenetFormatError
from .io import read_file, to_bytes, write_file
from .manifest import Binding, Gate, Manifest, Op, Sha256


@dataclass(frozen=True)
class Operation:
    op: Op
    tensors: dict[str, torch.Tensor]
    gates: list[Gate] = field(default_factory=list)


def _operation(kind, id, layers, tensors, *, site="resid_post", strength=None, **options):
    tensors = {k: v for k, v in tensors.items() if v is not None}
    default = (strength or {}).get("default", 1.0)
    bounds = {"default": default, "min": default, "max": default, **(strength or {})}
    if kind in {"ablate", "affine", "clamp", "writer_delta"}:
        options["rank"] = tensors["read" if kind == "writer_delta" else "basis"].shape[-2]
    op = Op(id=id, kind=kind, site=site, layers=list(layers),
            tensors={r: f"op.{id}.{r}" for r in tensors}, strength=bounds, **options)
    return Operation(op, {op.tensors[r]: t.detach().cpu().contiguous().clone() for r, t in tensors.items()})


def additive(id, layers, vector, *, unit="resid_norm_rel_static", strength=None, **options):
    """Add a vector; static relative units need measured residual norms on the builder."""
    return _operation("add", id, layers, {"vector": vector},
                      strength={**(strength or {}), "unit": unit}, **options)


def directional_ablation(id, layers, direction, *, alpha=None, ref_mean=None, write=None, **options):
    """Remove a direction [layers,d], optionally reading and writing different vectors."""
    basis = direction.unsqueeze(1)
    scale = torch.ones(basis.shape[:2]) if alpha is None else alpha.reshape(-1, 1)
    return subspace_projection(id, layers, basis, alpha=scale, ref_mean=ref_mean,
                               write=None if write is None else write.unsqueeze(1), **options)


def subspace_projection(id, layers, basis, *, alpha=None, ref_mean=None, write=None, **options):
    """Remove coordinates along orthonormal rows [layers,rank,d]."""
    return _operation("ablate", id, layers,
                      {"basis": basis, "alpha": torch.ones(basis.shape[:2]) if alpha is None else alpha,
                       "ref_mean": ref_mean, "write": write}, **options)


def affine(id, layers, basis, A, c, **options):
    """Apply h + s U.T (A h + c - U h); A=0 sets coordinates to c."""
    return _operation("affine", id, layers, {"basis": basis, "A": A, "c": c}, **options)


def learned_low_rank(id, layers, R, W, b, **options):
    """LoReFT storage: orthonormal R, learned W and b. Runtime support is separate."""
    return affine(id, layers, R, W, b, learned=True, **options)


def clamp(id, layers, basis, lo, hi, *, ref_mean=None, write=None, **options):
    """Clip read coordinates; +/- infinity permits one-sided bounds.

    A separate ``write`` [layers,rank,d] supports nonorthogonal read/write
    vectors, including the rank-one one-sided clamp.
    """
    return _operation("clamp", id, layers, {"basis": basis, "lo": lo, "hi": hi,
                                          "ref_mean": ref_mean, "write": write}, **options)


def attention_head(id, layers, vector, head_mask, **options):
    """Add vectors [layers,heads,head_dim] through an explicit binary U8 mask."""
    return _operation("head_add", id, layers, {"vector": vector, "head_mask": head_mask},
                      site="attn_heads", **options)


def conditional_gate(operation, id, w, *, kind="linear_probe", site="resid_post", layer=0,
                     threshold=0.0, function="step", sharpness=None, bias=0.0,
                     reduce=None, latch="after_prefill", invert=False, calibrated_with=None, read=None):
    """Attach a gate by id and settings, or reuse an existing Gate with its w tensor."""
    if operation.op.gate is not None:
        raise ValueError("operation already has a gate; gate combinations are unsupported")
    gate = id if isinstance(id, Gate) else Gate(id=id, kind=kind, site=site, layer=layer, w=f"gate.{id}.w", bias=bias,
                reduce=reduce or {"over": "prompt", "fn": "mean"},
                fn={"type": function, "threshold": threshold,
                    **({"sharpness": sharpness} if sharpness is not None else {})},
                latch=latch, calibrated_with=calibrated_with or [], read=read)
    if gate.fn.type == "sigmoid" and (gate.fn.sharpness is None or gate.fn.sharpness <= 0):
        raise ValueError("sigmoid gate requires positive sharpness")
    if gate.kind == "cast_cosine" and (not torch.isfinite(w).all() or not w.norm() or gate.bias != 0):
        raise ValueError("CAST requires a finite nonzero concept vector and zero bias")
    if gate.reduce.over == "running" and gate.latch != "per_token":
        raise ValueError("running reduction requires per_token latch")
    op = Op.model_validate({**operation.op.model_dump(), "gate": {"id": gate.id, "invert": invert}})
    return replace(operation, op=op, gates=[gate],
                   tensors={**operation.tensors, gate.w: w.detach().cpu().contiguous().clone()})


class FileBuilder:
    """One named concept. Binding and measured values are always caller supplied.

    Missing provenance stays visibly incomplete; no timestamps or model hashes
    are invented. Phases default to an empty marker map with fail-closed fallback.
    Each add is validated through the same writer used by save, before mutation.
    """

    def __init__(self, name: str, binding: Binding | dict, *, provenance=None, phases=None,
                 resid_norm_median=None, **metadata):
        self.metadata = dict(name=name, binding=binding,
                             conventions={"layer_index": "zero_based_block", "compute_dtype": "f32",
                                          "apply_to_draft": False},
                             phases=phases if phases is not None else {"markers": {}, "fallback": "refuse"},
                             provenance={"producer": {"tool": "tenet", "version": __version__},
                                         **(provenance or {})}, **metadata)
        self.operations: list[Operation] = []
        self.info = {} if resid_norm_median is None else {
            "info.resid_norm_median": resid_norm_median.detach().cpu().clone()}

    def _parts(self, operations):
        tensors = dict(self.info)
        gates_by_id = {}
        for operation in operations:
            shared = set()
            for gate in operation.gates:
                if gate.id in gates_by_id:
                    if gate != gates_by_id[gate.id]:
                        raise TenetFormatError("duplicate_gate", "same gate id has different declarations")
                    shared.add(gate.w)
                gates_by_id[gate.id] = gate
            for name, tensor in operation.tensors.items():
                if name in tensors and (name not in shared or tensors[name].dtype != tensor.dtype
                                        or not torch.equal(tensors[name], tensor)):
                    raise ValueError("duplicate tensor names with different contents or operation ids")
                tensors[name] = tensor
        gates = list(gates_by_id.values())
        from tenet.ops.compose import SITES
        from tenet.ops.positions import parse_selector

        manifest = Manifest.model_validate({**self.metadata, "ops": [o.op for o in operations], "gates": gates})
        gates_by_id = {g.id: g for g in manifest.gates}
        for op in manifest.ops:
            parse_selector(op.apply.positions)
            if op.gate:
                gate = gates_by_id[op.gate.id]
                if gate.latch == "per_token" and (gate.layer, SITES.index(gate.site)) > (op.layers[0], SITES.index(op.site)):
                    raise TenetFormatError("gate_order", "per-token gate must read at or before every operation it controls")
        return manifest, tensors

    def add(self, operation: Operation) -> FileBuilder:
        candidate = [*self.operations, operation]
        to_bytes(*self._parts(candidate))
        self.operations = candidate
        return self

    def to_bytes(self) -> bytes:
        return to_bytes(*self._parts(self.operations))[0]

    def save(self, path):
        """Validate and atomically save through tenet.format.io; return computed digests."""
        return write_file(path, *self._parts(self.operations))


class ProfileFile(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    path: str = Field(min_length=1)
    strength: float = 1.0
    behavior_digest: Sha256


class Profile(BaseModel):
    """JSON references resolved beside the profile; strengths multiply op defaults.

    Validation reads every referenced data-only file, checks effective strengths
    against declared ranges and requires identical binding. Conflict analysis
    belongs to runtime stack admission; the policy is passed through to it.
    """

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    format: Literal["tenet-profile"] = "tenet-profile"
    version: Literal["0.1"] = "0.1"
    name: str = Field(min_length=1)
    files: list[ProfileFile] = Field(min_length=1)
    conflict_policy: Literal["warn", "error"] = "warn"

    @classmethod
    def from_files(cls, *, files, base_dir=".", **metadata):
        """Pin current behavior identities; paths resolve relative to base_dir."""
        entries = [{**item, "behavior_digest": read_file(Path(base_dir) / item["path"]).digests.behavior_digest}
                   for item in files]
        return cls(files=entries, **metadata)

    def validate_files(self, base_dir=".") -> None:
        checked = type(self).model_validate(self.model_dump())
        seen, binding = set(), None
        for item in checked.files:
            path = (Path(base_dir) / item.path).resolve()
            if path in seen:
                raise ValueError("profile references the same file twice")
            seen.add(path)
            file = read_file(path)
            if file.digests.behavior_digest != item.behavior_digest:
                raise TenetFormatError("profile_digest_mismatch", f"behavior changed for {item.path}")
            current = file.manifest.binding.model_dump()
            if binding is not None and binding != current:
                raise ValueError("profile files have different base bindings")
            binding = current
            for op in file.manifest.ops:
                s = op.strength
                lo = s.default if s.min is None else s.min
                hi = s.default if s.max is None else s.max
                if not lo <= s.default * item.strength <= hi:
                    raise ValueError(f"profile strength outside declared range for {op.id}")

    def save(self, path):
        path = Path(path)
        self.validate_files(path.parent)
        path.write_text(self.model_dump_json(indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path):
        try:
            path = Path(path)
            obj = strict_json(path.read_text(encoding="utf-8"))
            if not isinstance(obj, dict) or not {"format", "version"} <= obj.keys():
                raise ValueError("profile format and version are required")
            result = cls.model_validate(obj)
            result.validate_files(path.parent)
            return result
        except (OSError, ValueError, ValidationError) as exc:
            raise TenetFormatError("invalid_profile", str(exc)) from exc


def writer_delta(id, layers, read, write, bias, **options):
    """Add (x @ read.T) @ write + bias at a dense writer's output.

    read: [layers,rank,input_dim]; write: [layers,rank,d_model]; bias: [layers,d_model].
    x is the actual writer input, before the base weight multiplication.
    """
    return _operation("writer_delta", id, layers, {"read": read, "write": write, "bias": bias},
                      input_dim=read.shape[-1], **options)
