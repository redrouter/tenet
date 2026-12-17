"""Strict, fail-closed pydantic models for the spec_version 0.1 manifest. Undefined keys are refused
unless prefixed `x-`; rule violations raise `PydanticCustomError` whose type is the stable error code."""

from __future__ import annotations

import re
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    PositiveInt,
    create_model,
    model_serializer,
)
from pydantic import StringConstraints as Str
from pydantic import model_validator as after
from pydantic_core import (
    PydanticCustomError as fail,  # fail(code, message): the error type is the code
)

FORMAT = "tenet"
SPEC_VERSION = "0.1"
SUPPORTED_SPEC_VERSIONS = frozenset({SPEC_VERSION})

Site = Literal["resid_pre", "resid_post", "attn_out", "mlp_out", "attn_heads"]
Unit = Literal["alpha", "abs", "resid_norm_rel_static", "resid_norm_rel_live"]
Phase = Literal["prompt", "thinking", "answer", "tool_call"]
Marker = Literal["think_open", "think_close", "tool_open", "tool_close", "turn_open", "turn_close"]
Over = Literal["generated", "phase_token_index"]
Sha256 = Annotated[str, Str(pattern=r"^sha256:[0-9a-f]{64}$")]
Id = Annotated[str, Str(pattern=r"^[a-z0-9][a-z0-9_-]{0,63}$")]
Pair = Annotated[list[float], Field(min_length=2, max_length=2)]

# kind -> (required, optional) tensor roles
TENSOR_ROLES = {kind: (frozenset(required.split()), frozenset(optional.split())) for kind, required, optional in [
    ("add", "vector", ""), ("ablate", "basis alpha", "ref_mean write"), ("affine", "basis A c", ""),
    ("clamp", "basis lo hi", "ref_mean write"), ("head_add", "vector head_mask", ""),
    ("writer_delta", "read write bias", "")]}
# kind -> allowed strength units; the first is the default
ALLOWED_UNITS: dict[str, tuple[str, ...]] = {
    "add": ("resid_norm_rel_static", "abs", "resid_norm_rel_live"),
    "writer_delta": ("alpha",), "head_add": ("abs",), "ablate": ("alpha",), "affine": ("alpha",), "clamp": ("alpha",),
}
SUBSPACE_KINDS = frozenset({"ablate", "affine", "clamp"})
# phase -> the markers a tracker needs to find it
PHASE_MARKERS = {"thinking": ("think_open", "think_close"), "tool_call": ("tool_open", "tool_close"),
                 "answer": ("turn_open", "turn_close")}
_POSITIONS = re.compile(r"^(all|sampled|(prompt|generated)\[(\*|-?\d+|-?\d*:-?\d*)\](\+\d+)?)$")

class _Model(BaseModel):
    model_config = ConfigDict(strict=True, extra="allow", allow_inf_nan=False, protected_namespaces=())

    @after(mode="after")
    def _only_x_extras(self) -> Any:
        for key in self.model_extra or {}:
            if not key.startswith("x-"):
                raise fail("unknown_field", f"unknown field {key!r} (extensions must start with 'x-')")
        return self

    @model_serializer(mode="wrap")
    def _omit_absent(self, handler: Any) -> Any:  # drop unset optionals, keep extensions as given (even null)
        extra = self.model_extra or {}
        return {k: v for k, v in handler(self).items() if v is not None or k in extra}

def _record(model_name: str, /, **fields: Any) -> Any:
    """A leaf model. Each field is a type (required) or a `(type, default)` pair."""
    spec = {k: v if isinstance(v, tuple) else (v, ...) for k, v in fields.items()}
    return create_model(model_name, __base__=_Model, **spec)

# Binding, conventions and phases
Source = _record("Source", hf_repo=str, revision=str)
Dims = _record("Dims", n_layers=PositiveInt, d_model=PositiveInt, n_heads=PositiveInt,
               n_kv_heads=PositiveInt, head_dim=PositiveInt)
Listed = _record("Listed", weights_digest=Sha256, label=(str | None, None))
Tolerance = _record("Tolerance", rel=Annotated[float, Field(gt=0)], sign_agree=Annotated[float, Field(ge=0, le=1)])
Derivatives = _record("Derivatives", policy=(Literal["exact", "listed", "fingerprint"], "exact"),
                      listed=(list[Listed] | None, None), tolerance=(Tolerance | None, None))
# A companion LoRA applied to the base before steering. `path` is relative to the steering file's directory;
# segments never start with '.', so it cannot leave that directory. The engine refuses the file when the bytes
# there are missing or their SHA-256 differs.
AdapterPath = Annotated[str, Str(pattern=r"^[A-Za-z0-9_][A-Za-z0-9_.-]*(/[A-Za-z0-9_][A-Za-z0-9_.-]*)*\.safetensors$")]
Adapter = _record("Adapter", id=Id, kind=Literal["lora"], path=AdapterPath, sha256=Sha256, rank=PositiveInt,
                  alpha=Annotated[float, Field(gt=0)], target_modules=Annotated[list[str], Field(min_length=1)],
                  base_weights_digest=Sha256)
Binding = _record("Binding", architecture=str, model_family=str, source=Source, weights_digest=Sha256,
                  tokenizer_digest=Sha256, chat_template_digest=(Sha256 | None, None), dims=Dims,
                  derivatives=(Derivatives | None, None),
                  adapters=(Annotated[list[Adapter], Field(min_length=1)] | None, None))
Conventions = _record("Conventions", layer_index=(Literal["zero_based_block"], "zero_based_block"),
                      compute_dtype=(Literal["f32"], "f32"), apply_to_draft=(bool, False))
Phases = _record("Phases", markers=dict[Marker, NonNegativeInt], roles=(Literal["template_spans"] | None, None),
                 fallback=(Literal["refuse", "generated"], "refuse"))

# Gates
GateReduce = _record("GateReduce", over=Literal["prompt", "prompt[-1]", "running"],
                     fn=Literal["mean", "last", "max"])
class GateFn(_Model):
    type: Literal["step", "sigmoid"]
    threshold: float = 0.0
    sharpness: float | None = None

    @after(mode="after")
    def _check(self) -> GateFn:
        if (self.type == "sigmoid") != (self.sharpness is not None) or (self.sharpness is not None and self.sharpness <= 0):
            raise fail("bad_gate_fn", "a sigmoid gate needs sharpness > 0; a step gate takes no sharpness")
        return self

GateRef = _record("GateRef", id=Id, invert=(bool, False))
class Gate(_Model):
    id: Id
    kind: Literal["linear_probe", "cast_cosine"]
    site: Site
    layer: NonNegativeInt
    w: str
    bias: float = 0.0
    reduce: GateReduce
    fn: GateFn
    latch: Literal["after_prefill", "per_token"]
    critical: Literal[True] = True
    calibrated_with: list[str] = []
    read: Literal["unsteered_prompt"] | None = None

    @after(mode="after")
    def _check_read(self) -> Gate:
        if self.read and (self.latch != "after_prefill" or self.reduce.over == "running"):
            raise fail("bad_gate_read", "unsteered_prompt requires after_prefill and a prompt reduction")
        return self

# Ops
Strength = _record("Strength", unit=(Unit | None, None), default=(float, 1.0), min=(float | None, None),
                   max=(float | None, None))
Apply = _record("Apply", positions=(str, "all"), phases=(list[Phase] | None, None),
                roles=(list[Literal["system", "user", "assistant", "tool"]] | None, None), include_history=(bool, False))
Constant = _record("Constant", type=Literal["constant"])
class Window(_Model):
    type: Literal["window"]
    start: NonNegativeInt
    end: NonNegativeInt | None = None
    over: Over = "generated"

    @after(mode="after")
    def _check(self) -> Window:
        if self.end is not None and self.end < self.start:
            raise fail("bad_schedule", "window end must not precede start")
        return self

class PiecewiseLinear(_Model):
    type: Literal["piecewise_linear"]
    over: Over = "generated"
    knots: Annotated[list[Pair], Field(min_length=1)]

    @after(mode="after")
    def _check(self) -> PiecewiseLinear:
        if any(b[0] <= a[0] for a, b in zip(self.knots, self.knots[1:])):
            raise fail("bad_schedule", "knot positions must be strictly increasing")
        return self

ExpDecay = _record("ExpDecay", type=Literal["exp_decay"], half_life=Annotated[float, Field(gt=0)],
                   floor=(Annotated[float, Field(ge=0, le=1)], 0.0), over=(Over, "generated"))
Schedule = Annotated[Constant | Window | PiecewiseLinear | ExpDecay, Field(discriminator="type")]

class Op(_Model):
    id: Id
    kind: Literal["add", "ablate", "affine", "clamp", "head_add", "writer_delta"]
    site: Site
    layers: list[NonNegativeInt] = Field(min_length=1)
    rank: PositiveInt | None = None
    input_dim: PositiveInt | None = None
    tensors: dict[str, str]
    strength: Strength = Field(default_factory=Strength)
    apply: Apply = Field(default_factory=Apply)
    schedule: Schedule = Field(default_factory=lambda: Constant(type="constant"))
    gate: GateRef | None = None
    critical: bool = True
    learned: bool = False
    orthonormal: bool | None = None
    notes: str | None = None

    @after(mode="after")
    def _check(self) -> Op:
        kind, strength = self.kind, self.strength
        if any(b <= a for a, b in zip(self.layers, self.layers[1:])):
            raise fail("layers_not_increasing", "layers must be strictly increasing")
        if (kind == "head_add") != (self.site == "attn_heads"):
            raise fail("site_not_allowed", f"{kind} cannot act at site {self.site!r}")
        required, optional = TENSOR_ROLES[kind]
        if not required <= set(self.tensors) <= required | optional:
            raise fail("bad_tensor_roles", f"{kind} needs tensor roles {sorted(required)}, optional {sorted(optional)}")
        for role, name in self.tensors.items():
            if name != f"op.{self.id}.{role}":
                raise fail("bad_tensor_name", f"tensor role {role!r} must be named 'op.{self.id}.{role}'")
        if (kind == "writer_delta") != (self.input_dim is not None):
            raise fail("bad_input_dim", "input_dim is required only for writer_delta")
        if kind == "writer_delta" and self.site not in {"attn_out", "mlp_out"}:
            raise fail("site_not_allowed", "writer_delta requires attn_out or mlp_out")
        if (kind in SUBSPACE_KINDS or kind == "writer_delta") != (self.rank is not None):
            raise fail("bad_rank", f"rank is {'required' if kind in SUBSPACE_KINDS or kind == 'writer_delta' else 'not allowed'} for {kind}")
        strength.unit = strength.unit or ALLOWED_UNITS[kind][0]
        if strength.unit not in ALLOWED_UNITS[kind]:
            raise fail("unit_not_allowed", f"unit {strength.unit!r} is not allowed for {kind}")
        lo, hi = (strength.default if b is None else b for b in (strength.min, strength.max))
        if not lo <= strength.default <= hi:
            raise fail("strength_out_of_bounds", "strength must satisfy min <= default <= max")
        if self.site == "resid_pre" and self.layers[-1] > 0:
            raise fail("site_not_allowed", "resid_pre is only allowed at layer 0; use resid_post of layer L-1")
        if not _POSITIONS.match(self.apply.positions):
            raise fail("bad_position_selector", f"unknown position selector {self.apply.positions!r}")
        if self.learned and kind != "affine":
            raise fail("learned_only_affine", "only affine ops may be learned")
        if kind in ("ablate", "clamp"):
            separate = "write" in self.tensors  # a separate write basis makes `basis` a read basis
            self.orthonormal = not separate if self.orthonormal is None else self.orthonormal
            if self.orthonormal == separate:
                raise fail("orthonormal_flag_mismatch", "orthonormal must be false exactly when a write basis is given")
        elif kind == "affine":  # U^T(Ah + c - Uh) assumes orthonormal rows, learned or not
            if self.orthonormal is False:
                raise fail("orthonormal_flag_mismatch", "affine bases must be orthonormal")
            self.orthonormal = True
        elif self.orthonormal is not None:
            raise fail("orthonormal_flag_mismatch", f"{kind} ops carry no basis")
        return self

Digests = _record("Digests", tensor_digest=Sha256, behavior_digest=Sha256, content_digest=Sha256)

# Descriptive sections (5.11): inside content_digest, outside behavior_digest. Every field but the key one is optional.
def _opt(**fields: Any) -> dict[str, Any]:
    return {k: (v | None, None) for k, v in fields.items()}

Curve = _record("Curve", metric=str, suite_digest=Sha256, monotone=Literal["inc", "dec", "none"],
                points=list[Annotated[list[float], Field(min_length=4, max_length=4)]], **_opt(op=Id))
OperatingPoints = _record("OperatingPoints", **_opt(default=float, conservative=float, max_safe=float))
Cliff = _record("Cliff", metric=str, s_threshold=float, **_opt(op=Id, note=str))
Calibration = _record("Calibration", **_opt(curves=list[Curve], operating_points=OperatingPoints, cliffs=list[Cliff]))
Producer = _record("Producer", tool=str, **_opt(version=str, commit=str))
Method = _record("Method", name=str, **_opt(params=dict[str, Any], extraction_site=Site, derived_at=str,
                                            token_positions=str))
Dataset = _record("Dataset", role=Literal["positive", "negative", "neutral", "validation", "test"],
                  **_opt(name=str, uri=str, sha256=Annotated[str, Str(pattern=r"^[0-9a-f]{64}$")],
                         n=NonNegativeInt, split_seed=int, license=str))
Compute = _record("Compute", **_opt(device=str, dtype=str, torch=str, transformers=str, cuda=str))
NullGate = _record("NullGate", method=str, n_perm=PositiveInt, per_layer=Annotated[str, Str(pattern=r"^info\.")])
DerivedFrom = _record("DerivedFrom", behavior_digest=Sha256, relation=str)
Reproduce = _record("Reproduce", command=str, **_opt(lockfile_digest=Sha256))
Provenance = _record("Provenance", **_opt(producer=Producer, method=Method, datasets=list[Dataset], seed=int,
                                          compute=Compute, null_gate=NullGate, derived_from=list[DerivedFrom],
                                          reproduce=Reproduce, created=str))
Suite = _record("Suite", name=str, **_opt(repo=str, commit=str, digest=Sha256))
StackItem = _record("StackItem", behavior_digest=Sha256, strength=float)
Decoding = _record("Decoding", **_opt(temperature=float, top_p=float, max_tokens=PositiveInt, seed=int))
Judge = _record("Judge", model=str, **_opt(revision=str))
Runner = _record("Runner", tool=str, **_opt(version=str))
Entry = _record("Entry", id=str, suite=Suite, metric=str, value=float,
                **_opt(ci95=Pair, n=NonNegativeInt, stack=list[StackItem], base_variant=str, base_weights_digest=Sha256,
                       decoding=Decoding, judge=Judge, runner=Runner, results_digest=Sha256, date=str,
                       signature_ref=str))
Scorecard = _record("Scorecard", entries=(list[Entry], []))

class Manifest(_Model):
    format: Literal["tenet"] = FORMAT
    spec_version: Literal["0.1"] = SPEC_VERSION
    name: str
    file_version: str | None = None
    license: str | None = None  # SPDX expression
    description: str | None = None
    binding: Binding
    conventions: Conventions = Field(default_factory=Conventions)
    phases: Phases | None = None
    gates: list[Gate] = []
    ops: list[Op] = Field(min_length=1)
    calibration: Calibration | None = None
    provenance: Provenance | None = None
    scorecard: Scorecard | None = None
    digests: Digests | None = None
    signatures: list[Any] = []

    @after(mode="after")
    def _check(self) -> Manifest:
        if self.signatures:
            raise fail("signatures_unsupported", "signatures must be empty in spec_version 0.1")
        n_layers = self.binding.dims.n_layers
        derivatives = self.binding.derivatives
        if derivatives and (derivatives.policy == "listed") != bool(derivatives.listed):
            raise fail("bad_derivatives", "binding.derivatives.listed is required exactly when policy is 'listed'")
        adapters = self.binding.adapters or ()
        if len({a.id for a in adapters}) != len(adapters) or len({a.path for a in adapters}) != len(adapters):
            raise fail("duplicate_id", "adapter ids and paths must be unique")
        for a in adapters:
            if a.base_weights_digest != self.binding.weights_digest:
                raise fail("adapter_base_mismatch", f"adapter {a.id!r} was trained on another base")
            if len(set(a.target_modules)) != len(a.target_modules):
                raise fail("bad_adapter_targets", f"adapter {a.id!r} names a target module twice")
        for items in (self.ops, self.gates):
            if len({x.id for x in items}) != len(items):
                raise fail("duplicate_id", "op ids and gate ids must be unique")
        gate_ids = {g.id for g in self.gates}
        for gate in self.gates:
            if gate.w != f"gate.{gate.id}.w":
                raise fail("bad_tensor_name", f"gate {gate.id!r} must name its tensor 'gate.{gate.id}.w'")
            if gate.site == "resid_pre" and gate.layer > 0:
                raise fail("site_not_allowed", f"gate {gate.id!r}: resid_pre is only allowed at layer 0")
            if gate.layer >= n_layers:
                raise fail("layer_out_of_range", f"gate {gate.id!r} layer {gate.layer} >= n_layers {n_layers}")
        for op in self.ops:
            if op.layers[-1] >= n_layers:
                raise fail("layer_out_of_range", f"op {op.id!r} layer {op.layers[-1]} >= n_layers {n_layers}")
            if op.gate and op.gate.id not in gate_ids:
                raise fail("unknown_gate_ref", f"op {op.id!r} references unknown gate {op.gate.id!r}")
            needed = {m for p in op.apply.phases or () for m in PHASE_MARKERS.get(p, ())}
            by_phase = getattr(op.schedule, "over", None) == "phase_token_index"
            if (needed or by_phase) and self.phases is None:
                raise fail("phase_tracker_required", f"op {op.id!r} selects phases but no markers are declared")
            if missing := sorted(needed - set(self.phases.markers if self.phases else ())):
                raise fail("phase_marker_missing", f"op {op.id!r} needs phase markers {missing}")
            if op.apply.roles and self.binding.chat_template_digest is None:
                raise fail("roles_need_chat_template", f"op {op.id!r} selects roles without chat_template_digest")
            if op.apply.roles and (self.phases is None or self.phases.roles != "template_spans"):
                raise fail("roles_need_template_spans", f"op {op.id!r} selects roles without phases.roles")
        refs = [*(self.calibration and self.calibration.curves or ()), *(self.calibration and self.calibration.cliffs or ())]
        if bad := sorted({r.op for r in refs if r.op} - {op.id for op in self.ops}):
            raise fail("unknown_op_ref", f"calibration refers to unknown ops {bad}")
        return self

    def to_json_obj(self) -> dict[str, Any]:
        """The normalized manifest as plain JSON values: defaults filled, absent optionals omitted."""
        return self.model_dump()
