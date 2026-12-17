"""Model-independent stack planning and static admission checks.

Tensors are already sliced to one layer: ``vector`` is [d], ``basis`` is
[k, d], and ``alpha`` is [k]. Adapters supply effective strengths
(including stack multipliers), bounds, and execution locations. A location is
(layer, site_index); site_index orders sites within a layer. Gate locations
refer to the activation read by the gate, not the operation it controls.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Hashable, Iterable, Mapping
from dataclasses import asdict, dataclass, replace
from itertools import combinations

import torch
from torch import Tensor

SITES = ("resid_pre", "attn_heads", "attn_out", "mlp_out", "resid_post")


@dataclass(frozen=True, eq=False)
class OpInstance:
    kind: str
    site: str
    layer: int
    tensors: dict[str, Tensor]
    strength: float = 1.0
    unit: str = "resid_norm_rel_static"
    mask_key: Hashable = None
    gate_key: Hashable = None
    source: str = ""
    op_id: str = ""
    order: tuple[int, int] = (0, 0)
    strength_bounds: tuple[float, float] | None = None
    site_index: int | None = None
    gate_location: tuple[int, int] | None = None

    # Internal composed static vectors already contain strength and direction norm.
    vector_is_scaled: bool = False

    def __post_init__(self):
        if self.kind not in {"add", "ablate", "affine", "clamp", "head_add", "writer_delta"}:
            raise ValueError(f"Unknown operation kind: {self.kind}")
        if not math.isfinite(self.strength):
            raise ValueError("strength must be finite")
        if self.site not in SITES:
            raise ValueError(f"Unknown site: {self.site}")
        if self.site_index is None:
            object.__setattr__(self, "site_index", SITES.index(self.site))
        if self.site_index != SITES.index(self.site):
            raise ValueError("site_index must match execution order")
        units = {"alpha"} if self.kind in {"ablate", "affine", "clamp", "writer_delta"} else {"abs"}
        if self.kind == "add":
            units |= {"resid_norm_rel_static", "resid_norm_rel_live"}
        if self.unit not in units:
            raise ValueError(f"Unsupported kind/unit pair: {self.kind}/{self.unit}")
        if (self.kind == "head_add") != (self.site == "attn_heads"):
            raise ValueError("head_add requires attn_heads; other ops require residual space")
        required = {
            "add": {"vector"},
            "head_add": {"vector", "head_mask"},
            "ablate": {"basis", "alpha"},
            "clamp": {"basis", "lo", "hi"},
            "affine": {"basis", "A", "c"},
            "writer_delta": {"read", "write", "bias"},
        }[self.kind]
        optional = {"write", "ref_mean"} if self.kind in {"ablate", "clamp"} else set()
        if not required <= self.tensors.keys() or self.tensors.keys() - required - optional:
            raise ValueError("Missing or unknown tensor roles")
        for role, tensor in self.tensors.items():
            if not isinstance(tensor, Tensor):
                raise ValueError("Operation roles must be tensors")
            # Infinite clamp endpoints are valid; NaNs never are.
            if torch.isnan(tensor).any() or (
                role not in {"lo", "hi"} and not torch.isfinite(tensor).all()
            ):
                raise ValueError("Operation tensors must be finite except clamp endpoints")
        if self.kind == "writer_delta":
            read, write, bias = (self.tensors[r] for r in ("read", "write", "bias"))
            if (self.site not in {"attn_out", "mlp_out"} or read.ndim != 2 or write.ndim != 2
                    or read.shape[0] != write.shape[0] or not read.numel() or not write.numel()
                    or bias.shape != write.shape[1:]):
                raise ValueError("Invalid writer_delta shapes or site")
        elif self.kind in {"add", "head_add"}:
            vector = self.tensors["vector"]
            if vector.ndim != (2 if self.kind == "head_add" else 1) or not vector.numel():
                raise ValueError("Invalid vector shape")
            if self.kind == "head_add":
                mask = self.tensors["head_mask"]
                if mask.shape != vector.shape[:1] or not ((mask == 0) | (mask == 1)).all():
                    raise ValueError("Invalid head_mask")
            if self.unit.startswith("resid_norm_rel") and not self.vector_is_scaled:
                if not vector.detach().cpu().double().norm():
                    raise ValueError("Relative vector must have nonzero norm")
        else:
            basis = self.tensors["basis"]
            if basis.ndim != 2 or basis.shape[1] == 0:
                raise ValueError("Invalid basis shape")
            k, d = basis.shape
            shapes = {
                "alpha": (k,),
                "lo": (k,),
                "hi": (k,),
                "c": (k,),
                "ref_mean": (d,),
                "write": (k, d),
                "A": (k, d),
            }
            if any(t.shape != shapes[r] for r, t in self.tensors.items() if r != "basis"):
                raise ValueError("Inconsistent tensor shapes")
            if self.kind in {"ablate", "clamp"} and "write" not in self.tensors:
                rows = basis.detach().cpu().double()
                if not torch.allclose(
                    rows @ rows.T,
                    torch.eye(k, device=rows.device, dtype=rows.dtype),
                    atol=1e-4,
                    rtol=0,
                ):
                    raise ValueError("basis without write must have orthonormal rows")
            if self.kind == "clamp" and (self.tensors["lo"] > self.tensors["hi"]).any():
                raise ValueError("clamp lo must not exceed hi")
        if self.vector_is_scaled and (self.kind != "add" or self.unit != "resid_norm_rel_static"):
            raise ValueError("Only composed static relative adds may be pre-scaled")
        if self.strength_bounds is not None:
            lo, hi = self.strength_bounds
            if not math.isfinite(lo) or not math.isfinite(hi) or lo > hi:
                raise ValueError("Invalid strength bounds")


def _key(op):
    return op.order, op.source, op.op_id


def _rows(basis):
    """Orthonormalize the actual row span, including redundant rows, via QR."""
    rows = basis.detach().cpu().double()
    if rows.ndim != 2 or not torch.isfinite(rows).all():
        raise ValueError("basis must be a finite matrix")
    selected = rows[:0]
    for row in rows:
        candidate = torch.cat((selected, row[None]))
        if int(torch.linalg.matrix_rank(candidate)) > len(selected):
            selected = candidate
    return torch.linalg.qr(selected.T, mode="reduced").Q.T


def subspaces_commute(left: Tensor, right: Tensor) -> bool:
    return not _exceeds(_overlap(left, right), 1e-6)


def _exceeds(value, threshold):
    # QR and norm reductions can put exact boundary values a few ulps above
    # the threshold. Preserve the specified strict inequality at that boundary.
    return value > threshold and not math.isclose(value, threshold, rel_tol=1e-12, abs_tol=0)


def _overlap(left, right):
    product = _rows(left) @ _rows(right).T
    return float(torch.linalg.matrix_norm(product, ord=2)) if product.numel() else 0.0


def add_subspace_commute(vector: Tensor, basis: Tensor) -> bool:
    v = vector.detach().cpu().double().flatten()
    return not _exceeds(float((_rows(basis) @ v).norm()), 1e-6 * float(v.norm()))


def commutes(left: OpInstance, right: OpInstance) -> bool:
    """Conservative predicates; read/write projections require separate analysis."""
    additive = {"add", "head_add"}
    if left.kind in additive and right.kind in additive:
        return True
    if any("write" in op.tensors for op in (left, right)):
        return False
    if left.kind in {"ablate", "clamp"} and right.kind in {"ablate", "clamp"}:
        return subspaces_commute(left.tensors["basis"], right.tensors["basis"])
    if right.kind in additive:
        left, right = right, left
    if left.kind in additive and right.kind in {"ablate", "clamp"}:
        return add_subspace_commute(left.tensors["vector"], right.tensors["basis"])
    return False


def _full_removal(op):
    return (
        op.kind == "ablate"
        and op.strength == 1
        and "write" not in op.tensors
        and "ref_mean" not in op.tensors
        and bool(torch.all(op.tensors.get("alpha", torch.tensor(1.0)) == 1))
    )


def compose(instances: Iterable[OpInstance]) -> list[OpInstance]:
    """Plan projections, then affine maps, then additive sums at each site.

    Sums retain separate mask/gate/unit groups. Relative units are summed in
    fractions of the median norm with ``vector_is_scaled=True``. Executors
    multiply these by the median without normalizing again. Live relative ops
    remain separate: their scale depends on the activation at execution time.
    Synthetic ops retain a deterministic joined source/id for diagnostics;
    check_stack must receive the original instances to preserve attribution.
    """
    sites = defaultdict(list)
    for op in instances:
        sites[op.site, op.layer].append(op)
    result = []
    for site in sorted(sites, key=lambda s: (s[1], SITES.index(s[0]))):
        ordered = sorted(sites[site], key=_key)
        merged, sums = {}, {}
        remainder, affine, live, deltas = [], [], [], []
        for op in ordered:
            if op.kind == "writer_delta":
                deltas.append(op)
            elif _full_removal(op):
                merged.setdefault((op.mask_key, op.gate_key), []).append(op)
            elif op.kind in {"ablate", "clamp"}:
                remainder.append(op)
            elif op.kind == "affine":
                affine.append(op)
            elif op.unit == "resid_norm_rel_live":
                live.append(op)
            else:
                sums.setdefault((op.kind, op.mask_key, op.gate_key, op.unit), []).append(op)
        result.extend(deltas)
        for group in merged.values():
            # Canonical row order makes the QR result independent of stack order.
            canonical = sorted(group, key=lambda o: (o.source, o.op_id))
            basis = torch.cat([o.tensors["basis"] for o in canonical])
            union = _rows(basis).to(device=basis.device, dtype=basis.dtype)
            result.append(
                replace(
                    group[0],
                    tensors={"basis": union, "alpha": union.new_ones(len(union))},
                    source="+".join(o.source for o in canonical),
                    op_id="+".join(o.op_id for o in canonical),
                )
            )
        result.extend(remainder)
        result.extend(affine)
        result.extend(live)
        for group in sums.values():
            canonical = sorted(group, key=lambda o: (o.source, o.op_id))
            vector = sum(_push(o) for o in canonical)
            tensors = {"vector": vector}
            if group[0].kind == "head_add":
                tensors["head_mask"] = (
                    torch.stack([o.tensors["head_mask"].bool() for o in canonical])
                    .any(dim=0)
                    .to(group[0].tensors["head_mask"].dtype)
                )
            result.append(
                replace(
                    group[0],
                    tensors=tensors,
                    vector_is_scaled=group[0].unit == "resid_norm_rel_static",
                    strength=1.0,
                    strength_bounds=None,
                    source="+".join(o.source for o in canonical),
                    op_id="+".join(o.op_id for o in canonical),
                )
            )
    return result


@dataclass(frozen=True)
class Finding:
    check: str
    severity: str
    layer: int | None
    sources: tuple[str, ...]
    metric: float
    message: str


@dataclass(frozen=True)
class StackReport:
    findings: tuple[Finding, ...]
    instances: tuple[OpInstance, ...]

    def to_dict(self) -> dict:
        """JSON diagnostics exclude tensors; instances contains clamped ops."""
        return {"findings": [asdict(f) for f in self.findings]}

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, allow_nan=False)


class StackError(ValueError):
    def __init__(self, code: str, report: StackReport):
        self.code = code
        self.report = report
        super().__init__(f"{code}: {report.to_json()}")


def _binding_error(message, sources=()):
    report = StackReport((Finding("binding", "refuse", None, tuple(sources), 1.0, message),), ())
    raise StackError("STACK_BINDING_MISMATCH", report)


def check_bindings(
    bindings: Mapping[str, tuple[str, str]],
    *,
    runtime_weights_digest: str,
    derivatives: Iterable[tuple[str, str]] = (),
) -> None:
    """Every file must equal or have a verified directed path to runtime weights."""
    if not runtime_weights_digest:
        _binding_error("Missing runtime weights digest")
    graph = defaultdict(set)
    for base, derivative in derivatives:
        graph[base].add(derivative)
    tokenizer = next(iter(bindings.values()))[1] if bindings else None
    for source, (weights, tok) in sorted(bindings.items()):
        visited, pending = set(), [weights]
        while pending:
            digest = pending.pop()
            if digest not in visited:
                visited.add(digest)
                pending.extend(graph[digest] - visited)
        if not weights or not tok or tok != tokenizer or runtime_weights_digest not in visited:
            _binding_error("Stack weights must bind to runtime and share tokenizer", (source,))


def _push(op):
    stored = op.tensors["vector"]
    vector = stored.to(torch.float64 if stored.dtype == torch.float64 else torch.float32)
    if op.kind == "head_add":
        vector = vector * op.tensors["head_mask"][:, None]
    if op.unit.startswith("resid_norm_rel") and not op.vector_is_scaled:
        vector = vector / vector.norm()
    return vector * op.strength


def _vector(op, norms):
    vector = _push(op).detach().cpu().double().flatten()
    if op.unit == "resid_norm_rel_static":
        vector *= _norm(norms, op.layer)
    return vector


def _norm(norms, layer):
    value = float(norms[layer])
    if not math.isfinite(value) or value <= 0:
        raise ValueError("Residual norm medians must be finite and positive")
    return value


def check_stack(
    instances: Iterable[OpInstance],
    resid_norm_median: Mapping[int, float],
    *,
    budget: float = 1.0,
    policy: str = "warn",
    bindings: Mapping[str, tuple[str, str]] | None = None,
    derivatives: Iterable[tuple[str, str]] = (),
    runtime_weights_digest: str | None = None,
) -> StackReport:
    """Check originals before composing; report and return clamped strengths.

    Static pair checks conservatively assume masks/gates can overlap. Erasure
    checks follow site execution order. Bindings and runtime weights are required.
    Head-space and live-relative pushes report unmeasured static metrics.
    """
    if policy not in {"warn", "error"}:
        raise ValueError("policy must be 'warn' or 'error'")
    if not math.isfinite(budget) or budget <= 0:
        raise ValueError("budget must be finite and positive")
    ops = sorted(instances, key=lambda o: (o.layer, o.site_index, _key(o)))
    if bindings is None or runtime_weights_digest is None:
        _binding_error("Missing stack bindings or runtime weights digest")
    if {o.source for o in ops} - bindings.keys():
        _binding_error("Missing source binding", sorted({o.source for o in ops} - bindings.keys()))
    check_bindings(bindings, runtime_weights_digest=runtime_weights_digest, derivatives=derivatives)
    findings = []

    def record(check, severity, group, metric, message):
        findings.append(
            Finding(
                check,
                severity,
                group[-1].layer,
                tuple(dict.fromkeys(o.source for o in group)),
                float(metric),
                message,
            )
        )

    for i, op in enumerate(ops):
        if op.strength_bounds is not None:
            lo, hi = op.strength_bounds
            clamped = max(lo, min(hi, op.strength))
            if clamped != op.strength:
                record(
                    "strength_bounds", "info", [op], op.strength, f"Strength clamped to {clamped}"
                )
                ops[i] = replace(op, strength=clamped)
    pushes = [o for o in ops if o.kind == "add" and o.unit != "resid_norm_rel_live"]
    for op in ops:
        if op.kind == "head_add" or op.unit == "resid_norm_rel_live":
            record(
                "push_metrics_unmeasured",
                "info",
                [op],
                0,
                "Budget, opposing pushes and erasure unmeasured: requires runtime activation "
                "or head-to-residual adapter projection",
            )
    projections = [o for o in ops if o.kind in {"ablate", "clamp"} and o.strength != 0]
    for a, b in combinations(projections, 2):
        if (a.site, a.layer) == (b.site, b.layer):
            if (
                _full_removal(a)
                and _full_removal(b)
                and (a.mask_key, a.gate_key) == (b.mask_key, b.gate_key)
            ):
                continue
            overlap = _overlap(a.tensors["basis"], b.tensors["basis"])
            if _exceeds(overlap, 0.3):
                record(
                    "overlapping_subspaces",
                    "warn",
                    [a, b],
                    overlap,
                    "Overlapping subspaces may be order-dependent; full removals merge",
                )
    for a in pushes:
        v = _vector(a, resid_norm_median)
        for b in projections:
            if (
                b.kind != "ablate"
                or (b.layer, b.site_index) <= (a.layer, a.site_index)
                or not v.norm()
                or b.tensors["basis"].shape[-1] != v.numel()
            ):
                continue
            active = b.tensors["alpha"] != 0
            if not bool(torch.any(active)):
                continue
            erased = float((_rows(b.tensors["basis"][active]) @ v).norm() / v.norm())
            if _exceeds(erased, 0.2):
                record(
                    "add_erased",
                    "warn",
                    [a, b],
                    erased,
                    "A push aligns with an ablation at a later execution location",
                )
    for a, b in combinations(pushes, 2):
        if (a.site, a.layer) == (b.site, b.layer):
            u, v = _vector(a, resid_norm_median), _vector(b, resid_norm_median)
            if u.norm() and v.norm():
                cosine = float(torch.dot(u, v) / (u.norm() * v.norm()))
                if _exceeds(-cosine, 0.5):
                    record("opposing_pushes", "warn", [a, b], cosine, "Push cancellation")
    groups = defaultdict(list)
    for op in pushes:
        groups[op.layer].append(op)
    for layer, group in sorted(groups.items()):
        ratio = sum(float(_vector(o, resid_norm_median).norm()) for o in group)
        ratio /= _norm(resid_norm_median, layer)
        if _exceeds(ratio, budget):
            record(
                "push_budget",
                "refuse" if _exceeds(ratio, 2 * budget) else "warn",
                group,
                ratio,
                "Total push exceeds declared residual-norm budget",
            )
    seen_gates = set()
    for op in ops:
        if op.gate_key is None:
            continue
        if op.gate_location is None:
            raise ValueError("A gated op requires gate_location for conflict detection")
        for upstream in ops:
            if (
                upstream.source != op.source
                and upstream.strength != 0
                and (upstream.layer, upstream.site_index) < op.gate_location
            ):
                key = (upstream.source, op.source, op.gate_key)
                if key in seen_gates:
                    continue
                seen_gates.add(key)
                record(
                    "gate_perturbed",
                    "warn",
                    [upstream, op],
                    1.0,
                    "Gate reads downstream of another file's operation",
                )
                findings[-1] = replace(findings[-1], layer=upstream.layer)
    report = StackReport(tuple(findings), tuple(ops))
    if any(f.severity == "refuse" for f in findings):
        raise StackError("STACK_REFUSED", report)
    if any(f.severity == "warn" for f in findings) and policy == "error":
        raise StackError("STACK_CONFLICT", report)
    return report
