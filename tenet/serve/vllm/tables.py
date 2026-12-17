"""Compiled stacks as fixed-capacity device tables, and the kernel that reads them.

Each op is a stage: ``u = x @ R.T + b``, edit ``(a*u + clamp(u, lo, hi) - u) * factor @ W``
(add: R=0, b=1, a=1; ablate: R=basis, b=-basis@ref_mean, a=-alpha; clamp: a=0 with bounds;
affine: R=A-basis, b=c, a=1). Tables are ``[locations, stages, slots*rank, ...]``; a token's
``factor`` is nonzero only in its slot's columns (slot 0 is unsteered: an exact zero edit).
Shapes depend on the capacity alone, so loading a stack never invalidates compiled graphs.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import SimpleNamespace

import torch

from tenet.engine.families import SiteUnavailable
from tenet.engine.steer import CompiledStack, StackItem, SteerError, compile_stack
from tenet.format.io import read_file
from tenet.ops.strength import schedule

SITES = ("resid_pre", "resid_post")
ENV, SECRET = "TENET_VLLM_CONFIG", "TENET_VLLM_SECRET"


def refuse(message, hint=" is not supported by the vLLM backend yet; serve this file with `tenet serve`"):
    return SteerError("unsupported_by_vllm", message + hint)


@dataclass(frozen=True)
class Capacity:
    locations: tuple[tuple[str, int], ...]
    d_model: int
    slots: int = 17  # including the unsteered slot 0
    stages: int = 4
    rank: int = 4
    groups: int = 4

    def __post_init__(self):
        object.__setattr__(self, "locations", tuple(sorted(
            {(s, int(n)) for s, n in self.locations}, key=lambda x: (x[1], SITES.index(x[0])))))
        if min(self.slots - 1, self.stages, self.rank, self.groups) < 1:
            raise ValueError("capacity values must be positive and slots at least 2")


@dataclass(frozen=True)
class Config:
    """Shared by `tenet serve-vllm`, the API-server middleware and the worker (``ENV``)."""

    model: str
    snapshot: str
    files: str
    capacity: Capacity
    max_files: int = 4
    hf_repo: str = ""
    revision: str = ""
    behavior_digests: tuple[str, ...] = ()

    def dumps(self):
        return json.dumps(asdict(self), sort_keys=True)

    @classmethod
    def loads(cls, text):
        obj = json.loads(text)
        cap = obj.pop("capacity")
        return cls(capacity=Capacity(**{**cap, "locations": tuple(map(tuple, cap["locations"]))}), **obj)


def shape_loaded(spec):
    """A ``Loaded`` stand-in: compile_stack needs widths and depths, never the weights."""
    def heads(*_):
        raise SiteUnavailable("the vLLM backend does not expose attention heads")

    adapter = SimpleNamespace(blocks=lambda m: range(spec.n_layers), head_projection=heads, markers={}.__getitem__,
                              embedding=lambda m: SimpleNamespace(weight=torch.empty(0, spec.d_model, device="meta")))
    return SimpleNamespace(model=None, tokenizer=None, adapter=adapter, spec=spec, device=torch.device("cpu"))


def check_file(f):
    """Refuse, by name, what this backend cannot run exactly (no silent downgrade)."""
    if f.manifest.binding.adapters:
        raise SteerError("unsupported_companion_adapter", "vLLM cannot apply companion adapters")
    if any(g.read for g in f.manifest.gates):
        raise SteerError("unsupported_gate_read", "vLLM cannot express unsteered_prompt gates")
    if f.manifest.gates:
        raise refuse(f"{f.manifest.name}: gates")
    for op in f.manifest.ops:
        problem = (f"site {op.site}" if op.site not in SITES
                   else "phase or role selection" if op.apply.phases or op.apply.roles
                   else "a phase_token_index schedule" if getattr(op.schedule, "over", "") == "phase_token_index"
                   else "the resid_norm_rel_live unit" if op.strength.unit == "resid_norm_rel_live" else None)
        if problem:
            raise refuse(f"{f.manifest.name}/{op.id}: {problem}")


@dataclass
class Lowered:
    groups: list  # MaskKey per factor group
    stages: dict = field(default_factory=dict)  # location -> [(R, b, a, lo, hi, W, group)]


def lower(compiled: CompiledStack, capacity: Capacity) -> Lowered:
    """Turn the composed plan into stages; refuse anything outside the capacity."""
    if any(g.read for gates in compiled.gates.values() for g in gates):
        raise SteerError("unsupported_gate_read", "vLLM cannot express unsteered_prompt gates")
    if compiled.companions:
        raise SteerError("unsupported_companion_adapter", "vLLM cannot apply companion adapters")
    if compiled.gates:
        raise refuse("gated stacks")
    out = Lowered([])
    for (site, layer), ops in compiled.plan.items():
        if (site, layer) not in capacity.locations:
            raise refuse(f"{site}:{layer} is not a steerable location on this server", "")
        if len(ops) > capacity.stages:
            raise refuse(f"{site}:{layer} needs {len(ops)} stages, capacity is {capacity.stages}", "")
        stages = out.stages[site, layer] = []
        for op in ops:
            if op.mask_key not in out.groups:
                out.groups.append(op.mask_key)
            if len(out.groups) > capacity.groups:
                raise refuse(f"the stack needs more than {capacity.groups} position groups", "")
            stages.append((*_stage(op), out.groups.index(op.mask_key)))
            if len(stages[-1][0]) > capacity.rank:
                raise refuse(f"{op.op_id} has rank {len(stages[-1][0])}, capacity is {capacity.rank}", "")
    return out


def _stage(op):
    t = {k: v.double() for k, v in op.tensors.items()}
    s, inf = float(op.strength), math.inf
    if op.kind == "add":
        if op.unit != "abs":
            raise refuse(f"{op.op_id}: unit {op.unit}")
        v = t["vector"][None]
        return torch.zeros_like(v), v.new_ones(1), v.new_ones(1), v.new_full((1,), -inf), v.new_full((1,), inf), s * v
    basis, k = t["basis"], len(t["basis"])
    lo, hi = basis.new_full((k,), -inf), basis.new_full((k,), inf)
    if op.kind == "affine":
        return t["A"] - basis, t["c"], basis.new_ones(k), lo, hi, s * basis
    offset = -(basis @ t["ref_mean"]) if "ref_mean" in t else basis.new_zeros(k)
    write = s * t.get("write", basis)
    if op.kind == "ablate":
        return basis, offset, -t["alpha"], lo, hi, write
    if op.kind == "clamp":
        return basis, offset, basis.new_zeros(k), t["lo"], t["hi"], write
    raise refuse(f"{op.op_id}: {op.kind}")


class Tables:
    """Persistent float32 buffers. Mutate in place only: compiled graphs hold their addresses."""

    def __init__(self, capacity: Capacity, device, max_tokens: int):
        c, n, cols = capacity, len(capacity.locations), capacity.slots * capacity.rank
        z = dict(device=device, dtype=torch.float32)
        self.capacity, self.index = c, {loc: i for i, loc in enumerate(c.locations)}
        self.read, self.write = (torch.zeros(n, c.stages, cols, c.d_model, **z) for _ in "rw")
        self.coef = torch.tensor([0, 0, -math.inf, math.inf], **z).repeat(n, c.stages, cols, 1)  # b, a, lo, hi
        self.colmap = torch.zeros(n, c.stages, cols, device=device, dtype=torch.long)
        self.factor = torch.zeros(max_tokens, c.slots * c.groups, **z)

    def put(self, slot: int, lowered: Lowered | None):
        """Write (or with None, clear) one slot's columns at every location."""
        c = self.capacity
        if not 0 < slot < c.slots:
            raise ValueError("slot 0 is the unsteered row")
        cols = slice(slot * c.rank, (slot + 1) * c.rank)
        self.read[:, :, cols], self.write[:, :, cols], self.colmap[:, :, cols] = 0, 0, slot * c.groups
        self.coef[:, :, cols] = self.coef.new_tensor([0, 0, -math.inf, math.inf])
        for loc, stages in (lowered.stages if lowered else {}).items():
            for n, (R, b, a, lo, hi, W, g) in enumerate(stages):
                at = (self.index[loc], n, slice(slot * c.rank, slot * c.rank + len(R)))
                self.read[at], self.write[at], self.colmap[at] = R.float(), W.float(), slot * c.groups + g
                self.coef[at] = torch.stack([b, a, lo, hi], -1).float()

    def delta(self, i: int, x: torch.Tensor) -> torch.Tensor:
        """float32 [T, d] edit at location ``i`` for residual ``x`` [T, d]; graph-safe."""
        x = x.float()
        factor, total = self.factor[: x.shape[0]], torch.zeros_like(x)
        for n in range(self.capacity.stages):
            b, a, lo, hi = self.coef[i, n].unbind(-1)
            u = (x + total) @ self.read[i, n].T + b
            coeff = a * u + torch.clamp(u, lo, hi) - u
            total = total + (coeff * factor.index_select(1, self.colmap[i, n])) @ self.write[i, n]
        return total


def group_factor(key, prompt_len: int, start: int, count: int) -> torch.Tensor:
    """Selector mask times schedule for logical positions [start, start + count)."""
    end, (kind, _, params) = start + count, key.schedule
    mask = key.selector.mask(prompt_len, max(end, prompt_len))[start:end]
    return mask.float() * schedule(torch.arange(start, end) - prompt_len, kind, **dict(params))


def fill_factors(out: torch.Tensor, rows, groups: int):
    """``rows``: (token offset, count, first logical position, prompt length, slot, Lowered)."""
    out.zero_()
    for offset, count, start, prompt_len, slot, lowered in rows:
        for g, key in enumerate(lowered.groups if slot else ()):
            out[offset:offset + count, slot * groups + g] = group_factor(key, prompt_len, start, count)
    return out


def payload(files, *, force=False, conflict="warn") -> str:
    """The worker's request argument: (path relative to the registry, behavior digest, multiplier)."""
    return json.dumps({"files": [[str(p), d, float(m)] for p, d, m in files], "force": bool(force),
                       "conflict": conflict}, sort_keys=True, separators=(",", ":"))


def cache_salt(stack: str, client: str | None = None) -> str:
    """Prefix-cache partition for a steered request: every block carries the full stack."""
    return "tenet-" + hashlib.sha256(json.dumps([stack, client]).encode()).hexdigest()


def sign(text: str, secret: str) -> str:
    return hmac.new(secret.encode(), text.encode(), hashlib.sha256).hexdigest()


def verify(extra: dict | None, secret: str | None, error=ValueError) -> None:
    """Refuse a ``tenet`` request argument this server's middleware did not sign."""
    extra = extra or {}
    if ("tenet" in extra or "tenet_sig" in extra) and not (
            secret and isinstance(extra.get("tenet"), str) and isinstance(extra.get("tenet_sig"), str)
            and hmac.compare_digest(sign(extra["tenet"], secret), extra["tenet_sig"])):
        raise error("vllm_xargs.tenet is reserved: select steering with the model name or tenet field")


def compile_payload(text: str, config: Config, spec, actual, snapshots=None) -> Lowered:
    """The worker's side of ``payload``: the same files, checks and composition as the frontend."""
    obj, items, root = json.loads(text), [], Path(config.files).resolve(strict=True)
    for rel, digest, multiplier in obj["files"]:
        if snapshots is None:
            path = (root / rel).resolve(strict=True)
            if not path.is_relative_to(root):
                raise refuse("stack files must live inside the registry directory", "")
            f = read_file(path)
        else:
            f = snapshots[digest]
        if f.digests.behavior_digest != digest:
            raise SteerError("digest_mismatch", f"{rel} changed since it was registered")
        check_file(f)
        items.append(StackItem(f, multiplier))
    compiled = compile_stack(shape_loaded(spec), items, actual=actual, force_strength=obj["force"],
                             conflict=obj["conflict"], max_files=config.max_files)
    return lower(compiled, config.capacity)
