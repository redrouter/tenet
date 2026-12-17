"""Compile steering files into a stack and apply it with site hooks on the Transformers backend.

``compile_stack`` opens and checks each file (fail closed), enforces base binding, clamps request
strengths to each op's declared range, expands ops per (site, layer), runs the conflict checks
and composes the plan (``tenet.ops.compose``) with tensors on the model's device. ``steering``
registers hooks that run the reference kernels of ``tenet.ops.math`` in float32.

Runtime semantics this backend fixes:

- An op's strength is ``multiplier * strength.default``, clamped to ``[strength.min,
  strength.max]`` (an absent bound is the default, as the validator reads it) unless forced.
- ``resid_norm_rel_static`` adds become absolute vectors ``v/|v| * resid_norm_median[L]`` of
  their own file at compile time, so files with different medians stack exactly.
- Schedules ``over: generated`` count steps from the first generated token (prompt positions
  are negative); ``phase_token_index`` counts tokens since the current phase began.
- ``generated[...]`` selectors with a negative index or bound are refused
  (``unsupported_selector``): they depend on the final length, which cached decoding does not
  know, so cached and uncached passes would steer different tokens.
- Legacy gates are evaluated at their site before the ops there run, and must not sit downstream of
  the ops they control. ``after_prefill`` gates reduce the prompt (``prompt`` or
  ``prompt[-1]``), latch, and apply to every position of the request; ``per_token`` gates use a
  ``running`` reduction over every token so far. A linear probe reduces scores; CAST cosine
  pools activations first (``max`` is componentwise). ``bias`` is added to either score.
- A file's companion adapters (``binding.adapters``) are digest-checked at compile time and
  applied per row before any steering hook, without editing the shared base weights. Every file
  in a stack must name the same companions (``companion_conflict``).
- ``read: unsteered_prompt`` gates share one prompt-only pre-read with all stack writes
  disabled. They can control earlier writes, see no file's writes and never reread during
  cached decoding. The pre-read stops as soon as all requested gates have latched.
"""

from __future__ import annotations

import importlib
import math
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, is_dataclass
from functools import partial
from typing import Any

import torch

from tenet.format import container as ct
from tenet.format.canonical import canonicalize
from tenet.format.errors import TenetFormatError
from tenet.format.io import SteeringFile, read_file
from tenet.format.manifest import FORMAT
from tenet.format.validate import check_bytes
from tenet.ops import compose as C
from tenet.ops import math as K
from tenet.ops.gates import GateState, cast_cosine_score, linear_probe_score, reduce_activations
from tenet.ops.phases import Phase
from tenet.ops.positions import Selector, SelectorError, parse_selector
from tenet.ops.strength import clamp_multiplier, schedule

from .families import SiteUnavailable
from .load import bind_companions
from .session import Session, companion_hook
from .sites import register_site_hook

MAX_FILES = 4
_MARKERS = dict(think_open="think_open", think_close="think_close", tool_open="tool_call_open",
                tool_close="tool_call_close", turn_open="turn_open", turn_close="turn_close")


class SteerError(ValueError):
    """A refused stack or request; ``code`` is stable and ``report`` holds details when known."""

    def __init__(self, code: str, message: str, report: Any = None):
        self.code, self.report = code, report
        super().__init__(f"{code}: {message}")


@dataclass(frozen=True)
class StackItem:
    file: Any  # a path or an opened SteeringFile
    multiplier: float = 1.0
    disabled_ops: tuple[str, ...] = ()


@dataclass(frozen=True)
class MaskKey:
    """Everything that decides an op's per-position factor; ops sharing it may be summed."""

    selector: Selector
    phases: tuple[int, ...] | None
    roles: tuple[str, ...] | None
    include_history: bool
    schedule: tuple  # (kind, over, ((param, value), ...))


@dataclass
class GateSpec:
    key: tuple[int, str]
    site: str
    layer: int
    kind: str
    w: torch.Tensor
    bias: float
    over: str
    fn: str
    latch: str
    fn_type: str
    threshold: float
    sharpness: float
    read: str | None = None


@dataclass
class CompiledStack:
    plan: dict[tuple[str, int], list[C.OpInstance]]
    gates: dict[tuple[str, int], list[GateSpec]]
    report: dict
    markers: dict[str, int] | None = None
    needs_spans: bool = False
    needs_history: bool = False
    locations: set = field(default_factory=set)
    companions: list = field(default_factory=list)


def _plain(obj):
    if is_dataclass(obj):
        return asdict(obj)
    return obj.model_dump() if hasattr(obj, "model_dump") else str(obj)


def _binding():
    try:
        return importlib.import_module("tenet.format.binding")
    except ImportError as exc:
        raise SteerError("binding_unavailable", "tenet.format.binding is not installed") from exc


def _markers(loaded) -> dict[str, int] | None:
    try:
        found = loaded.adapter.markers(loaded.tokenizer)
    except KeyError:
        return None
    # A family without thinking or tool-call markers tracks only the phases it can see.
    return {k: getattr(found, v) for k, v in _MARKERS.items() if getattr(found, v) is not None}


def _schedule_key(sched) -> tuple:
    """Only the declared fields reach ``schedule``; ``x-`` extensions are ignored."""
    params = {}
    if sched.type == "window":
        params = {"start": sched.start, "end": math.inf if sched.end is None else sched.end}
    elif sched.type == "exp_decay":
        params = {"half_life": sched.half_life, "floor": sched.floor}
    elif sched.type == "piecewise_linear":
        knots = [tuple(k) for k in sched.knots]
        params = {"knots": tuple(knots if len(knots) > 1 else [knots[0], (knots[0][0] + 1, knots[0][1])])}
    return sched.type, getattr(sched, "over", "generated"), tuple(sorted(params.items()))


def _open(file) -> SteeringFile:
    """Read a path, or re-check an opened file in full (it may have been read with
    ``verify=False`` or changed since): the manifest in use and its tensors are serialized and
    validated again, digests included."""
    if not isinstance(file, SteeringFile):
        return read_file(file)
    obj = file.manifest.to_json_obj()
    obj.pop("digests", None)
    if file.digests is not None:
        obj["digests"] = file.digests.model_dump()
    meta = {"format": FORMAT, "spec_version": obj["spec_version"], "tenet": canonicalize(obj).decode(),
            "behavior_digest": file.digests.behavior_digest if file.digests else ""}
    result = check_bytes(ct.serialize(meta, file.raw))
    result.report.raise_for_errors()
    return SteeringFile(result.manifest, result.manifest.digests, result.metadata, result.tensors, file.path)


def _selector(text, where):
    try:
        selector = parse_selector(text)
    except SelectorError as exc:
        raise SteerError("unsupported_selector", f"{where}: {exc}") from None
    if selector.region == "generated" and min(
            (b for b in (selector.index, *(selector.bounds or ())) if b is not None), default=0) < 0:
        raise SteerError("unsupported_selector", f"{where}: {text} counts from the end of the "
                         "generation, which cached decoding cannot know")
    return selector


def _strength(op, multiplier, force, where, report):
    s = op.strength
    lo, hi = (s.default if b is None else b for b in (s.min, s.max))
    requested = multiplier * s.default
    value, changed = clamp_multiplier(requested, lo, hi, force=force)
    if force and not lo <= requested <= hi:
        report["forced_strengths"].append({**where, "requested": requested, "range": [lo, hi]})
    elif changed:
        report["clamps"].append({**where, "requested": requested, "effective": value, "range": [lo, hi]})
    return float(value)


def compile_stack(loaded, stack, *, actual=None, force_binding=False, force_strength=False,
                  conflict="warn", max_files=MAX_FILES) -> CompiledStack:
    """Compile ``[StackItem | path | SteeringFile, ...]`` for ``loaded``; see the module doc.

    Every refusal is a ``SteerError`` with a stable code and the report built so far: format
    errors keep their code, conflict refusals become ``stack_conflict`` (and the like) with the
    findings merged into ``report["conflicts"]``, and an op the composer rejects is
    ``invalid_op``."""
    if conflict not in ("warn", "error"):
        raise ValueError("conflict must be 'warn' or 'error'")
    report = {"files": [], "clamps": [], "forced_strengths": [], "downgrades": [], "conflicts": [],
              "conflict_policy": conflict, "binding": {"forced": False, "findings": []}}
    try:
        return _compile(loaded, stack, report, actual, force_binding, force_strength, conflict, max_files)
    except SteerError:
        raise
    except TenetFormatError as exc:
        raise SteerError(exc.code, exc.message, report) from exc
    except C.StackError as exc:
        report["conflicts"] += exc.report.to_dict()["findings"]
        raise SteerError(exc.code.lower(), "the stack was refused", report) from exc
    except ValueError as exc:
        raise SteerError("invalid_op", str(exc), report) from exc


def _compile(loaded, stack, report, actual, force_binding, force_strength, conflict, max_files):
    items = [i if isinstance(i, StackItem) else StackItem(i) for i in stack]
    if len(items) > max_files:
        raise SteerError("too_many_files", f"{len(items)} files exceed the limit of {max_files}")
    files = [_open(i.file) for i in items]
    if files:
        binding = _binding()
        actual = binding.actual_binding(loaded) if actual is None else actual
        report["binding"]["actual"] = {k: getattr(actual, k, None) for k in
                                       ("weights_digest", "tokenizer_digest", "chat_template_digest")}
        for i, f in enumerate(files):
            for finding in binding.verify_binding(f.manifest.binding, actual):
                report["binding"]["findings"].append({"file": i, **_plain(finding)})
        if report["binding"]["findings"] and not force_binding:
            raise SteerError("binding_mismatch", "a file does not bind to the loaded model", report)
        report["binding"]["forced"] = bool(report["binding"]["findings"])
    markers, blocks = _markers(loaded), loaded.adapter.blocks(loaded.model)
    d_model = loaded.adapter.embedding(loaded.model).weight.shape[1]
    compiled = CompiledStack({}, {}, report, markers)
    instances, gates, medians = [], {}, {}
    for idx, (item, f) in enumerate(zip(items, files)):
        m, source = f.manifest, f"{idx}:{f.manifest.name}"
        named = [a.sha256 for a in m.binding.adapters or ()]
        entries = [a.model_dump(exclude={"path"}) for a in m.binding.adapters or ()]
        expected = [a.model_dump(exclude={"path"}) for a in files[0].manifest.binding.adapters or ()]
        if idx and entries != expected:
            raise SteerError("companion_conflict", f"file {idx} names other companion adapters than "
                             "file 0; every file in a stack must name the same ones", report)
        if named:  # every file must have its own verified copy
            resolved = _binding().resolve_adapters(f)
            if not idx:
                compiled.companions = bind_companions(loaded, resolved)
        if m.binding.dims.d_model != d_model or max(o.layers[-1] for o in m.ops) >= len(blocks):
            raise SteerError("dims_mismatch", f"file {idx} does not fit the model's width or depth")
        heads = (m.binding.dims.n_heads, m.binding.dims.head_dim)
        if heads != (loaded.spec.n_heads, loaded.spec.head_dim) and any(
                x.site == "attn_heads" for x in (*m.ops, *m.gates)):
            raise SteerError("dims_mismatch", f"file {idx} declares {heads[0]}x{heads[1]} heads, the model "
                             f"has {loaded.spec.n_heads}x{loaded.spec.head_dim}")
        if unknown := set(item.disabled_ops) - {o.id for o in m.ops}:
            raise SteerError("unknown_op", f"file {idx} has no ops {sorted(unknown)}")
        declared = m.phases.markers if m.phases else {}
        if markers and any(markers.get(k) != v for k, v in declared.items()):
            raise SteerError("phase_marker_mismatch", f"file {idx} declares other marker ids")
        median = f.tensor("info.resid_norm_median").float() if "info.resid_norm_median" in f.raw else None
        if median is not None:
            for layer, value in enumerate(median.tolist()):
                medians.setdefault(layer, value)
        for g in m.gates:
            if (g.latch == "per_token") != (g.reduce.over == "running") or (
                    g.kind == "cast_cosine" and g.reduce.over == "running"):
                raise SteerError("unsupported_gate", f"gate {g.id}: {g.kind} with latch {g.latch} "
                                 f"and reduce over {g.reduce.over} is not supported")
            spec = GateSpec((idx, g.id), g.site, g.layer, g.kind,
                            f.tensor(g.w).to(loaded.device, torch.float32), g.bias, g.reduce.over,
                            g.reduce.fn, g.latch, g.fn.type, g.fn.threshold, g.fn.sharpness or 1.0, g.read)
            gates[spec.key] = spec
        entry = {"index": idx, "name": m.name, "multiplier": item.multiplier, "ops": [], "companions": named,
                 "behavior_digest": f.digests.behavior_digest if f.digests else None,
                 "disabled_ops": sorted(item.disabled_ops)}
        report["files"].append(entry)
        for order, op in enumerate(m.ops):
            if op.id in item.disabled_ops:
                continue
            where = {"file": idx, "op": op.id}
            s = _strength(op, item.multiplier, force_strength, where, report)
            entry["ops"].append({"id": op.id, "kind": op.kind, "site": op.site, "layers": op.layers,
                                 "unit": op.strength.unit, "effective_strength": s})
            phases = None if op.apply.phases is None else tuple(int(Phase[p]) for p in op.apply.phases)
            by_phase = getattr(op.schedule, "over", None) == "phase_token_index"
            if (phases or by_phase) and markers is None:
                if m.phases.fallback != "generated":
                    raise SteerError("phase_tracker_required", f"{source}/{op.id} needs phase markers")
                if by_phase or any(p != int(Phase.prompt) for p in phases):
                    report["downgrades"].append({**where, "to": "generated[*]"})
                phases = phases and tuple(sorted({0 if p == 0 else int(Phase.answer) for p in phases}))
            selector = _selector(op.apply.positions, f"{source}/{op.id}")
            roles = None if op.apply.roles is None else tuple(op.apply.roles)
            key = MaskKey(selector, phases, roles,
                          op.apply.include_history, _schedule_key(op.schedule))
            history = key.include_history and (phases is not None or by_phase)
            compiled.needs_spans |= roles is not None or history
            compiled.needs_history |= history
            gate_key = gate_location = None
            if op.gate:
                gate = gates[idx, op.gate.id]
                gate_key, gate_location = (idx, op.gate.id, op.gate.invert), (
                    gate.layer, C.SITES.index(gate.site))
                if gate.read:
                    gate_location = (-1, 0)  # pre-read precedes every stack write
            for j, layer in enumerate(op.layers):
                if gate_location and gate_location > (layer, C.SITES.index(op.site)):
                    raise SteerError("gate_after_op", f"{source}/{op.id}: its gate reads a later site")
                if op.kind == "writer_delta":
                    writer = dense_writer(loaded, op.site, layer)
                    if writer.in_features != op.input_dim or writer.out_features != d_model:
                        raise SteerError("dims_mismatch", f"{op.id}: writer dimensions differ from file")
                if op.site == "attn_heads":
                    try:
                        loaded.adapter.head_projection(blocks[layer])
                    except SiteUnavailable as exc:
                        raise SteerError("site_unavailable", f"{source}/{op.id}: {exc}") from None
                tensors = {r: f.tensor(n)[j].to(loaded.device, torch.float32) for r, n in op.tensors.items()}
                unit = op.strength.unit
                if unit == "resid_norm_rel_static":
                    v = tensors["vector"]
                    tensors["vector"] = v / v.norm().clamp_min(1e-6) * float(median[layer])
                    unit = "abs"
                instances.append(C.OpInstance(
                    op.kind, op.site, layer, tensors, strength=s, unit=unit, mask_key=key,
                    gate_key=gate_key, source=source, op_id=op.id, order=(idx, order),
                    gate_location=gate_location))
    if instances:
        pushes = {o.layer for o in instances if o.kind == "add" and o.unit != "resid_norm_rel_live"}
        for layer in sorted(pushes - medians.keys()):
            medians[layer] = 1e30  # no file records this layer's norm: the budget is unmeasured
            report["conflicts"].append({"check": "push_budget_unmeasured", "severity": "warn",
                                        "layer": layer, "message": "no residual-norm median"})
            if conflict == "error":
                raise SteerError("push_budget_unmeasured", f"layer {layer} has pushes but no "
                                 "residual-norm median, so the 2x budget cannot be checked", report)
        digests = (report["binding"]["actual"]["weights_digest"],
                   report["binding"]["actual"]["tokenizer_digest"])
        checked = C.check_stack(instances, medians, policy=conflict,
                                bindings={o.source: digests for o in instances},
                                runtime_weights_digest=digests[0])
        report["conflicts"] += checked.to_dict()["findings"]
    for op in C.compose(instances):
        compiled.plan.setdefault((op.site, op.layer), []).append(op)
    for g in gates.values():
        compiled.gates.setdefault((g.site, g.layer), []).append(g)
    compiled.locations = set(compiled.plan) | set(compiled.gates)
    return compiled


# Application


def _factor(session, cache, group, rows, key: MaskKey, device):
    """(bool mask, float schedule) [rows, T] for the current pass, cached per pass."""
    if (group, key) in cache:
        return cache[group, key]
    width = session.width_new
    mask = torch.zeros(len(rows), width, dtype=torch.bool)
    value = torch.zeros(len(rows), width)
    kind, over, params = key.schedule
    for i, r in enumerate(rows):
        row = session.current[r]
        if not row.cols:
            continue
        ok = key.selector.mask(row.prompt_len, row.total)[row.start:]
        if key.phases is not None:
            phases = torch.tensor(row.phases[key.include_history])
            ok &= torch.isin(phases, torch.tensor(key.phases))
        if key.roles is not None:
            if session.rows[r].spans is None:
                raise SteerError("role_spans_required", "an op selects roles; pass role spans")
            ok &= torch.tensor([role in key.roles for role in row.roles])
        steps = (torch.tensor(row.phase_index[key.include_history]) if over == "phase_token_index"
                 else torch.arange(row.start, row.total) - row.prompt_len)
        mask[i, row.cols] = ok
        value[i, row.cols] = schedule(steps, kind, **dict(params))
    cache[group, key] = mask.to(device), value.to(device)
    return cache[group, key]


def _gate(session, rows, g: GateSpec, h):
    x = h.float()
    scores = linear_probe_score(x, g.w, g.bias) if g.kind == "linear_probe" else None
    values = torch.zeros(x.shape[:2], device=x.device)
    for i, r in enumerate(rows):
        row, state = session.current[r], session.rows[r].gates
        cols = torch.tensor(row.cols, dtype=torch.long, device=x.device)
        if getattr(session, "pre_read", False):
            cols = cols[:row.prompt_len]
        if g.latch == "per_token":
            if not row.cols:
                continue
            if g.key not in state:
                state[g.key] = GateState("per_token", kind=g.fn_type, threshold=g.threshold,
                                         sharpness=g.sharpness, running=g.fn)
                values[i, cols] = state[g.key].prefill(scores[i, cols])
            else:
                for c in row.cols:
                    values[i, c] = state[g.key].update(scores[i, c])
            continue
        if session.fresh:
            prompt = cols[: row.prompt_len]
            if not len(prompt):
                raise SteerError("empty_prompt", f"gate {g.key[1]} needs at least one prompt token")
            if g.kind == "cast_cosine":
                pooled = reduce_activations(x[i, prompt], g.over, g.fn, len(prompt))
                score = cast_cosine_score(pooled, g.w) + g.bias
            else:
                picked = scores[i, prompt]
                last = g.over == "prompt[-1]" or g.fn == "last"
                score = picked[-1] if last else picked.mean() if g.fn == "mean" else picked.max()
            latch = GateState("after_prefill", kind=g.fn_type, threshold=g.threshold,
                              sharpness=g.sharpness)
            state[g.key] = latch.update(score, prefill=True)
        values[i, cols] = state[g.key]
    return values


def _run(op: C.OpInstance, h, mask, s, gate, writer_input=None):
    t, s = op.tensors, s * op.strength
    if op.kind == "writer_delta":
        return K.apply_writer_delta(h, writer_input, t["read"], t["write"], t["bias"], s, mask=mask, gate=gate)
    if op.kind == "add":
        return K.apply_add(h, t["vector"], s, mask=mask, gate=gate, unit=op.unit)
    if op.kind == "head_add":
        heads = h.reshape(*h.shape[:2], *t["vector"].shape)
        return K.apply_head_add(heads, t["vector"], t["head_mask"], s, mask=mask, gate=gate).reshape(h.shape)
    if op.kind == "affine":
        return K.apply_affine(h, t["basis"], t["A"], t["c"], s, mask=mask, gate=gate)
    extra = dict(ref_mean=t.get("ref_mean"), write=t.get("write"), mask=mask, gate=gate)
    if op.kind == "ablate":
        return K.apply_ablate(h, t["basis"], t["alpha"], s, **extra)
    return K.apply_clamp(h, t["basis"], t["lo"], t["hi"], s, **extra)


def _site(session, site, layer, h, writer_input=None):
    pre_read = getattr(session, "pre_read", False)
    out, cache = None, session.cache
    for group, (stack, rows) in enumerate(session.groups):
        ops, gates = stack.plan.get((site, layer), ()), stack.gates.get((site, layer), ())
        if pre_read:
            gates = [g for g in gates if g.read]
            if not gates:
                continue
            # Activations are compact, but _gate addresses the original session rows.
            indices = [session.read_index[r] for r in rows]
        else:
            if not ops and not gates:
                continue
            indices = rows
        whole = len(rows) == h.shape[0]
        index = torch.tensor(indices, device=h.device)
        sub = h if whole else h.index_select(0, index)
        if pre_read:
            for g in gates:
                _gate(session, rows, g, sub)
                session.pending_reads.remove((group, g.key))
            if not session.pending_reads:
                raise _PromptReadDone
            continue
        for g in gates:  # gates read the site before its ops run
            if not g.read:
                session.gate_values[group, g.key] = _gate(session, rows, g, sub)
        for op in ops:
            mask, s = _factor(session, cache, group, rows, op.mask_key, h.device)
            gate = None
            if op.gate_key is not None:
                gate = session.gate_values[group, op.gate_key[:2]]
                gate = 1 - gate if op.gate_key[2] else gate
            inputs = writer_input if whole or writer_input is None else writer_input.index_select(0, index)
            sub = _run(op, sub, mask, s, gate, inputs)
        if ops:
            out = sub if whole else (h if out is None else out).index_copy(0, index, sub)
    return out


def _begin(session, module, args, kwargs):
    if getattr(session, "pre_read", False):
        return
    ids = kwargs.get("input_ids", args[0] if args else None)
    if ids is None:
        raise SteerError("input_ids_required", "steering tracks tokens, so pass input_ids")
    mask = kwargs.get("attention_mask", args[1] if len(args) > 1 else None)
    cache = kwargs.get("cache", kwargs.get("past_key_values"))
    past = 0 if cache is None else int(cache.get_seq_length())
    session.advance(ids, mask, past)
    session.width_new, session.cache, session.gate_values = ids.shape[1], {}, {}
    per_row = session.compiled
    if isinstance(per_row, (list, tuple)):
        if len(per_row) != ids.shape[0]:
            raise SteerError("batch_mismatch", f"{len(per_row)} stacks for {ids.shape[0]} rows")
        groups = {}
        for r, stack in enumerate(per_row):
            if stack is not None:
                groups.setdefault(id(stack), (stack, []))[1].append(r)
        session.groups = list(groups.values())
    else:
        session.groups = [(per_row, list(range(ids.shape[0])))]
    reads = [(group, rows, g) for group, (stack, rows) in enumerate(session.groups)
             for gates in stack.gates.values() for g in gates if g.read]
    if reads and session.fresh:
        _read_prompt(session, module, args, kwargs, ids, reads)
    for group, rows, g in reads:
        values = torch.zeros(len(rows), ids.shape[1], device=ids.device)
        for i, r in enumerate(rows):
            values[i, session.current[r].cols] = session.rows[r].gates[g.key]
        session.gate_values[group, g.key] = values


class _PromptReadDone(Exception):
    """Internal early exit: no later layers or output head are needed."""


def _read_prompt(session, module, args, kwargs, ids, reads):
    # Preserve prompt columns and explicit positions, excluding generated tokens. Never
    # pass the caller's KV/recurrent cache: the read must not populate or mutate it.
    allowed = {"input_ids", "attention_mask", "position_ids", "token_type_ids", "cache_position",
               "cache", "past_key_values", "use_cache", "return_dict", "output_attentions",
               "output_hidden_states", "logits_to_keep", "num_logits_to_keep"}
    unknown_data = any(k not in allowed and v is not None
                       and not (isinstance(v, (dict, list, tuple, set)) and len(v) == 0)
                       for k, v in kwargs.items())
    if len(args) > 2 or unknown_data or module.training:
        raise SteerError("unsupported_gate_read_inputs",
                         "unsteered_prompt requires eval mode and standard text inputs")
    selected = sorted({r for _, rows, _ in reads for r in rows})
    session.read_index = {r: i for i, r in enumerate(selected)}
    columns = [row.cols[:row.prompt_len] for row in (session.current[r] for r in selected)]
    end = max((cols[-1] + 1 for cols in columns if cols), default=ids.shape[1])

    def prompt_slice(value):
        # Batch precedes sequence even for multi-axis positions. Keep shared inputs.
        if len(selected) < ids.shape[0] and value.ndim >= 2 and value.shape[-2] == ids.shape[0]:
            return value[..., selected, :end]
        return value[..., :end]

    read_ids = prompt_slice(ids)
    mask = torch.zeros_like(read_ids)
    for i, cols in enumerate(columns):
        mask[i, cols] = 1
    read_kwargs = {k: prompt_slice(v) for k, v in kwargs.items()
                   if k in {"position_ids", "token_type_ids", "cache_position"} and v is not None}
    session.pending_reads = {(group, g.key) for group, _, g in reads}
    session.pre_read = True
    try:
        with torch.no_grad():
            module(input_ids=read_ids, attention_mask=mask, use_cache=False, **read_kwargs)
        raise SteerError("gate_read_unavailable", "the forward pass did not visit every gate site")
    except _PromptReadDone:
        pass
    finally:
        session.pre_read = False


@contextmanager
def steering(loaded, compiled, *, prompt_lengths=None, role_spans=None):
    """Apply ``compiled`` (one stack for the batch, or one per row with None for unsteered rows)
    to every forward pass of ``loaded.model`` inside the block. ``prompt_lengths`` and
    ``role_spans`` describe each fresh pass (see ``Session.expect``). Sessions do not nest."""
    if getattr(loaded.model, "_tenet_steering", None) is not None:
        raise SteerError("steering_active", "this model is already steered; leave that block first")
    many = isinstance(compiled, (list, tuple))
    stacks = [c for c in (compiled if many else [compiled]) if c is not None]
    session = Session(next((c.markers for c in stacks), None),
                      history=any(c.needs_history for c in stacks))
    session.compiled = compiled
    session.expect(prompt_lengths, role_spans)
    handles = [loaded.model.register_forward_pre_hook(partial(_begin, session), with_kwargs=True)]
    loaded.model._tenet_steering = session
    try:
        # Companions first: forward hooks run in registration order, so steering sees base + LoRA.
        for name in sorted({n for c in stacks for comp in c.companions for n in comp.deltas}):
            handles.append(loaded.model.get_submodule(name).register_forward_hook(companion_hook(session, name)))
        for site, layer in sorted(set().union(*(c.locations for c in stacks))):
            if any(op.kind == "writer_delta" for c in stacks for op in c.plan.get((site, layer), ())):
                def writer_hook(module, args, kwargs, output, site=site, layer=layer):
                    inputs = args[0] if args else kwargs["input"]
                    return _site(session, site, layer, output, inputs)
                handles.append(dense_writer(loaded, site, layer).register_forward_hook(writer_hook, with_kwargs=True))
            else:
                handles.append(register_site_hook(loaded, site, layer, partial(_site, session, site, layer)))
        yield session
    finally:
        loaded.model._tenet_steering = None
        for handle in handles:
            handle.remove()


def dense_writer(loaded, site, layer):
    """The final dense projection at a supported token-mixer/MLP writer site."""
    block = loaded.blocks[layer]
    module = loaded.adapter.attn(block) if site == "attn_out" else loaded.adapter.mlp(block)
    writer = (getattr(module, "o_proj", None) or getattr(module, "out_proj", None)
              if site == "attn_out" else getattr(module, "down_proj", None))
    if site not in {"attn_out", "mlp_out"} or not isinstance(writer, torch.nn.Linear):
        raise SteerError("site_unavailable", f"{site}:{layer}: requires a dense writer")
    return writer
