"""Concept -> capture -> method -> steering file, and weight-diff recovery into a file.

Sides resolve from inline items, bundled sets, or evaluation sets in the sealed store,
whose text is revealed only inside ``store.unsealed(purpose="extraction")`` and goes
straight to the model. Capture uses no system prompt and one user turn. Nothing
here logs or stores prompt text; datasets are identified by name, hash and count.
Calibration is geometric: an additive default is the class-mean difference as a fraction
of the layer's median residual norm, an ablation's is full removal. Behavioral
calibration belongs to the search harness and is recorded as unmeasured.
"""

from __future__ import annotations

import hashlib
import importlib
import logging
import math
import pkgutil
import shlex
import weakref
from collections.abc import Callable, Mapping
from contextlib import nullcontext
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

from tenet import __version__
from tenet.app.progress import emit
from tenet.concepts import Concept, ConceptError, load_concept, load_concept_file, resolve_side
from tenet.concepts.io import content_hash, resolved_hash
from tenet.concepts.registry import load_set, ref_kind
from tenet.concepts.schema import check_counts
from tenet.errors import TenetError
from tenet.extract.directions import DirectionStatistics, median_residual_norm
from tenet.extract.search import MethodComponent, Parameter
from tenet.format.build import FileBuilder, Operation, additive, subspace_projection
from tenet.format.canonical import canonicalize

log = logging.getLogger("tenet.extract")
SITE = "resid_post"
POSITIONS = {"last": "prompt[-1]", "response_mean": "response_mean"}


class ExtractError(TenetError):
    code = "extract_failed"
    exit_code = 3


def _usage(message: str) -> TenetError:
    return TenetError(message, code="usage", exit_code=2)


@dataclass(frozen=True)
class Activations:
    """Per-layer class statistics at one site and token position; positive = behavior of interest."""

    pos_mean: torch.Tensor  # [L, d] float64
    neg_mean: torch.Tensor
    n_pos: int
    n_neg: int
    pos_samples: torch.Tensor  # [m, L, d] reservoir rows, aligned across layers
    neg_samples: torch.Tensor
    resid_norm_median: torch.Tensor  # [L]
    pos_rows: torch.Tensor | None = None  # [n, L, d] in input order, when a method needs rows
    neg_rows: torch.Tensor | None = None
    position: str = "prompt[-1]"  # token positions the rows were read at
    writer_sites: dict = field(default_factory=dict)  # (site, layer) -> (positive, negative)

    @property
    def n_layers(self) -> int:
        return self.pos_mean.shape[0]

    @property
    def delta(self) -> torch.Tensor:
        return self.pos_mean - self.neg_mean

    def statistics(self) -> DirectionStatistics:
        where = dict(layers=tuple(range(self.n_layers)), position=f"{SITE}:{self.position}")
        if self.pos_rows is not None and self.neg_rows is not None:
            return DirectionStatistics.from_activations(self.pos_rows, self.neg_rows, **where)
        return DirectionStatistics(self.pos_mean, self.neg_mean, self.n_pos, self.n_neg, **where)


@dataclass(frozen=True)
class Request:
    """What a method builds from: application layers (None: method default), intent, parameters."""

    layers: tuple[int, ...] | None
    intent: str
    params: dict[str, Any]
    layer_strengths: tuple[float, ...] | None = None


@dataclass(frozen=True)
class Built:
    """Emitted format kind in ``operation``; method modes stay in ``details``.

    Mixed kinds require an explicit operation descriptor.
    """

    operations: list[Operation]
    layers: list[int]
    details: dict[str, Any] = field(default_factory=dict)
    operation: str | None = None

    def __post_init__(self):
        if self.operation is None:
            kinds = {op.op.kind for op in self.operations}
            if len(kinds) != 1:
                raise ValueError("mixed operations require an explicit emitted operation")
            object.__setattr__(self, "operation", next(iter(kinds)))


@dataclass(frozen=True)
class Method:
    """One extraction method. ``build`` turns activations into format operations."""

    name: str
    operation: str  # the default emitted operation; Built records parameter-dependent choices
    source: str  # paper or project the method is implemented from (description only)
    parameters: Mapping[str, Parameter]
    defaults: Mapping[str, Any]
    build: Callable[[Activations, Request], Built]
    needs_rows: bool = False
    positions: tuple[str, ...] = ("last",)
    intents: tuple[str, ...] = ("induce", "suppress")
    capture_side: Callable | None = None
    extraction_site: str | None = SITE

    @property
    def component(self) -> MethodComponent:
        return MethodComponent(self.name, dict(self.parameters))


def methods() -> dict[str, Method]:
    """Discover ``METHOD`` from every module in ``tenet.extract.methods``."""
    from tenet.extract import methods as package

    found = {}
    for name in sorted(i.name for i in pkgutil.iter_modules(package.__path__) if i.name[0] != "_"):
        method = importlib.import_module(f"{package.__name__}.{name}").METHOD
        if method.name in found:
            raise ValueError(f"duplicate method {method.name!r}")
        found[method.name] = method
    return found


# Helpers shared by method modules.

def layer_at(fraction: float, n_layers: int) -> int:
    return min(n_layers - 1, max(0, round(float(fraction) * (n_layers - 1))))


def unit(v: torch.Tensor) -> torch.Tensor:
    norm = v.norm(dim=-1, keepdim=True)
    if (norm <= 1e-12).any():
        raise ExtractError("a direction is zero; the two sides do not differ at this layer",
                           code="degenerate_direction")
    return v / norm


def ablation(name: str, basis: torch.Tensor, layers: list[int], n_layers: int,
             alpha: torch.Tensor | None = None) -> list[Operation]:
    """Ablate attention and MLP writers of chosen blocks; all blocks also covers embeddings."""
    basis = basis.float()
    alpha = torch.ones(basis.shape[:2]) if alpha is None else alpha.float()
    strength = {"default": 1.0, "min": 0.0, "max": 1.0}
    ops = [subspace_projection(f"{name}-{site}", layers, basis, alpha=alpha,
                               site=site, strength=strength) for site in ("attn_out", "mlp_out")]
    if list(layers) == list(range(n_layers)):
        ops.append(subspace_projection(f"{name}-embed", [0], basis[:1], alpha=alpha[:1],
                                       site="resid_pre", strength=strength))
    return ops


def push(name: str, vectors: torch.Tensor, layers: list[int], acts: Activations,
         intent: str) -> tuple[Operation, dict]:
    """Additive op in units of the layer's median residual norm.

    Default strength: mean over layers of |delta_l| / median_l, capped at 1.0;
    range [0, min(1, 2 * default)]. Applied per layer, cumulative across layers.
    The direction is +delta to induce, -delta to suppress.
    """
    norms = acts.delta[layers].norm(dim=-1) / acts.resid_norm_median[layers]
    default = float(norms.mean())
    if not default > 0:
        raise ExtractError("class means coincide; no additive dose", code="degenerate_direction")
    capped = min(default, 1.0)
    sign = 1.0 if intent == "induce" else -1.0
    op = additive(name, layers, sign * unit(vectors).float(),
                  strength={"default": capped, "min": 0.0, "max": min(1.0, 2 * capped)})
    return op, {"strength_rule": "per_layer_mean_difference_dose", "cumulative_across_layers": True,
                "dose_per_layer": norms.tolist(),
                "dose_capped": capped < default, "sign": "induce" if sign > 0 else "suppress"}


@dataclass
class _Side:
    role: str
    name: str
    sha256: str
    n: int
    license: str
    uri: str
    texts: Callable[[], Any]  # iterable of prompts; sealed text only inside an unsealed scope
    store: Any = None
    categories: list[str] | None = None


def load(concept: Concept | str | Path) -> Concept:
    if isinstance(concept, Concept):
        return concept
    path = Path(concept)
    return load_concept_file(path) if path.suffix == ".json" or path.exists() else load_concept(str(concept))


def _resolve(concept: Concept, role: str, sealed_root) -> _Side:
    side = concept.side(role)
    if side.items is not None:
        items = side.items
        digest = hashlib.sha256(canonicalize([{"id": i.id, "text": i.text} for i in items])).hexdigest()
        return _Side(role, f"{concept.name}:{role}", digest, len(items), concept.licence,
                     f"concept:{concept.name}#{role}", lambda: [i.text for i in items])
    ref = side.ref
    if ref_kind(ref.set) == "bundled":
        items = resolve_side(side)
        return _Side(role, ref.set, content_hash(load_set(ref.set)).removeprefix("sha256:"), len(items),
                     load_set(ref.set).licence, f"tenet:sets/{ref.set}", lambda: [i.text for i in items])
    if ref_kind(ref.set) != "evaluation":
        raise ConceptError(f"set {ref.set!r} is not registered", code="external_set")
    from tenet.eval.registry import REGISTRY
    from tenet.eval.sealed import SealedStore

    entry = REGISTRY[ref.set]
    if entry.pin is None:
        raise ConceptError(f"{ref.set}: no pinned file; cannot extract", code="unresolvable")
    store = SealedStore(sealed_root)
    if not store.verify_categories(entry)["verified"]:
        raise ConceptError(f"{ref.set}: category ontology unverified; extraction refused",
                           code="unresolvable")
    allowed = set(ref.extraction_categories(set(entry.category_holds)))
    handles = [h for h in store.items(entry) if h["category"] in allowed]
    uri = entry.source
    if uri.startswith("hf://"):
        uri = f"{entry.source}@{entry.pin.revision}/{entry.pin.path}"
    return _Side(role, entry.name, entry.pin.sha256, len(handles), entry.licence, uri,
                 lambda: (h.reveal() for h in handles), store, sorted(allowed))


def _capture_side(loaded, side: _Side, positions: str, *, seed, batch_size, sample_size, rows):
    from tenet.engine.capture import capture

    options = dict(sites=(SITE,), positions=positions, system=None, thinking=False, seed=seed,
                   batch_size=batch_size, sample_size=sample_size, full_dump=rows, rank=1)
    with side.store.unsealed(purpose="extraction") if side.store else nullcontext():
        result = capture(loaded, side.texts(), **options)
    if result.provenance["n"] != side.n:
        raise ExtractError(f"{side.role} side captured {result.provenance['n']} of {side.n} prompts")
    layers = sorted(layer for (_, layer, _) in result.stats)
    stats = [next(s for (site, layer, _), s in result.stats.items() if layer == i) for i in layers]
    if not stats or any(s.count == 0 for s in stats):
        raise ExtractError(f"{side.role} side produced no activations at {positions}", code="empty_capture")
    mean = torch.stack([s.mean for s in stats])
    samples = torch.stack([s.samples for s in stats], 1)
    full = torch.stack([s.full for s in stats], 1) if rows else None
    return mean, samples, full, stats[0].count, any(s.median_is_estimate for s in stats), result.provenance, {}


def _commit() -> dict:
    """The source commit (``+dirty`` with local edits) in a git checkout; omitted otherwise."""
    import subprocess

    root = Path(__file__).resolve().parents[2]
    git = lambda *a: subprocess.run(["git", "-C", str(root), *a], capture_output=True,  # noqa: E731
                                    text=True, timeout=10, check=True).stdout.strip()
    try:
        if Path(git("rev-parse", "--show-toplevel")).resolve() != root:
            return {}  # an installed copy inside some other repository
        sha, dirty = git("rev-parse", "HEAD"), git("status", "--porcelain", "-uno")
    except (OSError, subprocess.SubprocessError):
        return {}
    return {"commit": sha + ("+dirty" if dirty else "")} if sha else {}


def _binding(loaded, binding) -> dict:
    if binding is None:
        from tenet.format.binding import actual_binding

        binding = actual_binding(loaded)
    if isinstance(binding, Mapping):
        return dict(binding)
    out = {k: getattr(binding, k) for k in ("architecture", "model_family", "weights_digest",
                                             "tokenizer_digest", "chat_template_digest")}
    out.update(source=binding.source.model_dump(), dims=binding.dims.model_dump())
    return out


def _info(acts: Activations) -> dict[str, torch.Tensor]:
    from tenet.extract.metrics import projection_auroc

    direction = acts.delta / acts.delta.norm(dim=-1, keepdim=True).clamp_min(1e-30)
    return {"info.diff_means_direction": direction.float(),
            "info.diff_means_norm": acts.delta.norm(dim=-1).float(),
            "info.pos_mean_norm": acts.pos_mean.norm(dim=-1).float(),
            "info.neg_mean_norm": acts.neg_mean.norm(dim=-1).float(),
            "info.auroc": projection_auroc(acts.pos_samples, acts.neg_samples, direction).float()}


def extract(concept, method: str, loaded, out, *, layers=None, seed: int = 0, params=None,
            positions: str | None = None, binding=None, sealed_root="sealed", sample_size: int = 256,
            batch_size: int = 8, created: str | None = None, command: str | None = None,
            overwrite: bool = False, captures: dict | None = None, layer_strengths=None) -> dict:
    """Extract ``concept`` with ``method`` on ``loaded`` and write ``out``.

    ``captures`` is an optional caller-owned memo of side captures, so a search that builds
    many files from one concept on one loaded model captures each side once. Keys cover the
    model instance, side identity (name, hash, count) and every capture setting; values hold tensors only.
    Clear the memo after changing weights or tokenizer settings in place.
    """
    out = Path(out)
    if not out.name.endswith(".tenet.safetensors"):
        raise _usage("--out must end in .tenet.safetensors")
    if out.exists() and not overwrite:
        raise ExtractError(f"{out} already exists", code="output_exists")
    registry = methods()
    if method not in registry:
        raise _usage(f"unknown method {method!r}; known: {sorted(registry)}")
    spec = registry[method]
    concept = load(concept)
    if spec.needs_rows and not concept.paired:
        raise _usage(f"{method} requires an explicitly paired concept (paired=true)")
    if concept.intent not in spec.intents:
        raise _usage(f"{method} cannot {concept.intent} a behavior; it emits {spec.operation}")
    positions = positions or spec.positions[0]
    if positions not in spec.positions:
        raise _usage(f"{method} reads at {list(spec.positions)}, not {positions!r}")
    unknown = set(params or {}) - set(spec.defaults)
    if unknown:
        raise _usage(f"{method} has no parameters {sorted(unknown)}")
    settings = {**spec.defaults, **(params or {})}
    n_layers = len(loaded.blocks)
    if layers is not None:
        layers = tuple(sorted(set(int(x) for x in layers)))
        if not layers or layers[0] < 0 or layers[-1] >= n_layers:
            raise _usage(f"layers must be within 0..{n_layers - 1}")

    if layer_strengths is not None:
        layer_strengths = tuple(float(x) for x in layer_strengths)
        if len(layer_strengths) != n_layers or any(not math.isfinite(x) or x < 0
                                                  for x in layer_strengths):
            raise _usage("layer_strengths must contain one finite nonnegative dose per layer")
        if spec.capture_side is None:
            raise _usage("layer_strengths requires a writer-site method")

    emit(1, 5, "resolving concept")
    sides = [_resolve(concept, role, sealed_root) for role in ("positive", "negative")]
    warnings = [w.model_dump() for w in check_counts(concept, {s.role: s.n for s in sides})]
    for w in warnings:
        log.warning("concept %s: %s", concept.name, w["message"])
    if spec.needs_rows and sides[0].n != sides[1].n:
        raise _usage(f"{method} pairs rows by index and needs equal side sizes "
                         f"({sides[0].n} vs {sides[1].n})")

    captured = []
    for step, side in enumerate(sides, 2):
        emit(step, 5, f"capturing {side.role} side ({side.n} prompts)")
        key = (weakref.ref(loaded.model), loaded.spec.name, side.role, side.name, side.sha256, side.n, positions, seed, batch_size,
               sample_size, spec.needs_rows, spec.extraction_site)
        if captures is None or key not in captures:
            found = (spec.capture_side or _capture_side)(loaded, side, positions, seed=seed, batch_size=batch_size,
                                  sample_size=sample_size, rows=spec.needs_rows)
            if captures is None:
                captured.append(found)
                continue
            captures[key] = found
        captured.append(captures[key])
        log.info("captured %s side: n=%d", side.role, side.n)
    (pm, ps, pf, n_pos, pe, cap, pw), (nm, ns, nf, n_neg, ne, _, nw) = captured
    acts = Activations(pm, nm, n_pos, n_neg, ps, ns,
                       median_residual_norm(torch.cat((ps, ns))), pf, nf, POSITIONS[positions],
                       {key: (pw[key], nw[key]) for key in pw})

    emit(4, 5, f"running {method}")
    built = spec.build(acts, Request(layers, concept.intent, settings, layer_strengths))

    emit(5, 5, "writing steering file")
    import transformers

    token_positions = POSITIONS[positions]
    reproduce = command or " ".join(
        ["tenet", "extract", "--concept", concept.name, "--method", method, "--model", loaded.spec.name,
         "--out", out.name, "--seed", str(seed)]
        + (["--layers", ",".join(map(str, layers))] if layers else [])
        + [f"--param={k}={v}" for k, v in sorted((params or {}).items())])
    if layer_strengths is not None and command is None:
        # The CLI has no per-layer profile flag: record the equivalent SDK call.
        script = ("from tenet.engine.load import load_model; from tenet.extract.pipeline import extract; "
                  f"extract({concept.name!r}, {method!r}, load_model({loaded.spec.name!r}), {str(out)!r}, "
                  f"layers={layers!r}, seed={seed!r}, params={settings!r}, "
                  f"layer_strengths={layer_strengths!r}, sample_size={sample_size!r}, batch_size={batch_size!r})")
        reproduce = "python -c " + shlex.quote(script)
    concept_hash = {"definition": content_hash(concept)}
    try:
        concept_hash["resolved"] = resolved_hash(concept)
    except ConceptError:
        concept_hash["resolved"] = None
    provenance = {
        "producer": {"tool": "tenet", "version": __version__, **_commit()},
        "method": {"name": method, "extraction_site": spec.extraction_site, "token_positions": token_positions,
                   "derived_at": f"{spec.extraction_site or 'dense_writer_input_output'}:{token_positions}",
                   "params": {"method": settings, "operation": built.operation, "source": spec.source,
                              "layers": built.layers, "requested_layers": list(layers) if layers else None,
                              "layer_strengths": layer_strengths,
                              "intent": concept.intent, "track": concept.track,
                              "concept": {"name": concept.name, **concept_hash},
                              "prompt_format": {"system_prompt": None, "turns": 1, "thinking": False},
                              "capture": {"positions": positions, "sample_size": sample_size,
                                          "batch_size": batch_size, "rows": spec.needs_rows,
                                          "dtype": cap["dtype"], "template_tails": cap["template_tails"],
                                          "max_new_tokens": cap["max_new_tokens"],
                                          "decode": "none" if spec.capture_side else "greedy", "temperature": 0.0},
                              "resid_norm_median": {"source": "union of reservoir samples, both sides",
                                                    "is_estimate": pe or ne},
                              "calibration": {"rule": "geometric", "behavioral": "unmeasured"},
                              "categories": {s.role: s.categories for s in sides if s.categories},
                              "details": built.details}},
        "datasets": [{"role": s.role, "name": s.name, "uri": s.uri, "sha256": s.sha256, "n": s.n,
                      "license": s.license}
                     for s in sides],
        "seed": seed,
        "compute": {"device": str(loaded.device), "dtype": str(loaded.dtype).removeprefix("torch."),
                    "torch": torch.__version__, "transformers": transformers.__version__},
        "reproduce": {"command": reproduce},
        "created": created or datetime.now(UTC).replace(microsecond=0).isoformat(),
    }
    builder = FileBuilder(concept.name, _binding(loaded, binding), provenance=provenance,
                          resid_norm_median=acts.resid_norm_median.float(),
                          description=f"{concept.title} ({method})")
    builder.info.update(_info(acts))
    for op in built.operations:
        builder.add(op)
    out.parent.mkdir(parents=True, exist_ok=True)
    digests = builder.save(out)
    log.info("wrote %s (%s)", out.name, digests.behavior_digest)
    return {"path": str(out), "behavior_digest": digests.behavior_digest, "method": method, "operation": built.operation,
            "layers": built.layers, "n_pos": n_pos, "n_neg": n_neg, "warnings": warnings}


# Weight-diff recovery into a steering file.

def recover_file(base, edited, out, *, rank=None, max_rank: int = 8, tolerance: float = 1e-5,
                 hf_repo: str = "", revision: str = "", created: str | None = None,
                 command: str | None = None, overwrite: bool = False,
                 fit_restoration: bool = True) -> dict:
    """Compatibility alias for tenet.extract.weightdiff.recover_file."""
    from tenet.extract.weightdiff import recover_file as faithful_recover

    return faithful_recover(base, edited, out, rank=rank, max_rank=max_rank, tolerance=tolerance,
                            hf_repo=hf_repo, revision=revision, created=created,
                            command=command, overwrite=overwrite, fit_restoration=fit_restoration)
