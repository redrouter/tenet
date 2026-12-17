"""Bundled concepts and sets, discovered from the data directory.

Concepts live in `data/concepts/<name>.json` and sets in `data/sets/<name>.json`.
Add a file; there is no central list. A side that references a set not bundled
here (for example a harmful evaluation set) is resolved by the evaluation
registry at run time, never by this package.
"""

from __future__ import annotations

import json
from importlib.resources import files
from pathlib import Path
from typing import Literal

from tenet.eval.registry import REGISTRY as EVAL_REGISTRY

from .io import load_concept_file, load_set_file
from .schema import Concept, ConceptError, ConceptWarning, ExampleSet, Item, Side, check_counts

DATA = Path(str(files("tenet.concepts") / "data"))
RefKind = Literal["bundled", "evaluation", "unregistered"]
DataStatus = Literal["ready", "needs_setup", "unregistered", "unresolvable"]


def _names(kind: str) -> list[str]:
    directory = DATA / kind
    if directory.is_symlink() or any(p.casefold() == "sealed" for p in directory.resolve().parts):
        raise ValueError("Invalid bundled data directory")
    return sorted(p.stem for p in directory.glob("*.json") if not p.is_symlink() and p.is_file())


def _path(kind: str, name: str) -> Path:
    if name not in _names(kind):
        raise ConceptError(f"no bundled {kind[:-1]} named {name!r}; known: {_names(kind)}",
                           code="not_found")
    return DATA / kind / f"{name}.json"


def list_concepts() -> list[str]:
    return _names("concepts")


def list_sets() -> list[str]:
    return _names("sets")


def harmless_set_names() -> list[str]:
    """Only packaged harmless prompt lists are operands; never consult the eval registry."""
    return [name for name in list_sets() if name.startswith("harmless-")]


def load_harmless_set(name: str) -> ExampleSet:
    if name not in harmless_set_names():
        raise ValueError("Unknown bundled harmless set")
    return load_set(name)


def parse_prompt_list(text: str, what: str) -> list[str]:
    from tenet.extract.calibrate import _prompt_list

    prompts = json.loads(text)
    if not isinstance(prompts, list):
        raise ValueError(f"{what} must be a JSON list of harmless strings")
    return _prompt_list(prompts, what)


def load_concept(name: str) -> Concept:
    concept = load_concept_file(_path("concepts", name))
    if concept.name != name:
        raise ConceptError(f"{name}.json declares name {concept.name!r}")
    return concept


def load_set(name: str) -> ExampleSet:
    example_set = load_set_file(_path("sets", name))
    if example_set.name != name:
        raise ConceptError(f"{name}.json declares name {example_set.name!r}")
    return example_set


def ref_kind(set_name: str) -> RefKind:
    if set_name in list_sets():
        return "bundled"
    if set_name in EVAL_REGISTRY:
        return "evaluation"
    return "unregistered"


def data_status(concept: Concept) -> DataStatus:
    """Whether a build can resolve both sides, judged from registry metadata alone.

    `needs_setup` sides need accepted terms and a token before a build can fetch them. This
    never looks in the sealed store, so it cannot say whether the setup has been done. The last two
    values mean that extraction always refuses the concept.
    """
    found: set[DataStatus] = {"ready"}
    for side in (concept.positive, concept.negative):
        kind = "bundled" if side.ref is None else ref_kind(side.ref.set)
        if kind == "unregistered":
            found.add("unregistered")
        elif kind == "evaluation":
            entry = EVAL_REGISTRY[side.ref.set]
            verifiable = entry.pin is not None and (entry.pin.category_column or entry.file_category) and entry.category_holds
            found.add("unresolvable" if not verifiable else "needs_setup" if entry.gated else "ready")
    return next(s for s in ("unregistered", "unresolvable", "needs_setup", "ready") if s in found)


def resolve_side(side: Side) -> tuple[Item, ...]:
    """Return a side's items when they are inline or bundled.

    Sets held by the evaluation registry are fetched into `sealed/` at run time
    and are not resolvable here; asking for them raises rather than guessing.
    """
    if side.items is not None:
        return side.items
    ref = side.ref
    kind = ref_kind(ref.set)
    if kind == "bundled":
        if ref.category is not None:
            raise ConceptError(f"bundled set {ref.set!r} has no categories", code="unresolvable")
        return load_set(ref.set).items
    where = "the evaluation registry" if kind == "evaluation" else "no registry yet"
    raise ConceptError(
        f"set {ref.set!r} is held by {where}; resolve it through the evaluation harness",
        code="external_set",
    )


def concept_warnings(concept: Concept) -> list[ConceptWarning]:
    """Check the 8/32 rule with bundled references resolved; external ones stay unresolved."""
    counts = {}
    for side_name in ("positive", "negative"):
        ref = concept.side(side_name).ref
        if ref is not None and ref_kind(ref.set) == "bundled":
            counts[side_name] = len(resolve_side(concept.side(side_name)))
    return check_counts(concept, counts)
