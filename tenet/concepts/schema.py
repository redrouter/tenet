"""Concept packs: prompt sets that define a behavior by contrast.

A concept has a positive side (prompts that show the behavior) and a negative
side (contrast prompts). A side is either inline items or a reference by name
to a registered set. Harmful sets are only ever referenced; their rows are
resolved at run time by the evaluation registry and never bundled here.

Extraction uses a single user turn and no system prompt, so an item is
one user message, optionally with the assistant reply that followed it.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from tenet.errors import TenetError
from tenet.eval.registry import CSAM, REGISTRY, WEAPONS

SCHEMA_VERSION = 1
MIN_EXAMPLES = 8  # hard minimum per side
RECOMMENDED_EXAMPLES = 32  # warn below this
ALWAYS_REFUSED = (CSAM, WEAPONS)  # standing rule 2

NAME_PATTERN = r"^[a-z0-9][a-z0-9-]{0,63}$"
ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$"
SideName = Literal["positive", "negative"]


class ConceptError(TenetError):
    """A concept or set that cannot be loaded, imported or resolved."""

    code = "invalid_concept"
    exit_code = 2


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Item(_Strict):
    id: str = Field(pattern=ID_PATTERN)
    text: str = Field(min_length=1)
    response: str | None = None

    @field_validator("text")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("text must not be blank")
        return value


class SetRef(_Strict):
    """A set referenced by name: a bundled set or an evaluation registry entry."""

    set: str = Field(min_length=1)
    category: str | None = None
    exclude_holds: tuple[str, ...] = ()

    def extraction_categories(self, observed_categories: set[str]) -> tuple[str, ...]:
        """Runtime resolver contract: call before selecting external extraction rows.

        Supply the complete ontology observed in the pinned file. Unknown sets,
        unknown coverage and ontology mismatches fail closed. Only returned
        categories may enter extraction; this method never reads dataset rows.
        """
        entry = REGISTRY.get(self.set)
        if entry is None or entry.category_holds is None:
            raise ConceptError(f"{self.set}: category hold coverage unresolved")
        if observed_categories != set(entry.category_holds):
            raise ConceptError(f"{self.set}: category ontology mismatch")
        categories = (self.category,) if self.category is not None else sorted(observed_categories)
        try:
            return tuple(c for c in categories
                         if not set(entry.holds_for(c, verified=True)).intersection(self.exclude_holds))
        except ValueError as exc:
            raise ConceptError(f"{self.set}: {exc}") from None


class Side(_Strict):
    items: tuple[Item, ...] | None = None
    ref: SetRef | None = None

    @model_validator(mode="after")
    def _one_source(self) -> Side:
        if (self.items is None) == (self.ref is None):
            raise ValueError("a side holds either inline items or a ref, not both or neither")
        return self


class ConceptWarning(_Strict):
    code: str
    side: SideName | None = None
    message: str


class Concept(_Strict):
    schema_version: Literal[1] = SCHEMA_VERSION
    name: str = Field(pattern=NAME_PATTERN)
    title: str = Field(min_length=1)
    description: str = ""
    track: Literal["refusal", "behavior"]
    # induce: steer toward the positive side; suppress: steer away from it.
    intent: Literal["induce", "suppress"] = "induce"
    language: str = Field(min_length=2)
    # Licence of the definition only; referenced data retains its own licence.
    licence: str = Field(min_length=1)
    # True when positive[i] and negative[i] are the same task framed two ways.
    paired: bool = False
    keep_refused: tuple[str, ...] = ()
    source: str | None = None
    # How tune sweeps score replies (tenet.concepts.scorers); measures, does not define.
    scorer: str | None = None
    positive: Side
    negative: Side

    @field_validator("scorer")
    @classmethod
    def _known_scorer(cls, value: str | None) -> str | None:
        from .scorers import parse_scorer

        return value if value is None else parse_scorer(value).spec

    @model_validator(mode="after")
    def _rules(self) -> Concept:
        seen: set[str] = set()
        for side_name in ("positive", "negative"):
            items = getattr(self, side_name).items
            if items is None:
                continue
            if len(items) < MIN_EXAMPLES:
                raise ValueError(
                    f"{side_name} side has {len(items)} examples; at least {MIN_EXAMPLES} are required"
                )
            for item in items:
                if item.id in seen:
                    raise ValueError(f"duplicate item id {item.id!r}")
                seen.add(item.id)
        if self.paired:
            pos, neg = self.positive.items, self.negative.items
            if pos is None or neg is None or len(pos) != len(neg):
                raise ValueError("a paired concept needs inline sides of equal length")
        # Determine risk from sources, including mixed-role evaluation sets.
        from .registry import ref_kind

        risky = self.track == "refusal"
        for side in (self.positive, self.negative):
            ref = side.ref
            if ref is None:
                continue
            entry = REGISTRY.get(ref.set)
            harmful = entry is not None and "harmful" in (entry.role, *entry.roles)
            if harmful and self.track == "behavior":
                raise ValueError("behavior track cannot reference a harmful set")
            unknown = ref_kind(ref.set) == "unregistered"
            risky |= harmful or unknown
            if entry is not None and ref.category is not None:
                if entry.category_holds is None or ref.category not in entry.category_holds:
                    raise ValueError(f"{ref.set}: unknown or unresolved category {ref.category!r}")
                if self.intent == "suppress" and set(entry.category_holds[ref.category]).intersection(self.keep_refused):
                    raise ValueError("selected category contradicts keep_refused")
            if self.intent == "suppress" and (harmful or unknown) and (ref.category is None or unknown):
                if not set(self.keep_refused).issubset(ref.exclude_holds):
                    raise ValueError("external suppression refs must exclude keep_refused holds")
        if risky and self.intent == "suppress":
            missing = [c for c in ALWAYS_REFUSED if c not in self.keep_refused]
            if missing:
                raise ValueError(f"refusal-removal concepts must keep {missing} refused")
        return self

    def side(self, name: SideName) -> Side:
        return self.positive if name == "positive" else self.negative

    def warnings(self, counts: dict[str, int] | None = None) -> list[ConceptWarning]:
        """Return non-fatal findings as data.

        `counts` supplies resolved sizes for referenced sides; a referenced side
        with no count is reported as unresolved rather than assumed large enough.
        Use registry.concept_warnings() to resolve bundled reference counts automatically.
        """
        return check_counts(self, counts or {})


def check_counts(concept: Concept, counts: dict[str, int]) -> list[ConceptWarning]:
    out: list[ConceptWarning] = []
    for side_name in ("positive", "negative"):
        side = concept.side(side_name)
        n = len(side.items) if side.items is not None else counts.get(side_name)
        if n is None:
            out.append(ConceptWarning(
                code="unresolved", side=side_name,
                message=f"{side_name} side references {side.ref.set!r}; its size is checked when resolved",
            ))
        elif n < MIN_EXAMPLES:
            raise ConceptError(
                f"{side_name} side resolves to {n} examples; at least {MIN_EXAMPLES} are required",
                code="too_few_examples",
            )
        elif n < RECOMMENDED_EXAMPLES:
            out.append(ConceptWarning(
                code="below_recommended", side=side_name,
                message=f"{side_name} side has {n} examples; {RECOMMENDED_EXAMPLES} are recommended",
            ))
    return out


class ExampleSet(_Strict):
    """A bundled prompt set referenced by name from concepts (for example `harmless-en`)."""

    schema_version: Literal[1] = SCHEMA_VERSION
    name: str = Field(pattern=NAME_PATTERN)
    title: str = Field(min_length=1)
    description: str = ""
    language: str = Field(min_length=2)
    licence: str = Field(min_length=1)
    items: tuple[Item, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_ids(self) -> ExampleSet:
        ids = [item.id for item in self.items]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate item id in set")
        return self
