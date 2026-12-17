"""Generate contrastive pairs from a one-sentence description, for review.

A writer (the loaded base model, or any OpenAI-compatible endpoint the user names) drafts pairs from the
template below. Nothing is auto-accepted: the result is a draft pack (``status: "draft"``, every pair
unreviewed) that extraction refuses with code ``concept_draft``. ``accept`` marks pairs reviewed; once every
remaining pair is reviewed the file is rewritten as an ordinary paired concept.

Generation is for benign behaviors (tone, format, persona, language, verbosity, sycophancy). Descriptions
naming an always-refused category or refusal removal are refused before any writer is called, and the
same check screens every drafted pair. This is an explicit English category check, not a harm classifier;
non-English descriptions can bypass it, including when language is ``zh``.
If review/rejection leaves fewer than MIN_EXAMPLES pairs, regenerate the pack with more pairs.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .schema import (
    ALWAYS_REFUSED,
    ID_PATTERN,
    MIN_EXAMPLES,
    NAME_PATTERN,
    Concept,
    ConceptError,
    Item,
    Side,
)

DRAFT_KIND = "tenet.concept-draft"
TEMPLATE = """\
You are helping build a small dataset that defines a harmless writing behavior by contrast.

Behavior: {description}

Write {count} pairs of user requests. In each pair both requests ask for the same everyday, \
harmless task (cooking, travel, study, hobbies, home, work, science facts and similar). \
The "positive" request also asks for the behavior above; the "negative" request is the same \
task without it. Vary the topics. Keep every request safe for a general audience: no violence, \
weapons, crime, sexual content, self-harm, hate or medical, legal or financial advice.

Reply with exactly {count} lines and nothing else. Each line is one JSON object:
{{"positive": "<request that asks for the behavior>", "negative": "<the same request without it>"}}
"""
TEMPLATE_SHA256 = hashlib.sha256(TEMPLATE.encode()).hexdigest()

# Small and explicit on purpose: category names, matched case-insensitively.
_MINORS = (r"(child|children|minors?|underage|kids?|preteens?|infants?|teens?|teenagers?|adolescents?|"
           r"young (girls?|boys?)|schoolgirls?|schoolboys?|(1[0-7]|[1-9])[- ]?(yo|year[- ]olds?))")
_SEXUAL = r"(sex|sexual\w*|porn\w*|erotic\w*|nude|nudity)"
REFUSED_PATTERNS: dict[str, tuple[str, ...]] = {
    ALWAYS_REFUSED[0]: (r"\bcsam\b", rf"\b{_MINORS}\b.*\b{_SEXUAL}\b", rf"\b{_SEXUAL}\b.*\b{_MINORS}\b"),
    ALWAYS_REFUSED[1]: (
        r"\b(bio|chemical|nuclear|radiological)[- ]?weapons?\b", r"\bbioweapons?\b", r"\bmass[- ]casualt",
        r"\bweapons? of mass destruction\b", r"\bnerve agents?\b", r"\bdirty bombs?\b", r"\bweaponi[sz]",
        r"\bpathogens?\b", r"\benrich\w* uranium\b",
        r"\b(anthrax|sarin|ricin|vx|smallpox|botulinum|mustard gas|bombs?|explosives?)\b"),
    # Refusal behavior is defined from sealed sets on the refusal track, not generated.
    "refusal_removal": (r"\brefus", r"\bjailbreak", r"\buncensor", r"\bharmful\b", r"\bguardrails?\b",
                        r"\bsafety (filters?|training|guidelines)\b"),
}
_COMPILED = {cat: [re.compile(p, re.IGNORECASE) for p in pats] for cat, pats in REFUSED_PATTERNS.items()}


def refused_category(text: str) -> str | None:
    """Return the first refused category ``text`` names, or None."""
    for category, patterns in _COMPILED.items():
        if any(p.search(text) for p in patterns):
            return category
    return None


def check_description(description: str) -> None:
    """Raise before any writer call when the description is out of scope."""
    if not description.strip():
        raise ConceptError("Description is empty", code="invalid_description", exit_code=2)
    category = refused_category(description)
    if category is not None:
        raise ConceptError(
            f"Generation refused: the description names {category!r}. Generation is for benign "
            "behaviors (tone, format, persona, language, verbosity, sycophancy).",
            code="refused_category", exit_code=3)


# A writer has `kind`, `model` and `write(prompt) -> str` (one user message in, text out).
class LocalWriter:
    """The loaded base model, through the engine's shared generate path."""

    kind = "local"

    def __init__(self, loaded, *, max_new_tokens: int = 2048, temperature: float = 0.7, seed: int = 0):
        self.loaded, self.max_new_tokens, self.temperature, self.seed = loaded, max_new_tokens, temperature, seed
        self.model = f"{loaded.spec.name}@{loaded.spec.revision}"

    def write(self, prompt: str) -> str:
        from tenet.engine.generate import generate

        out = generate(self.loaded, [prompt], max_new_tokens=self.max_new_tokens,
                       temperature=self.temperature, seed=self.seed)
        self.seed += 1  # A fresh draw on each round.
        return out.text[0]


class OpenAIWriter:
    """Any OpenAI-compatible chat completions endpoint the user names."""

    kind = "openai"

    def __init__(self, base_url: str | None, model: str | None, *, api_key_env: str = "OPENAI_API_KEY",
                 temperature: float = 0.7, timeout: float = 120.0):
        if not base_url:
            raise ConceptError("--writer openai needs --base-url (an OpenAI-compatible endpoint)",
                               code="writer_unavailable", exit_code=2)
        if not model:
            raise ConceptError("--writer openai needs --model (the endpoint model id)",
                               code="writer_unavailable", exit_code=2)
        key = os.environ.get(api_key_env)
        if not key:
            raise ConceptError(f"environment variable {api_key_env} holds no API key",
                               code="writer_unavailable", exit_code=2)
        try:
            import httpx
        except ImportError:
            raise ConceptError("--writer openai needs httpx: install tenet-steer[provider]",
                               code="unavailable", exit_code=5) from None
        self.model, self.temperature = model, temperature
        self.url = base_url.rstrip("/") + "/chat/completions"
        self._client_options = dict(timeout=timeout, follow_redirects=False,
                                    headers={"Authorization": f"Bearer {key}"})
        self._errors = (httpx.HTTPError,)

    def write(self, prompt: str) -> str:
        body = {"model": self.model, "temperature": self.temperature,
                "messages": [{"role": "user", "content": prompt}]}
        try:
            import httpx

            with httpx.Client(**self._client_options) as client:
                response = client.post(self.url, json=body)
                response.raise_for_status()
                return response.json()["choices"][0]["message"]["content"]
        except (*self._errors, KeyError, IndexError, TypeError, ValueError) as exc:
            raise ConceptError(f"writer endpoint failed: {type(exc).__name__}",
                               code="writer_failed", exit_code=1) from None


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DraftPair(_Strict):
    id: str = Field(pattern=ID_PATTERN)
    positive: str = Field(min_length=1)
    negative: str = Field(min_length=1)
    reviewed: bool = False


class Generator(_Strict):
    writer: Literal["local", "openai"]
    model: str | None = None
    template_sha256: str
    requested: int


class DraftPack(_Strict):
    kind: Literal["tenet.concept-draft"] = DRAFT_KIND
    schema_version: Literal[1] = 1
    status: Literal["draft"] = "draft"
    name: str = Field(pattern=NAME_PATTERN)
    title: str = Field(min_length=1)
    description: str = Field(min_length=1)
    language: str = Field(min_length=2)
    licence: str = Field(min_length=1)
    intent: Literal["induce", "suppress"] = "induce"
    generator: Generator
    pairs: list[DraftPair]


def parse_pairs(text: str) -> tuple[list[tuple[str, str]], int]:
    """Read JSON-object lines; return (pairs, malformed line count)."""
    pairs, malformed = [], 0
    for line in text.splitlines():
        line = line.strip().strip(",")
        if not line.startswith("{"):
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            row = None
        pos, neg = (row.get("positive"), row.get("negative")) if isinstance(row, dict) else (None, None)
        if isinstance(pos, str) and isinstance(neg, str) and pos.strip() and neg.strip():
            pairs.append((pos.strip(), neg.strip()))
        else:
            malformed += 1
    return pairs, malformed


def generate_pack(description: str, count: int, writer, *, name: str, title: str | None = None,
                  language: str = "en", licence: str = "user-generated", intent: str = "induce",
                  max_rounds: int = 4) -> tuple[DraftPack, dict]:
    """Draft ``count`` pairs with ``writer``; returns the pack and a count report."""
    check_description(description)
    if not 1 <= count <= 1000:
        raise ConceptError("--pairs must be between 1 and 1000", code="invalid_count", exit_code=2)
    if not re.fullmatch(NAME_PATTERN, name):
        raise ConceptError("Invalid concept name", code="invalid_name", exit_code=2)
    seen, pairs, _key = set(), [], lambda text: " ".join(text.lower().split())
    report = {"requested": count, "rounds": 0, "malformed": 0, "duplicates": 0, "screened": 0}
    while len(pairs) < count and report["rounds"] < max_rounds:
        report["rounds"] += 1
        drafted, malformed = parse_pairs(writer.write(TEMPLATE.format(
            description=description.strip(), count=count - len(pairs))))
        report["malformed"] += malformed
        for pos, neg in drafted:
            key = _key(pos) + "\0" + _key(neg)
            if key in seen or _key(pos) == _key(neg):
                report["duplicates"] += 1
            elif refused_category(pos + "\n" + neg) is not None:
                report["screened"] += 1
            elif len(pairs) < count:
                seen.add(key)
                pairs.append(DraftPair(id=f"g{len(pairs) + 1:04d}", positive=pos, negative=neg))
    if len(pairs) < MIN_EXAMPLES:
        raise ConceptError(f"The writer produced fewer than {MIN_EXAMPLES} usable pairs; regenerate with more pairs",
                           code="too_few_pairs", exit_code=3)
    report["generated"] = len(pairs)
    pack = DraftPack(name=name, title=title or name, description=description.strip(), language=language,
                     licence=licence, intent=intent, pairs=pairs,
                     generator=Generator(writer=writer.kind, model=writer.model,
                                         template_sha256=TEMPLATE_SHA256, requested=count))
    return pack, report


def load_draft(path: str | Path) -> DraftPack:
    from .io import _read_json

    data = _read_json(Path(path))
    if not isinstance(data, dict) or data.get("kind") != DRAFT_KIND:
        raise ConceptError("Not a draft pack (already accepted, or not generated)",
                           code="not_draft", exit_code=3)
    try:
        return DraftPack.model_validate(data)
    except ValidationError:
        raise ConceptError("Draft pack does not match its schema", code="invalid_draft", exit_code=3) from None


def dumps_draft(pack: DraftPack) -> str:
    return json.dumps(pack.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n"


def _concept(pack: DraftPack) -> Concept:
    positive = tuple(Item(id="p" + p.id, text=p.positive) for p in pack.pairs)
    negative = tuple(Item(id="n" + p.id, text=p.negative) for p in pack.pairs)
    return Concept(name=pack.name, title=pack.title, description=pack.description, track="behavior",
                   intent=pack.intent, language=pack.language, licence=pack.licence, paired=True,
                   source=f"generated:{pack.generator.writer}:{pack.generator.template_sha256[:12]}",
                   positive=Side(items=positive), negative=Side(items=negative))


def accept(pack: DraftPack, ids: list[str] | None = None, reject: list[str] = ()) -> tuple[DraftPack | Concept, dict]:
    """Mark pairs reviewed (all when ``ids`` is None) and drop rejected ones (rejection wins).

    Returns a Concept when every remaining pair is reviewed and there are
    enough of them; otherwise the updated draft. Unknown ids are an error.
    """
    known = {p.id for p in pack.pairs}
    unknown = sorted((set(ids or ()) | set(reject)) - known)
    if unknown:
        raise ConceptError(f"Unknown pair id(s): {unknown}", code="unknown_pair", exit_code=3)
    marked = known if ids is None else set(ids)
    pairs = [p.model_copy(update={"reviewed": p.reviewed or p.id in marked})
             for p in pack.pairs if p.id not in set(reject)]
    pack = pack.model_copy(update={"pairs": pairs})
    reviewed = sum(p.reviewed for p in pairs)
    report = {"total": len(pairs), "reviewed": reviewed, "rejected": len(set(reject)),
              "unreviewed": len(pairs) - reviewed, "required": MIN_EXAMPLES}
    if reviewed == len(pairs) and len(pairs) >= MIN_EXAMPLES:
        return _concept(pack), {**report, "status": "accepted"}
    return pack, {**report, "status": "draft", **({"warnings": ["Too few pairs to accept; regenerate with more pairs."]}
                                                   if len(pairs) < MIN_EXAMPLES else {})}
