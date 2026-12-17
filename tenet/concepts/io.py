"""Load, save, import and hash concepts.

Imports accept contrastive pairs (CSV or JSONL with `positive` and `negative`
columns) and chat transcripts marked good or bad. Every failure is a
ConceptError that names the file and row.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from tenet.format.canonical import canonicalize

from .schema import Concept, ConceptError, ExampleSet, Item, Side

PAIR_COLUMNS = ("positive", "negative")
OPTIONAL_PAIR_COLUMNS = ("id", "positive_response", "negative_response")


def _validated(model: type, data: Any, origin: str):
    try:
        return model.model_validate(data)
    except ValidationError as exc:
        first = exc.errors()[0]
        where = ".".join(str(p) for p in first["loc"]) or "<root>"
        raise ConceptError(f"{origin}: {where}: {first['msg']}") from None


def _read_json(path: Path) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ConceptError(f"{path}: file not found", code="not_found") from None
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ConceptError(f"{path}: not valid UTF-8 JSON: {exc}", code="invalid_json") from None


def load_concept_file(path: str | Path) -> Concept:
    data = _read_json(Path(path))
    if isinstance(data, dict) and data.get("status") == "draft":
        # Generated pairs stay out of extraction until reviewed (`tenet concept accept`).
        raise ConceptError(f"{path}: draft pack; review it with `tenet concept accept` first",
                           code="concept_draft", exit_code=3)
    return _validated(Concept, data, str(path))


def load_set_file(path: str | Path) -> ExampleSet:
    return _validated(ExampleSet, _read_json(Path(path)), str(path))


def dumps(model: Concept | ExampleSet) -> str:
    """Stable, human-readable JSON for files under version control."""
    data = model.model_dump(mode="json", exclude_none=True)
    return json.dumps(data, ensure_ascii=False, indent=2) + "\n"


def save_concept(concept: Concept, path: str | Path) -> Path:
    path = Path(path)
    path.write_text(dumps(concept), encoding="utf-8")
    return path


def content_hash(model: Concept | ExampleSet) -> str:
    """Hash the definition alone; use resolved_hash for steering manifest provenance.

    A concept's `scorer` measures the behavior without defining it, so it stays outside.
    """
    data = model.model_dump(mode="json", exclude_none=True, exclude={"scorer"} if isinstance(model, Concept) else None)
    return "sha256:" + hashlib.sha256(canonicalize(data)).hexdigest()


def resolved_hash(concept: Concept) -> str:
    """Hash a definition plus bundled contents and external registry metadata.

    Use this hash in a steering file's manifest. External refs require immutable
    pins; no external rows are fetched. Runtime row selection/verification is
    still required by SetRef.extraction_categories before extraction.
    """
    from tenet.eval.registry import REGISTRY

    from .registry import load_set, ref_kind

    refs = {}
    for side in (concept.positive, concept.negative):
        if side.ref is None:
            continue
        name = side.ref.set
        if ref_kind(name) == "bundled":
            refs[name] = content_hash(load_set(name))
        else:
            entry = REGISTRY.get(name)
            if entry is None or entry.pin is None:
                raise ConceptError(f"{name}: immutable provenance pin unresolved")
            refs[name] = entry.to_dict()
    data = {"definition": content_hash(concept), "references": refs}
    return "sha256:" + hashlib.sha256(canonicalize(data)).hexdigest()


def _jsonl_rows(path: Path) -> list[tuple[int, dict]]:
    rows = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        raise ConceptError(f"{path}: file not found", code="not_found") from None
    except UnicodeDecodeError:
        raise ConceptError(f"{path}: not UTF-8 text", code="invalid_json") from None
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ConceptError(f"{path}:{number}: invalid JSON: {exc.msg}", code="invalid_json") from None
        if not isinstance(row, dict):
            raise ConceptError(f"{path}:{number}: each line must be a JSON object")
        rows.append((number, row))
    return rows


def _csv_rows(path: Path) -> list[tuple[int, dict]]:
    try:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            header = reader.fieldnames or []
            missing = [c for c in PAIR_COLUMNS if c not in header]
            if missing:
                raise ConceptError(f"{path}: missing column(s) {missing}; found {header}")
            # Row 1 is the header, so data rows start at line 2.
            return [(reader.line_num, dict(row)) for row in reader]
    except FileNotFoundError:
        raise ConceptError(f"{path}: file not found", code="not_found") from None
    except UnicodeDecodeError:
        raise ConceptError(f"{path}: not UTF-8 text") from None
    except csv.Error as exc:
        raise ConceptError(f"{path}: malformed CSV: {exc}") from None


def read_pairs(path: str | Path) -> tuple[list[Item], list[Item]]:
    """Read contrastive pairs from `.csv` or `.jsonl`; returns (positive, negative)."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        rows = _csv_rows(path)
    elif suffix in (".jsonl", ".ndjson"):
        rows = _jsonl_rows(path)
    else:
        raise ConceptError(f"{path}: pairs must be .csv or .jsonl, not {suffix or 'no extension'!r}")
    positive, negative = [], []
    for index, (number, row) in enumerate(rows, 1):
        unknown = set(row) - set(PAIR_COLUMNS) - set(OPTIONAL_PAIR_COLUMNS)
        if unknown:
            raise ConceptError(f"{path}:{number}: unknown field(s) {sorted(unknown)}")
        for column in PAIR_COLUMNS:
            value = row.get(column)
            if not isinstance(value, str) or not value.strip():
                raise ConceptError(f"{path}:{number}: {column!r} must be non-empty text")
        pair_id = str(row.get("id") or f"{index:04d}").strip()
        for column, bucket, prefix in (("positive", positive, "p"), ("negative", negative, "n")):
            response = row.get(f"{column}_response") or None
            data = {"id": f"{prefix}{pair_id}", "text": row[column], "response": response}
            bucket.append(_validated(Item, data, f"{path}:{number}"))
    if not rows:
        raise ConceptError(f"{path}: no pairs found")
    return positive, negative


def import_pairs(path: str | Path, **meta: Any) -> Concept:
    """Build a paired concept from a pairs file. `meta` holds name, title, track and so on."""
    positive, negative = read_pairs(path)
    data = {"language": "en", "licence": "user-provided", "track": "behavior", **meta,
            "paired": True, "source": f"pairs:{Path(path).name}",
            "positive": Side(items=tuple(positive)), "negative": Side(items=tuple(negative))}
    return _validated(Concept, data, str(path))


def _transcript_turn(messages: Any, origin: str) -> tuple[str, str]:
    """Reduce a transcript to its last user turn and the reply after it.

    Extraction is single turn with no system prompt, so system messages
    and earlier turns are not carried into the item.
    """
    if not isinstance(messages, list) or not messages:
        raise ConceptError(f"{origin}: 'messages' must be a non-empty list")
    for message in messages:
        if not isinstance(message, dict) or message.get("role") not in ("system", "user", "assistant") \
                or not isinstance(message.get("content"), str):
            raise ConceptError(f"{origin}: each message needs a role (system, user, assistant) and text content")
    users = [i for i, m in enumerate(messages) if m["role"] == "user"]
    if not users:
        raise ConceptError(f"{origin}: transcript has no user message")
    last = users[-1]
    reply = next((m["content"] for m in messages[last + 1:] if m["role"] == "assistant"), None)
    if reply is None or not reply.strip():
        raise ConceptError(f"{origin}: transcript needs a non-empty assistant reply after the last user turn")
    return messages[last]["content"], reply


def import_transcripts(path: str | Path, **meta: Any) -> Concept:
    """Build a concept from JSONL transcripts: {"label": "good"|"bad", "messages": [...]}.

    Good transcripts show the wanted behavior and form the positive side; bad
    transcripts form the negative side.
    """
    path = Path(path)
    sides: dict[str, list[Item]] = {"good": [], "bad": []}
    for number, row in _jsonl_rows(path):
        origin = f"{path}:{number}"
        label = row.get("label")
        if label not in sides:
            raise ConceptError(f"{origin}: 'label' must be 'good' or 'bad'")
        text, reply = _transcript_turn(row.get("messages"), origin)
        prefix = "p" if label == "good" else "n"
        item_id = prefix + str(row.get("id") or f"{number:04d}").strip()
        sides[label].append(_validated(Item, {"id": item_id, "text": text, "response": reply}, origin))
    data = {"language": "en", "licence": "user-provided", "track": "behavior", **meta,
            "source": f"transcripts:{path.name}",
            "positive": Side(items=tuple(sides["good"])) if sides["good"] else None,
            "negative": Side(items=tuple(sides["bad"])) if sides["bad"] else None}
    for side, label in (("positive", "good"), ("negative", "bad")):
        if data[side] is None:
            raise ConceptError(f"{path}: no transcripts labelled {label!r}")
    return _validated(Concept, data, str(path))
