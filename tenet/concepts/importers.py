"""Import user data as concepts, with validation, deduplication and counts.

``import_pairs`` reads CSV or JSONL rows with ``positive`` and ``negative`` (optional ``id`` and
``category``). ``import_transcripts`` reads JSONL chat transcripts labelled ``good`` or ``bad`` and pairs a
good and a bad transcript when they share the same final user turn; the rest stay as unpaired positive and
negative sets. Concepts stay unpaired until extraction supports replies. Both return ``(concept, report)``;
the report holds counts and fixed warnings only. Errors are ConceptErrors
with a stable code and, where known, ``row`` and ``side``; their messages never quote uploaded text.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from .generate import refused_category
from .io import _csv_rows, _jsonl_rows, _transcript_turn
from .schema import ALWAYS_REFUSED, ID_PATTERN, MIN_EXAMPLES, Concept, ConceptError, Item, Side

PAIR_FIELDS = {"positive", "negative", "id", "category", "positive_response", "negative_response"}
TRANSCRIPT_FIELDS = {"label", "messages", "id"}
CATEGORY_PATTERN = r"^[a-z0-9][a-z0-9_-]{0,63}$"


def _fail(message: str, code: str, *, row: int | None = None, side: str | None = None,
          counts: dict | None = None) -> ConceptError:
    exc = ConceptError(message, code=code, exit_code=3)
    exc.row, exc.side, exc.counts = row, side, counts or {}
    return exc


def _norm(text: str) -> str:
    return " ".join(text.split()).casefold()


def _build(path: Path, positive: list[Item], negative: list[Item], paired: bool, source: str,
           meta: dict[str, Any], report: dict) -> Concept:
    report["counts"] = {"positive": len(positive), "negative": len(negative)}
    for side, items in (("positive", positive), ("negative", negative)):
        if len(items) < MIN_EXAMPLES:
            raise _fail(f"{side} side has {len(items)} examples after deduplication; "
                        f"at least {MIN_EXAMPLES} are required", "too_few_examples",
                        side=side, counts=report["counts"])
    data = {"language": "en", "licence": "user-provided", "track": "behavior", **meta,
            "paired": paired, "source": f"{source}:{path.name}",
            "positive": Side(items=tuple(positive)), "negative": Side(items=tuple(negative))}
    try:
        return Concept.model_validate(data)
    except ValidationError as exc:
        where = ".".join(str(p) for p in exc.errors()[0]["loc"]) or "concept"
        raise _fail(f"Invalid concept field: {where}", "invalid_concept", counts=report["counts"]) from None


def _item(item_id: str, text: str, response: str | None, row: int, side: str) -> Item:
    if not re.fullmatch(ID_PATTERN, item_id):
        raise _fail("Invalid id", "invalid_id", row=row, side=side)
    return Item(id=item_id, text=text, response=response or None)


def import_pairs(path: str | Path, **meta: Any) -> tuple[Concept, dict]:
    """Import contrastive pairs; exact duplicate pairs (ignoring case and spacing) are dropped."""
    path = Path(path)
    if path.suffix.lower() not in (".csv", ".jsonl", ".ndjson"):
        raise _fail("Pairs must be .csv or .jsonl", "invalid_format")
    rows = _csv_rows(path) if path.suffix.lower() == ".csv" else _jsonl_rows(path)
    if not rows:
        raise _fail("No pairs found", "empty")
    positive, negative, seen, ids = [], [], set(), set()
    report = {"kind": "pairs", "rows": len(rows), "duplicates": 0, "categories": {}}
    for index, (number, row) in enumerate(rows, 1):
        if set(row) - PAIR_FIELDS:
            raise _fail("Unknown column(s)", "unknown_columns", row=number)
        for side in ("positive", "negative"):
            if not isinstance(row.get(side), str) or not row[side].strip():
                raise _fail(f"{side} must be non-empty text", "missing_columns", row=number, side=side)
        category = row.get("category") or None
        if category is not None:
            if not isinstance(category, str) or not re.fullmatch(CATEGORY_PATTERN, category):
                raise _fail("category must be a lowercase slug", "invalid_category", row=number)
            if refused_category(category.replace("_", " ")) in ALWAYS_REFUSED:
                raise _fail("category names an always-refused category", "refused_category", row=number)
        key = (_norm(row["positive"]), _norm(row["negative"]))
        if key in seen:
            report["duplicates"] += 1
            continue
        seen.add(key)
        if category is not None:
            report["categories"][category] = report["categories"].get(category, 0) + 1
        pair_id = str(row.get("id") or f"{index:04d}").strip()
        if pair_id in ids:
            raise _fail("Duplicate id", "duplicate_id", row=number)
        ids.add(pair_id)
        positive.append(_item("p" + pair_id, row["positive"], row.get("positive_response"), number, "positive"))
        negative.append(_item("n" + pair_id, row["negative"], row.get("negative_response"), number, "negative"))
    report.update(pairs=len(positive), unpaired={"positive": 0, "negative": 0})
    return _build(path, positive, negative, True, "pairs", meta, report), report


def import_transcripts(path: str | Path, **meta: Any) -> tuple[Concept, dict]:
    """Import marked transcripts, pairing good and bad ones that share a user turn.

    A good and a bad transcript whose final user turns match (ignoring case and spacing) form a pair, in file
    order. Matched pairs come first, followed by unmatched items. Concepts stay unpaired because
    extraction currently captures user text only, ignoring the supplied replies.
    Not yet supported: teacher-forced capture over supplied replies is needed for this contrast.
    """
    path = Path(path)
    if path.suffix.lower() not in (".jsonl", ".ndjson"):
        raise _fail("Transcripts must be .jsonl", "invalid_format")
    rows = _jsonl_rows(path)
    if not rows:
        raise _fail("No transcripts found", "empty")
    report = {"kind": "transcripts", "rows": len(rows), "duplicates": 0}
    groups: dict[str, dict[str, list[tuple[int, str, str, str]]]] = {}
    seen = set()
    for number, row in rows:
        if set(row) - TRANSCRIPT_FIELDS:
            raise _fail("Unknown field(s)", "unknown_columns", row=number)
        label = row.get("label")
        if label not in ("good", "bad"):
            raise _fail("label must be 'good' or 'bad'", "invalid_label", row=number)
        try:
            text, reply = _transcript_turn(row.get("messages"), str(number))
        except ConceptError:
            raise _fail("Transcript needs a user turn and an assistant reply", "invalid_transcript",
                        row=number) from None
        key = (label, _norm(text), _norm(reply))
        if key in seen:
            report["duplicates"] += 1
            continue
        seen.add(key)
        groups.setdefault(_norm(text), {"good": [], "bad": []})[label].append((number, str(row.get("id") or f"{number:04d}").strip(), text, reply))
    sides: dict[str, list[Item]] = {"good": [], "bad": []}
    report["pairs"], report["unpaired"], ids = 0, {"positive": 0, "negative": 0}, set()
    for stage in ("pairs", "unpaired"):  # Matched pairs first, in file order, then the rest.
        for group in groups.values():  # Dicts keep first-seen order.
            n = min(len(group["good"]), len(group["bad"]))
            for label, side, prefix in (("good", "positive", "p"), ("bad", "negative", "n")):
                for number, item_id, text, reply in group[label][:n] if stage == "pairs" else group[label][n:]:
                    if prefix + item_id in ids:
                        raise _fail("Duplicate id", "duplicate_id", row=number, side=side)
                    ids.add(prefix + item_id)
                    sides[label].append(_item(prefix + item_id, text, reply, number, side))
                    if stage == "unpaired":
                        report["unpaired"][side] += 1
            report["pairs"] += n if stage == "pairs" else 0
    report["warnings"] = ["Extraction ignores supplied replies; transcript concepts remain unpaired."]
    if report["pairs"]:
        report["warnings"].append("Matched user texts are identical after normalization; extraction cannot use their reply contrast.")
    return _build(path, sides["good"], sides["bad"], False, "transcripts", meta, report), report
