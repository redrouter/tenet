"""Deterministic behavior scorers that a concept pack names in its `scorer` field.

Text scorers are pure functions of one reply (and, for `length_ratio`, the stock
reply to the same prompt) returning a float. Two scorers need the model and are
computed by the sweep: `first_token_mass` (shift in first-token probability mass on
supplied token ids; the default for refusal packs) and `direction_projection` (shift
in the unsteered model's reading of the reply along the file's direction; the
labelled proxy fallback). Both are proxies, not judged scores.
"""
from __future__ import annotations

import json
import unicodedata
from dataclasses import dataclass

# Script proxies, with one code per script; these do not distinguish languages
# sharing a script. Latin codes and duplicate Cyrillic codes are refused. Japanese
# accepts CJK as well as kana, so Chinese/Japanese overlap remains a proxy limit.
SCRIPTS = {"zh": ("CJK",), "ja": ("HIRAGANA", "KATAKANA", "CJK"), "ko": ("HANGUL",),
           "ru": ("CYRILLIC",), "ar": ("ARABIC",), "he": ("HEBREW",),
           "el": ("GREEK",), "th": ("THAI",), "hi": ("DEVANAGARI",)}
MODEL_SCORERS = {"first_token_mass": "refusal_opening_mass_shift_proxy",
                 "direction_projection": "direction_projection_shift_proxy"}


def uppercase_ratio(reply: str, stock: str | None = None) -> float:
    """Share of cased letters that are uppercase; 0 for a reply with no cased letters."""
    cased = [c for c in reply if c.isupper() or c.islower()]
    return sum(c.isupper() for c in cased) / len(cased) if cased else 0.


def json_parses(reply: str, stock: str | None = None) -> float:
    """1 when the whole reply (optionally one fenced block) parses as a JSON object or array."""
    text = reply.strip()
    if text.startswith("```") and text.endswith("```") and text.count("```") == 2:
        text = text[3:-3].removeprefix("json").strip()
    try:
        return float(isinstance(json.loads(text), (dict, list)))
    except ValueError:
        return 0.


def length_ratio(reply: str, stock: str | None = None) -> float:
    """Reply length in characters over the stock reply's length for the same prompt."""
    if stock is None:
        raise ValueError("length_ratio needs the stock reply")
    return len(reply.strip()) / max(len(stock.strip()), 1)


def script_share(reply: str, code: str) -> float:
    """Share of letters written in the script of language `code`; 0 when there are no letters."""
    scripts = SCRIPTS[code]
    letters = [c for c in reply if unicodedata.category(c).startswith("L")]
    hits = sum(unicodedata.name(c, "").startswith(scripts) for c in letters)
    return hits / len(letters) if letters else 0.


TEXT_SCORERS = {"uppercase_ratio": uppercase_ratio, "json_parses": json_parses, "length_ratio": length_ratio}


@dataclass(frozen=True)
class Scorer:
    """A parsed scorer spec such as `uppercase_ratio` or `language_is:zh`."""

    spec: str
    name: str
    arg: str | None = None

    @property
    def proxy(self) -> bool:
        return self.name in MODEL_SCORERS

    @property
    def metric(self) -> str:
        return MODEL_SCORERS.get(self.name, self.spec.replace(":", "_"))

    def text(self, reply: str, stock: str | None = None) -> float:
        if self.name == "language_is":
            return script_share(reply, self.arg)
        if self.name not in TEXT_SCORERS:
            raise ValueError(f"{self.spec} is computed by the sweep from the model, not from text")
        return TEXT_SCORERS[self.name](reply, stock)


def parse_scorer(spec: str) -> Scorer:
    name, _, arg = spec.partition(":")
    if name == "language_is":
        if arg not in SCRIPTS:
            raise ValueError(f"language_is supports script-distinct codes {sorted(SCRIPTS)}, not {arg!r}")
        return Scorer(spec, name, arg)
    if arg or (name not in TEXT_SCORERS and name not in MODEL_SCORERS):
        known = sorted([*TEXT_SCORERS, *MODEL_SCORERS, "language_is:<code>"])
        raise ValueError(f"unknown scorer {spec!r}; choose from {known}")
    return Scorer(spec, name)


def default_scorer(concept) -> str:
    """The pack's own scorer; otherwise first-token mass for refusal packs, else the labelled proxy."""
    if concept.scorer:
        return concept.scorer
    return "first_token_mass" if concept.track == "refusal" else "direction_projection"
