"""Strict, round-trippable names: base+registered-name@multiplier+name."""

import math
import re
from dataclasses import dataclass

_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*\Z")
_NUMBER = re.compile(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:e-?[0-9]+)?\Z")


def name(value: str) -> str:
    if not _NAME.fullmatch(value):
        raise ValueError("names must contain only letters, digits, underscores, dots and hyphens")
    return value


@dataclass(frozen=True)
class Selection:
    file: str
    strength: float = 1.0

    def __post_init__(self):
        name(self.file)
        if not math.isfinite(self.strength):
            raise ValueError("strength must be finite")


def parse(value: str, *, max_files: int = 4) -> tuple[str, list[Selection]]:
    parts = value.split("+")
    base = name(parts[0])
    if len(parts) - 1 > max_files:
        raise ValueError(f"at most {max_files} selections are allowed")
    result = []
    for part in parts[1:]:
        fields = part.split("@")
        if len(fields) > 2 or (len(fields) == 2 and not _NUMBER.fullmatch(fields[1])):
            raise ValueError("expected name or name@finite-strength")
        result.append(Selection(fields[0], float(fields[1]) if len(fields) == 2 else 1.0))
    return base, result


def render(base: str, stack=()) -> str:
    return name(base) + "".join(
        "+" + name(s.file) + ("@" + repr(float(s.strength)).replace("e+", "e")
                              if s.strength != 1.0 else "") for s in stack
    )
