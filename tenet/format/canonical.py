"""RFC 8785 JSON Canonicalization Scheme (JCS), implemented from the RFC text."""

from __future__ import annotations

import json
import math
from typing import Any

from .errors import TenetFormatError


def _fail(message: str) -> TenetFormatError:
    return TenetFormatError("not_canonicalizable", message)

def format_number(value: float | int) -> str:
    """Serialize a number as ECMAScript `Number.prototype.toString` does (RFC 8785 section 3.2.2.3)."""
    if isinstance(value, int):
        if abs(value) > 2**53:
            raise _fail(f"integer {value} is not exactly representable as an IEEE 754 double")
        value = float(value)
    if not math.isfinite(value):
        raise _fail("NaN and Infinity have no JSON representation")
    if value == 0:
        return "0"
    # repr() gives the shortest round-tripping digits, the same digit string ECMAScript picks.
    mantissa, _, exp = repr(abs(value)).partition("e")
    whole, _, frac = mantissa.partition(".")
    raw = whole + frac
    n = len(whole) + (int(exp) if exp else 0) - (len(raw) - len(raw.lstrip("0")))
    digits = raw.strip("0")  # abs(value) == 0.<digits> * 10**n
    k = len(digits)
    if k <= n <= 21:
        out = digits + "0" * (n - k)
    elif 0 < n <= 21:
        out = digits[:n] + "." + digits[n:]
    elif -6 < n <= 0:
        out = "0." + "0" * -n + digits
    else:
        out = (digits[0] + ("." + digits[1:] if k > 1 else "")) + f"e{'+' if n > 0 else '-'}{abs(n - 1)}"
    return ("-" if value < 0 else "") + out

def _emit(value: Any) -> str:
    if value is None or isinstance(value, bool):
        return json.dumps(value)
    if isinstance(value, int | float):
        return format_number(value)
    if isinstance(value, str):
        # Python's escaper matches JCS: \b \t \n \f \r \" \\ named, other controls as lowercase \u00xx.
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, list | tuple):
        return "[" + ",".join(map(_emit, value)) + "]"
    if isinstance(value, dict) and all(isinstance(k, str) for k in value):
        # Keys sort by UTF-16 code units; big-endian UTF-16 bytes compare in the same order.
        keys = sorted(value, key=lambda k: k.encode("utf-16-be", "surrogatepass"))
        return "{" + ",".join(_emit(k) + ":" + _emit(value[k]) for k in keys) + "}"
    raise _fail(f"{type(value).__name__} has no JSON representation")

def canonicalize(value: Any) -> bytes:
    """Return the RFC 8785 canonical UTF-8 encoding of a JSON-compatible value."""
    try:
        return _emit(value).encode("utf-8")
    except UnicodeEncodeError:
        raise _fail("strings must not contain lone surrogates") from None
