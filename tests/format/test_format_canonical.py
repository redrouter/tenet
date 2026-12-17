import struct

import pytest

from tenet.format import TenetFormatError, canonicalize
from tenet.format.canonical import format_number

# RFC 8785 Appendix B: IEEE 754 bit patterns and their canonical text
NUMBERS = [
    ("0000000000000000", "0"), ("8000000000000000", "0"), ("0000000000000001", "5e-324"),
    ("8000000000000001", "-5e-324"), ("7fefffffffffffff", "1.7976931348623157e+308"),
    ("ffefffffffffffff", "-1.7976931348623157e+308"), ("4340000000000000", "9007199254740992"),
    ("c340000000000000", "-9007199254740992"), ("4430000000000000", "295147905179352830000"),
    ("44b52d02c7e14af5", "9.999999999999997e+22"), ("44b52d02c7e14af6", "1e+23"),
    ("44b52d02c7e14af7", "1.0000000000000001e+23"), ("444b1ae4d6e2ef4e", "999999999999999700000"),
    ("444b1ae4d6e2ef4f", "999999999999999900000"), ("444b1ae4d6e2ef50", "1e+21"),
    ("3eb0c6f7a0b5ed8c", "9.999999999999997e-7"), ("3eb0c6f7a0b5ed8d", "0.000001"),
    ("41b3de4355555553", "333333333.3333332"), ("41b3de4355555554", "333333333.33333325"),
    ("41b3de4355555555", "333333333.3333333"), ("41b3de4355555556", "333333333.3333334"),
    ("41b3de4355555557", "333333333.33333343"), ("becbf647612f3696", "-0.0000033333333333333333"),
    ("43143ff3c1cb0959", "1424953923781206.2"),
]

@pytest.mark.parametrize(("bits", "text"), NUMBERS)
def test_rfc8785_numbers(bits, text):
    assert format_number(struct.unpack(">d", bytes.fromhex(bits))[0]) == text

@pytest.mark.parametrize("bad", ["7fffffffffffffff", "7ff0000000000000", 2**53 + 1, "\ud800"])
def test_unrepresentable_values_are_refused(bad):
    with pytest.raises(TenetFormatError):
        canonicalize(struct.unpack(">d", bytes.fromhex(bad))[0] if isinstance(bad, str) and len(bad) == 16 else bad)

def test_rfc8785_primitive_example():
    value = {"numbers": [333333333.33333329, 1e30, 4.50, 2e-3, 0.000000000000000000000000001],
             "string": "\u20ac$\u000f\u000aA'\u0042\u0022\u005c\\\"/", "literals": [None, True, False]}
    expected = '{"literals":[null,true,false],"numbers":[333333333.3333333,1e+30,4.5,0.002,1e-27],' \
               '"string":"\u20ac$\\u000f\\nA\'B\\"\\\\\\\\\\"/"}'
    assert canonicalize(value) == expected.encode("utf-8")
    assert canonicalize([2**53, -7, 0]) == b"[9007199254740992,-7,0]"  # integers up to 2**53 are exact

def test_rfc8785_key_sorting_uses_utf16_code_units():
    keys = ["\u20ac", "\r", "\ufb33", "1", "\U0001f600", "\u0080", "\u00f6"]
    out = canonicalize({k: i for i, k in enumerate(keys)}).decode("utf-8")
    assert out == '{"\\r":1,"1":3,"\u0080":5,"\u00f6":6,"\u20ac":0,"\U0001f600":4,"\ufb33":2}'
