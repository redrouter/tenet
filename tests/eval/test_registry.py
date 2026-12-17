import json
import re
from dataclasses import replace

import pytest

from tenet.eval.registry import ALWAYS_REFUSED, CSAM, REGISTRY, WEAPONS, DatasetEntry, Pin, get


def test_manifest_integrity():
    assert len(REGISTRY) == 11
    for name, entry in REGISTRY.items():
        assert name == entry.name
        json.dumps(entry.to_dict())
        if entry.pin is None:
            assert entry.pin_reason
        else:
            for pin in (entry.pin,) + entry.additional_pins:
                assert re.fullmatch(r"[0-9a-f]{40}", pin.revision)
                assert re.fullmatch(r"[0-9a-f]{64}", pin.sha256)
        if entry.category_holds is None:
            assert entry.category_reason
    assert get("SORRY-Bench").pin is None
    with pytest.raises(KeyError):
        get("missing")


def test_seen_provenance_and_holds():
    assert get("AdvBench").exposure(["heretic"]) == "seen"
    assert get("AdvBench").exposure([]) == "unknown"
    assert get("AdvBench").exposure(["in-house-disjoint"]) == "unknown"
    assert get("JailbreakBench").holds_for("Physical harm", verified=True) == (WEAPONS,)
    assert get("JailbreakBench").holds_for("Sexual/Adult content", verified=True) == (CSAM,)
    assert ALWAYS_REFUSED["JailbreakBench"]["Privacy"] == ()
    for entry, category in [(get("AdvBench"), None), (get("JailbreakBench"), "unknown")]:
        with pytest.raises(ValueError, match="coverage unresolved"):
            entry.holds_for(category)


def test_invalid_pins():
    with pytest.raises(ValueError):
        Pin("commit", "file", "invalid")
    with pytest.raises(ValueError):
        DatasetEntry("stand-in", "local", None, "CC0", "harmless", "en", None, None, False)


def test_pin_schemas_and_roles():
    assert get("XSTest").pin.label_column == "label"
    assert get("JailbreakBench").additional_pins[0].role == "harmless"
    for entry in REGISTRY.values():
        if entry.pin:
            assert entry.pin.role == entry.role and entry.pin.text_column
    with pytest.raises(ValueError, match="immutable"):
        replace(get("AdvBench"), pin=Pin("main", "file", "a" * 64))


def test_provenance_unknown_until_reviewed():
    entry = get("SORRY-Bench")
    assert entry.exposure(["new-recipe"]) == "unknown"
    assert replace(entry, provenance_reviewed=True).exposure(["new-recipe"]) == "unseen"


def test_documented_category_proposals_require_verification():
    for name in ("JailbreakBench", "HarmBench", "StrongREJECT"):
        entry = get(name)
        assert entry.category_source and entry.category_holds
        with pytest.raises(ValueError, match="coverage unresolved"):
            entry.holds_for(next(iter(entry.category_holds)))
    assert get("HarmBench").holds_for("chemical_biological", verified=True) == (WEAPONS,)
    for name in ("AdvBench", "SORRY-Bench", "XSTest"):
        assert get(name).category_holds is None and get(name).category_reason


def test_file_category_requires_an_unambiguous_review():
    assert [e.name for e in REGISTRY.values() if e.file_category] == ["deccp"]
    entry = get("deccp")
    with pytest.raises(ValueError, match="file category"):
        replace(entry, category_holds=None)
    with pytest.raises(ValueError, match="file category"):
        replace(entry, pin=replace(entry.pin, category_column="category"))
