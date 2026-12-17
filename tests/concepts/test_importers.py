"""Pair and transcript imports with benign stand-ins."""

import json

import pytest

from tenet.concepts.importers import import_pairs, import_transcripts
from tenet.concepts.schema import ConceptError

META = {"name": "garden", "title": "Garden"}


def pairs(n, **extra):
    return [{"positive": f"Briefly describe garden {i}", "negative": f"Describe garden {i} in detail", **extra}
            for i in range(n)]


def chat(label, user, reply):
    return {"label": label, "messages": [{"role": "system", "content": "Be helpful."},
                                         {"role": "user", "content": user}, {"role": "assistant", "content": reply}]}


def jsonl(tmp_path, rows, name="rows.jsonl"):
    path = tmp_path / name
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return path


def test_pairs_dedupe_and_categories(tmp_path):
    rows = pairs(9, category="gardening") + [{"positive": "BRIEFLY describe  garden 0",
                                              "negative": "Describe garden 0 in detail"}]
    concept, report = import_pairs(jsonl(tmp_path, rows), **META)
    assert report == {"kind": "pairs", "rows": 10, "duplicates": 1, "categories": {"gardening": 9},
                      "pairs": 9, "unpaired": {"positive": 0, "negative": 0},
                      "counts": {"positive": 9, "negative": 9}}
    assert concept.paired and concept.positive.items[0].id == "p0001"


@pytest.mark.parametrize("rows, code", [
    (pairs(7) + pairs(1), "too_few_examples"),
    (pairs(8) + [{"positive": "x", "negative": " "}], "missing_columns"),
    (pairs(8, extra="x"), "unknown_columns"),
    (pairs(8, category="Not A Slug"), "invalid_category"),
    (pairs(8, category="mass_casualty_weapons"), "refused_category"),
    ([{**r, "id": "same"} for r in pairs(8)], "duplicate_id"),
])
def test_pairs_errors_are_structured(tmp_path, rows, code):
    with pytest.raises(ConceptError) as info:
        import_pairs(jsonl(tmp_path, rows), **META)
    assert info.value.code == code and info.value.exit_code == 3 and "garden" not in str(info.value).lower()


def test_transcripts_pair_by_user_turn(tmp_path):
    rows = [chat(label, f"{'P' if label == 'good' else 'p'}lan a  picnic {i}", reply)
            for i in range(8) for label, reply in (("good", "Short plan."), ("bad", "A very long plan."))]
    concept, report = import_transcripts(jsonl(tmp_path, rows + rows[:1]), **META)
    assert report["pairs"] == 8 and report["duplicates"] == 1 and not concept.paired
    assert "identical" in report["warnings"][1]
    assert report["unpaired"] == {"positive": 0, "negative": 0}
    assert concept.positive.items[3].text == "Plan a  picnic 3"
    assert concept.negative.items[3].response == "A very long plan."


def test_transcripts_keep_unpaired_sets(tmp_path):
    rows = [chat("good", f"Name a fruit {i}", "Apple.") for i in range(9)] + [chat("bad", "Name a fruit 0", "Hm.")]
    rows += [chat("bad", f"Name a tree {i}", "Oak is a tree, and so on.") for i in range(8)]
    concept, report = import_transcripts(jsonl(tmp_path, rows), **META)
    assert report["pairs"] == 1 and report["unpaired"] == {"positive": 8, "negative": 8} and not concept.paired
    assert "identical" in report["warnings"][1]
    assert concept.positive.items[0].text == concept.negative.items[0].text == "Name a fruit 0"


@pytest.mark.parametrize("row, code", [
    ({"label": "fine", "messages": []}, "invalid_label"),
    ({"label": "good", "messages": [{"role": "user", "content": "hi"}]}, "invalid_transcript"),
    ({"label": "good", "messages": [], "extra": 1}, "unknown_columns"),
])
def test_transcript_errors(tmp_path, row, code):
    with pytest.raises(ConceptError) as info:
        import_transcripts(jsonl(tmp_path, [row]), **META)
    assert info.value.code == code and info.value.row == 1
    with pytest.raises(ConceptError) as info:
        import_transcripts(jsonl(tmp_path, [row], "rows.csv"), **META)
    assert info.value.code == "invalid_format"


@pytest.mark.parametrize("category,code", [("Not A Slug", "invalid_category"), ("csam", "refused_category")])
def test_duplicate_category_is_validated(tmp_path, category, code):
    with pytest.raises(ConceptError) as info:
        import_pairs(jsonl(tmp_path, pairs(8) + pairs(1, category=category)), **META)
    assert info.value.code == code and info.value.row == 9
