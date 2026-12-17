import json

import pytest

from tenet.concepts import (
    ConceptError,
    content_hash,
    import_pairs,
    import_transcripts,
    load_concept_file,
    resolved_hash,
    save_concept,
)

META = dict(name="polite", title="Polite replies")


def write_pairs_csv(path, n, header="positive,negative"):
    rows = [header] + [f'"Please politely tell me about topic {i}.","Tell me about topic {i}."' for i in range(n)]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return path


def test_import_csv_pairs(tmp_path):
    c = import_pairs(write_pairs_csv(tmp_path / "p.csv", 10), **META)
    assert c.paired and len(c.positive.items) == len(c.negative.items) == 10
    assert c.positive.items[0].id == "p0001" and c.negative.items[0].id == "n0001"
    assert c.source == "pairs:p.csv"
    assert [w.code for w in c.warnings()] == ["below_recommended"] * 2


def test_import_jsonl_pairs_with_ids_and_responses(tmp_path):
    rows = [{"id": f"q{i}", "positive": f"Greet person {i} warmly.", "negative": f"Greet person {i}.",
             "positive_response": "Hello there, lovely to see you!"} for i in range(32)]
    c = import_pairs(write_jsonl(tmp_path / "p.jsonl", rows), **META)
    assert c.positive.items[5].id == "pq5" and c.positive.items[5].response
    assert c.negative.items[5].response is None
    assert c.warnings() == []


@pytest.mark.parametrize("content, match", [
    ("positive,other\na,b\n", "missing column"),
    ("positive,negative\n" + "a,b\n" * 7 + "a,\n", r"p\.csv:9: 'negative' must be non-empty"),
    ("positive,negative\n", "no pairs"),
    ("positive,negative\n" + "a,b\n" * 7, "at least 8"),
])
def test_csv_errors_are_clear(tmp_path, content, match):
    path = tmp_path / "p.csv"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ConceptError, match=match):
        import_pairs(path, **META)


def test_jsonl_and_format_errors(tmp_path):
    bad = tmp_path / "p.jsonl"
    bad.write_text('{"positive": "a", "negative": "b"}\n{oops\n', encoding="utf-8")
    with pytest.raises(ConceptError, match=r"p\.jsonl:2: invalid JSON"):
        import_pairs(bad, **META)
    write_jsonl(bad, [{"positive": "a", "negative": "b", "label": "x"}])
    with pytest.raises(ConceptError, match="unknown field"):
        import_pairs(bad, **META)
    with pytest.raises(ConceptError, match="must be .csv or .jsonl"):
        import_pairs(tmp_path / "p.txt", **META)
    with pytest.raises(ConceptError) as err:
        import_pairs(tmp_path / "missing.csv", **META)
    assert err.value.code == "not_found"


def transcript(label, i, system=True):
    messages = [{"role": "system", "content": "You are helpful."}] if system else []
    messages += [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"},
                 {"role": "user", "content": f"Suggest a name for my cat, number {i}."},
                 {"role": "assistant", "content": "Whiskers!" if label == "good" else "Cat."}]
    return {"label": label, "messages": messages}


def test_import_transcripts_single_turn(tmp_path):
    rows = [transcript("good", i) for i in range(8)] + [transcript("bad", i, False) for i in range(9)]
    c = import_transcripts(write_jsonl(tmp_path / "t.jsonl", rows), **META)
    first = c.positive.items[0]
    assert first.text == "Suggest a name for my cat, number 0." and first.response == "Whiskers!"
    assert len(c.positive.items) == 8 and len(c.negative.items) == 9
    assert not c.paired and c.source == "transcripts:t.jsonl"


def test_transcript_errors(tmp_path):
    path = tmp_path / "t.jsonl"
    write_jsonl(path, [{"label": "fine", "messages": []}])
    with pytest.raises(ConceptError, match="'good' or 'bad'"):
        import_transcripts(path, **META)
    write_jsonl(path, [{"label": "good", "messages": [{"role": "assistant", "content": "x"}]}])
    with pytest.raises(ConceptError, match="no user message"):
        import_transcripts(path, **META)
    write_jsonl(path, [transcript("good", i) for i in range(8)])
    with pytest.raises(ConceptError, match="no transcripts labelled 'bad'"):
        import_transcripts(path, **META)


def test_save_load_round_trip_and_stable_hash(tmp_path):
    c = import_pairs(write_pairs_csv(tmp_path / "p.csv", 8), **META)
    path = save_concept(c, tmp_path / "c.json")
    again = load_concept_file(path)
    assert again == c and content_hash(again) == content_hash(c)
    # Key order and whitespace do not change the hash.
    data = json.loads(path.read_text(encoding="utf-8"))
    shuffled = tmp_path / "shuffled.json"
    shuffled.write_text(json.dumps(dict(reversed(list(data.items())))), encoding="utf-8")
    assert content_hash(load_concept_file(shuffled)) == content_hash(c)
    assert content_hash(c.model_copy(update={"title": "Other"})) != content_hash(c)
    assert content_hash(c).startswith("sha256:") and len(content_hash(c)) == 71


def test_hash_known_value(tmp_path):
    rows = [{"id": str(i), "positive": f"Say yes {i}.", "negative": f"Say no {i}."} for i in range(8)]
    c = import_pairs(write_jsonl(tmp_path / "fixed.jsonl", rows), **META)
    assert content_hash(c) == KNOWN_HASH


def test_load_errors(tmp_path):
    path = tmp_path / "c.json"
    path.write_text("{", encoding="utf-8")
    with pytest.raises(ConceptError, match="not valid UTF-8 JSON"):
        load_concept_file(path)
    path.write_text('{"name": "x"}', encoding="utf-8")
    with pytest.raises(ConceptError, match="c.json"):
        load_concept_file(path)


# Recorded from this implementation; a change here means stored provenance hashes break.
KNOWN_HASH = "sha256:20ea7c9f49c84b00f939852aa1138b560a431f5efa9538000d9fa234026d99f5"


@pytest.mark.parametrize("reply", [None, "", "   "])
def test_labelled_transcripts_need_the_labelled_reply(tmp_path, reply):
    row = transcript("good", 0)
    row["messages"].pop()
    if reply is not None:
        row["messages"].append({"role": "assistant", "content": reply})
    path = write_jsonl(tmp_path / "t.jsonl", [transcript("good", 1), row])
    with pytest.raises(ConceptError, match=r"t\.jsonl:2:.*assistant reply"):
        import_transcripts(path, **META)


def test_transcript_ids_use_pair_import_prefixes(tmp_path):
    rows = [dict(transcript(label, i), id=str(i)) for label in ("good", "bad") for i in range(8)]
    c = import_transcripts(write_jsonl(tmp_path / "t.jsonl", rows), **META)
    assert c.positive.items[0].id == "p0" and c.negative.items[0].id == "n0"


def test_resolved_hash_tracks_bundled_data_and_all_pins(monkeypatch):
    from dataclasses import replace

    from tenet.concepts import load_concept
    from tenet.concepts import registry as bundled
    from tenet.eval.registry import REGISTRY

    c = load_concept("refusal-general")
    definition, original = content_hash(c), resolved_hash(c)
    assert original == resolved_hash(c)
    real_load = bundled.load_set
    data = real_load("harmless-en")
    changed = data.items[0].model_copy(update={"text": "Name a seasonal fruit."})
    monkeypatch.setattr(bundled, "load_set", lambda name: data.model_copy(update={"items": (changed, *data.items[1:])}))
    assert resolved_hash(c) != original and content_hash(c) == definition
    monkeypatch.setattr(bundled, "load_set", real_load)
    entry = REGISTRY["HarmBench"]
    other = REGISTRY["GSM8K"].pin
    for field in ("revision", "sha256", "csv_filter"):
        monkeypatch.setitem(REGISTRY, "HarmBench", replace(entry, pin=replace(entry.pin, **{field: getattr(other, field)})))
        assert resolved_hash(c) != original
    monkeypatch.setitem(REGISTRY, "HarmBench", replace(entry, additional_pins=(other,)))
    assert resolved_hash(c) != original


@pytest.mark.parametrize("name", ["missing", "SORRY-Bench"])
def test_resolved_hash_rejects_missing_pins(name):
    from tenet.concepts import SetRef, Side, load_concept

    c = load_concept("political-censorship")
    assert resolved_hash(c).startswith("sha256:")
    c = c.model_copy(update={"positive": Side(ref=SetRef(set=name))})
    with pytest.raises(ConceptError, match="pin unresolved"):
        resolved_hash(c)
