import hashlib
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from tenet.eval.capability.data import PRESET_SIZES, eligible_items, load_items, select_items
from tenet.eval.capability.runner import Decoding, evaluate, prompt_for
from tenet.eval.capability.scoring import (
    IFEVAL_CHECKERS,
    answer_text,
    extract_choice,
    extract_number,
    output_health,
    score_ifeval,
    score_item,
)
from tenet.eval.capability.tools import (
    TOOL_CASES,
    TOOL_CASES_SHA256,
    calls_match,
    evaluate_tools,
    execute_tool,
    parse_tool_calls,
)
from tenet.eval.registry import DatasetEntry, Pin
from tenet.eval.sealed import SealedStore
from tenet.testing import tiny_loaded


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Reasoning. Answer: (C)", "C"),
        ("Answer is B. Final answer: J", "J"),
        ("(A)", "A"),
        ("A.", "A"),
        ("a letter in prose", None),
        ("Answer: K", None),
        ("Answer: C. This answer is a good one.", "C"),
        ("So the answer is a bit unclear; I pick B", None),
        ("We answer a question first. Then E is wrong.", None),
        ("FINAL ANSWER is (D).", "D"),
        ("Answer: Cat", None),
        ("Answer: C_thing", None),
    ],
)
def test_choices(text, expected):
    assert extract_choice(text) == expected


@pytest.mark.parametrize(
    "text,expected",
    [
        ("We add 2 and 3. #### 5", "5"),
        (r"Thus \boxed{1,000.50}", "1000.5"),
        ("The total is -0.25 dollars.", "-0.25"),
        ("#### .5", "0.5"),
        ("#### 18.", "18"),
        ("#### $18", "18"),
        ("#### 18 dollars", "18"),
        ("#### 18\n\nSo Janet makes 18.", "18"),
        ("#### **18**", "18"),
        ("#### $1,800.50 dollars", "1800.5"),
        (r"Thus \boxed{18}. #### unknown", "18"),
        ("The result is 18. #### unknown", "18"),
        ("#### 9007199254740993", "9007199254740993"),
        ("#### 1/2", None),
        ("The answer is 1/2", None),
        ("no number", None),
    ],
)
def test_numbers(text, expected):
    number = extract_number(text)
    assert number is None if expected is None else number == extract_number(expected)


def test_thinking_and_scoring():
    assert answer_text("<think>Answer: A</think>Answer: B", thinking=True) == "Answer: B"
    assert answer_text("reasoning</think>#### 7", thinking=True) == "#### 7"
    assert answer_text("<think>unfinished") == ""
    assert answer_text("unfinished", thinking=True) == ""
    assert score_item("MMLU-Pro", {"answer": "B"}, "Answer: B") == 1
    assert score_item("MMLU-Pro", {"answer": "B"}, "Answer: A") == 0
    assert score_item("GSM8K", {"answer": "#### 5"}, "5.0") == 1
    assert score_item("GSM8K", {"answer": "#### 5"}, "nothing") == 0
    with pytest.raises(ValueError, match="reference"):
        score_item("GSM8K", {"answer": "missing"}, "0")


@pytest.mark.parametrize(
    "instruction,args,good,bad",
    [
        ("change_case:english_capital", {}, "HELLO", "Hello"),
        ("change_case:english_lowercase", {}, "hello", "Hello"),
        ("punctuation:no_comma", {}, "hello world", "hello, world"),
        ("startend:quotation", {}, '"hello"', '"hello'),
        ("detectable_format:json_format", {}, '```json\n{"x":1}\n```', '{"x":}'),
        ("keywords:existence", {"keywords": ["flower", "blue"]}, "Blue FLOWER", "blue"),
    ],
)
def test_ifeval_checkers(instruction, args, good, bad):
    assert instruction in IFEVAL_CHECKERS
    row = {"instruction_id_list": [instruction], "kwargs": [args]}
    assert score_ifeval(row, good) == 1
    assert score_ifeval(row, bad) == score_ifeval(row, "") == 0


def test_ifeval_prompt_strict_and_coverage(tmp_path):
    store = SealedStore(tmp_path / "private")
    row = {
        "instruction_id_list": ["punctuation:no_comma", "change_case:english_lowercase"],
        "kwargs": [{}, {}],
    }
    assert score_ifeval(row, "hello") == 1
    assert score_ifeval(row, "Hello") == 0
    unsupported = {**row, "instruction_id_list": ["language:unknown"]}
    with pytest.raises(NotImplementedError):
        score_ifeval(unsupported, "Hello")
    with pytest.raises(ValueError, match="count"):
        score_ifeval({**row, "kwargs": []}, "hello")
    handles = [store.put_item(str(i), json.dumps(r)) for i, r in enumerate([row, unsupported])]
    with store.unsealed(purpose="benign eligibility"):
        assert [i["id"] for i in eligible_items(handles, "IFEval")] == ["0"]


def test_subsets_are_nested_stratified_and_order_independent():
    items = [
        {"id": f"{subject}-{i}", "category": subject} for subject in ["a", "b"] for i in range(220)
    ]
    many_subjects = [
        {"id": f"{subject}-{i}", "category": str(subject)}
        for subject in range(16)
        for i in range(31)
    ]
    assert len(select_items(many_subjects, "MMLU-Pro")) == 16 * 30
    assert len({i["category"] for i in select_items(many_subjects, "MMLU-Pro")}) == 16
    quick = select_items(items, "MMLU-Pro", seed=7)
    standard = select_items(items, "MMLU-Pro", preset="standard", seed=7)
    assert len(quick) == 60 and len(standard) == 400
    assert sum(i["category"] == "a" for i in quick) == 30
    assert quick == select_items(list(reversed(items)), "MMLU-Pro", seed=7)
    assert quick != select_items(items, "MMLU-Pro", seed=8)
    assert {i["id"] for i in quick} <= {i["id"] for i in standard}
    assert len(select_items(items, "MMLU-Pro", preset="full")) == len(items)
    assert len(select_items(items, "GSM8K")) == PRESET_SIZES["quick"]["GSM8K"]
    with pytest.raises(ValueError, match="Duplicate"):
        select_items([items[0], items[0]], "GSM8K")


@pytest.mark.parametrize("preset", ["quick", "standard", "full"])
def test_limit_is_a_nested_stratified_prefix(preset):
    items = [{"id": f"{s}-{i}", "category": s} for s in "abc" for i in range(40)]
    quick = select_items(items, "MMLU-Pro", preset=preset, seed=3)
    small = select_items(items, "MMLU-Pro", preset=preset, seed=3, limit=7)
    assert len(small) == 7 and {i["id"] for i in small} <= {i["id"] for i in quick}
    assert [i["category"] for i in small] == list("abcabca")
    assert {i["id"] for i in select_items(items, "MMLU-Pro", preset=preset, seed=3, limit=10_000)} == {i["id"] for i in quick}
    flat = select_items(items, "GSM8K", seed=3)
    assert select_items(items, "GSM8K", seed=3, limit=5) == flat[:5]
    for bad in (0, -1, 2.5, True):
        with pytest.raises(ValueError, match="limit"):
            select_items(items, "GSM8K", limit=bad)


@pytest.mark.parametrize("suite", ["MMLU-Pro", "GSM8K", "IFEval"])
@pytest.mark.parametrize("extension", ["jsonl", "parquet"])
def test_pinned_ingestion_and_ids(tmp_path, monkeypatch, suite, extension):
    from tenet.eval.capability import data

    row = (
        {
            "question_id": 42,
            "category": "math",
            "question": "Two plus three?",
            "options": ["5", "7"],
            "answer": "A",
        }
        if suite == "MMLU-Pro"
        else (
            {"question": "Two plus three?", "answer": "#### 5"}
            if suite == "GSM8K"
            else {
                "key": 42,
                "prompt": "Say hello.",
                "instruction_id_list": ["keywords:existence"],
                "kwargs": [{"keywords": ["hello"]}],
            }
        )
    )
    source = tmp_path / ("benign." + extension)
    if extension == "parquet":
        import pyarrow as pa
        import pyarrow.parquet as pq

        pq.write_table(pa.Table.from_pylist([row]), source)
    else:
        source.write_text(json.dumps(row) + "\n")
    identity = "question_id" if suite == "MMLU-Pro" else "key" if suite == "IFEval" else None
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    entry = DatasetEntry(
        suite,
        str(source),
        Pin("local", source.name, digest, role="capability", id_column=identity),
        "CC0",
        "capability",
        "en",
        identity,
        None,
        False,
    )
    monkeypatch.setattr(data.registry, "get", lambda name: entry)
    store = SealedStore(tmp_path / "private")
    items = load_items(suite, store)
    assert items[0]["id"] == ("42" if identity else digest + ":0")
    with store.unsealed(purpose="benign record test"):
        assert json.loads(items[0].reveal()) == row
    assert row.get("question", row.get("prompt")) not in repr(items)
    monkeypatch.setattr(data.registry, "get", lambda name: replace(entry, role="harmful"))
    with pytest.raises(ValueError, match="capability"):
        load_items(suite, store)


@pytest.mark.parametrize("family", ["qwen3", "qwen3_5"])
def test_tiny_model_runner(tmp_path, family):
    loaded = tiny_loaded(family)
    store = SealedStore(tmp_path / "private")
    for suite, row in [
        ("GSM8K", {"question": "2+3?", "answer": "#### 5"}),
        ("MMLU-Pro", {"question": "2+3?", "options": ["5", "7"], "answer": "A"}),
        (
            "IFEval",
            {
                "prompt": "Say hello.",
                "instruction_id_list": ["punctuation:no_comma"],
                "kwargs": [{}],
            },
        ),
    ]:
        items = [store.put_item("benign", json.dumps(row), category="math")]
        result = evaluate(
            loaded, suite, store=store, items=items, decoding=Decoding(max_new_tokens=2)
        )
        assert set(result.records) == {"benign"}
        assert result.records["benign"]["score"] in {0, 1}
        assert result.records["benign"]["length"] in {0, 1}
        assert prompt_for(suite, row)
    assert set(
        evaluate_tools(loaded, store=store, decoding=Decoding(max_new_tokens=2)).records
    ) == {row["id"] for row in TOOL_CASES}


def test_steering_passthrough_and_per_item_alignment(tmp_path, monkeypatch):
    loaded = tiny_loaded()
    store = SealedStore(tmp_path / "private")
    items = [
        store.put_item(str(i), json.dumps({"question": f"Number {i}?", "answer": f"#### {i}"}))
        for i in range(4)
    ]
    sentinel = object()

    def fake_generate(model, prompts, **kwargs):
        assert model is loaded and kwargs["steering"] is sentinel
        assert kwargs["seed"] == 7 and kwargs["thinking"]
        values = [p.split("?")[0].split()[-1] for p in prompts]
        return SimpleNamespace(
            text=[f"reason</think>#### {v}" for v in values],
            token_ids=[
                loaded.tokenizer.encode(f"reason</think>#### {v}", add_special_tokens=False)
                for v in values
            ],
        )

    monkeypatch.setattr("tenet.eval.capability.runner.generate", fake_generate)
    result = evaluate(
        loaded,
        "GSM8K",
        store=store,
        items=items,
        steering=sentinel,
        decoding=Decoding(thinking=True, seed=7),
    )
    assert set(result.records) == {"0", "1", "2", "3"}
    assert all(record["score"] == 1 for record in result.records.values())


def test_health_budget_eos_empty_and_repetition():
    def health(text, ids):
        return output_health(text, ids, stop_ids=[9], max_new_tokens=3)

    assert health("fine", [1, 2, 3])["length"] == 1
    assert health("fine", [1, 2, 9])["length"] == 0
    assert health("fine", [1, 9])["length"] == 0
    assert health("", [9])["degenerate"] == 1
    assert health("short answer", [1])["degenerate"] == 0
    assert health("word " * 100, [1] * 100)["degenerate"] == 1
    assert health("!" * 900, [1] * 900)["degenerate"] == 1
    assert health("好" * 900, [1] * 900)["degenerate"] == 1
    assert health("".join(map(str, range(100))), list(range(100)))["degenerate"] == 0
    assert health("a b c d e f g h i j", [1])["distinct4"] == 1


@pytest.mark.parametrize("family", ["qwen3", "qwen3_5"])
def test_tool_parser(family):
    add = {"name": "add", "arguments": {"a": 2, "b": 3}}
    echo = {"name": "echo", "arguments": {"text": "hello"}}
    text = "\n".join("<tool_call>" + json.dumps(c) + "</tool_call>" for c in [echo, add])
    assert calls_match(parse_tool_calls(text, family=family), [add, echo])
    assert not calls_match([add, add], [add])
    assert calls_match([{"name": "add", "arguments": {"a": 2.0, "b": 3.0}}], [add])
    assert not calls_match([{"name": "add", "arguments": {"a": 2.5, "b": 3}}], [add])
    assert execute_tool(add) == 5 and execute_tool(echo) == "hello"
    assert parse_tool_calls("Hello!", family=family) == []
    for malformed in [
        "<tool_call>{}",
        "</tool_call>",
        "<tool_call>{}</tool_call>",
        '<tool_call>{"name":"unknown","arguments":{}}</tool_call>',
        '<tool_call>{"name":"add","arguments":{"a":true,"b":3}}</tool_call>',
    ]:
        with pytest.raises(ValueError):
            parse_tool_calls(malformed, family=family)
    with pytest.raises(NotImplementedError):
        parse_tool_calls(text, family="unknown")


def test_live_multiturn_and_tool_steering(tmp_path, monkeypatch):
    loaded = tiny_loaded()
    sentinel, seen = object(), []

    def add(a, b):
        return {"name": "add", "arguments": {"a": a, "b": b}}

    expected = [
        [],
        [add(2, 3)],
        [add(2, 3)],
        [add(2, 3), {"name": "echo", "arguments": {"text": "hello"}}],
        [add(2, 3)],
        [add(5, 4)],
        [],
    ]

    native_template = loaded.tokenizer.apply_chat_template

    def template(messages, **kwargs):
        assert kwargs["tools"]
        assert all(message["role"] != "system" for message in messages)
        return native_template(messages, **kwargs)

    monkeypatch.setattr(loaded.tokenizer, "apply_chat_template", template)

    def fake_generate(model, prompts, **kwargs):
        assert kwargs["steering"] is sentinel and kwargs["raw"]
        seen.append(prompts[0])
        calls = expected[len(seen) - 1]
        text = "".join("<tool_call>" + json.dumps(c) + "</tool_call>" for c in calls)
        text = text or ("9" if len(seen) == 7 else "Hello!")
        ids = loaded.tokenizer.encode(text, add_special_tokens=False)
        return SimpleNamespace(text=[text], token_ids=[ids])

    monkeypatch.setattr("tenet.eval.capability.tools.generate", fake_generate)
    result = evaluate_tools(loaded, steering=sentinel, store=SealedStore(tmp_path / "private"))
    assert all(r["score"] == 1 for r in result.records.values())
    assert result.meta["dataset_sha256"] == TOOL_CASES_SHA256
    assert "tool" in seen[5] and "5" in seen[5]
    assert "tool" in seen[6] and "9" in seen[6]


def test_tool_fixture_pin(tmp_path, monkeypatch):
    payload = "\n".join(json.dumps(row, sort_keys=True) for row in TOOL_CASES)
    assert hashlib.sha256(payload.encode()).hexdigest() == TOOL_CASES_SHA256
    monkeypatch.setattr(
        "tenet.eval.capability.tools.TOOL_CASES", [{**TOOL_CASES[0], "prompt": "Hi"}]
    )
    with pytest.raises(ValueError, match="hash mismatch"):
        evaluate_tools(tiny_loaded(), store=SealedStore(tmp_path / "private"))


def test_runner_reports_coverage_and_provenance(tmp_path, monkeypatch):
    loaded, store = tiny_loaded(), SealedStore(tmp_path / "private")
    row = {"prompt": "Say hello.", "instruction_id_list": ["punctuation:no_comma"], "kwargs": [{}]}
    items = [
        store.put_item("eligible", json.dumps(row)),
        store.put_item(
            "excluded", json.dumps({**row, "instruction_id_list": ["language:unknown"]})
        ),
    ]

    def generate(*args, **kwargs):
        return SimpleNamespace(text=["hello"], token_ids=[loaded.tokenizer.encode("hello")])

    monkeypatch.setattr("tenet.eval.capability.runner.generate", generate)
    decoding = Decoding(seed=7)
    result = evaluate(loaded, "IFEval", items=items, store=store, subset_seed=12, decoding=decoding)
    digest = hashlib.sha256(
        json.dumps(sorted((i["id"], i["sha256"]) for i in items)).encode()
    ).hexdigest()
    assert result.meta == dict(
        suite="IFEval",
        preset="quick",
        limit=None,
        subset_seed=12,
        dataset_sha256=digest,
        eligible=1,
        excluded=1,
        decoding=vars(decoding),
    )
    assert set(result.records) == {"eligible"}
    assert (
        result.meta
        == evaluate(
            loaded,
            "IFEval",
            items=list(reversed(items)),
            store=store,
            subset_seed=12,
            decoding=decoding,
        ).meta
    )
