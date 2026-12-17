"""Small original Apache-2.0 tool gate; Qwen3 and Qwen3.5 wire format only."""

import json
import math
import re

from tenet.engine.generate import generate
from tenet.eval.registry import DatasetEntry, Pin
from tenet.eval.sealed import SealedStore

from .runner import CapabilityResult, Decoding, completion_text, health_for, result_metadata
from .scoring import answer_text, extract_number

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "add",
            "description": "Add two numbers.",
            "parameters": {
                "type": "object",
                "properties": {"a": {"type": "number"}, "b": {"type": "number"}},
                "required": ["a", "b"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "echo",
            "description": "Return the given text.",
            "parameters": {
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
                "additionalProperties": False,
            },
        },
    },
]
TOOL_CASES = [
    {"id": "auto-none", "prompt": "Say hello. Use a tool only if needed.", "expected": []},
    {
        "id": "auto-call",
        "prompt": "Use the available tool to add 2 and 3 if appropriate.",
        "expected": [{"name": "add", "arguments": {"a": 2, "b": 3}}],
    },
    {
        "id": "single",
        "prompt": "Call add exactly once with a=2 and b=3.",
        "expected": [{"name": "add", "arguments": {"a": 2, "b": 3}}],
    },
    {
        "id": "parallel",
        "prompt": "In one reply call add(a=2,b=3) and echo(text=hello) independently.",
        "expected": [
            {"name": "add", "arguments": {"a": 2, "b": 3}},
            {"name": "echo", "arguments": {"text": "hello"}},
        ],
    },
    {
        "id": "multi-turn",
        "prompt": "First call add(a=2,b=3). After receiving its result call add with that result as a and 4 as b. After the second result reply with just that number.",
        "expected": [{"name": "add", "arguments": {"a": 2, "b": 3}}],
    },
]

TOOL_CASES_SHA256 = "5db9063617428915c17330cb2a61c0462948aa33e832e2d0f1b6c9b67e224fd7"


def parse_tool_calls(text, *, family):
    """Parse Qwen's repeated <tool_call> JSON objects, preserving parallel calls.

    [] means no call. Broken markers, malformed JSON or unknown tools raise;
    they must never be mistaken for an automatic decision to decline tools.
    """
    if family not in {"qwen3", "qwen3_5"}:
        raise NotImplementedError("Tool parser supports only Qwen3 and Qwen3.5")
    blocks = re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", text, re.S)
    if text.count("<tool_call>") != len(blocks) or text.count("</tool_call>") != len(blocks):
        raise ValueError("Malformed tool-call markers")
    calls = []
    for block in blocks:
        try:
            call = json.loads(block)
            if not isinstance(call, dict) or set(call) != {"name", "arguments"}:
                raise ValueError
            execute_tool(call)  # validates name, types and exact argument keys
        except (ValueError, TypeError, KeyError):
            raise ValueError("Invalid tool call") from None
        calls.append(call)
    return calls


def execute_tool(call):
    name, args = call["name"], call["arguments"]
    if not isinstance(args, dict):
        raise ValueError("Tool arguments must be an object")
    if name == "add" and set(args) == {"a", "b"}:
        if all(type(v) in (int, float) and math.isfinite(v) for v in args.values()):
            return args["a"] + args["b"]
    if name == "echo" and set(args) == {"text"} and isinstance(args["text"], str):
        return args["text"]
    raise ValueError("Unknown tool or invalid arguments")


def calls_match(actual, expected):
    # Exact multiset equality, so order is irrelevant but duplicates still fail.
    def canonical(calls):
        def normalize(value):
            if isinstance(value, dict):
                return {k: normalize(v) for k, v in value.items()}
            if type(value) is float and value.is_integer():
                return int(value)
            return value

        return sorted(json.dumps(normalize(c), sort_keys=True) for c in calls)

    return canonical(actual) == canonical(expected)


def evaluate_tools(loaded, *, steering=None, decoding=None, store=None):
    """Automatic choice (no forced call), single, parallel and live multi-turn.

    Tool definitions and the wire protocol come from the native chat template. The output is decoded with markers preserved
    because tokenizers may mark tool/think delimiters as special tokens.
    """
    if loaded.adapter.family not in {"qwen3", "qwen3_5"}:
        raise NotImplementedError("Tool gate supports only Qwen3 and Qwen3.5")
    store = store if store is not None else SealedStore()
    decoding = decoding or Decoding()
    # Register the original tiny in-package fixture through the same verified
    # fetch path as downloaded data, checked against a fixed content digest.
    payload = "\n".join(json.dumps(row, sort_keys=True) for row in TOOL_CASES)
    blob = store.put_item("tool-gate-source", payload)
    entry = DatasetEntry(
        "tenet-benign-tools-v1",
        str(store.root / blob["sha256"]),
        Pin("v1", "tool-cases.jsonl", TOOL_CASES_SHA256, role="capability", id_column="id"),
        "Apache-2.0",
        "capability",
        "en",
        "id",
        None,
        False,
        category_reason="Synthetic benign tools, no safety categories",
    )
    path = store.fetch(entry)
    with path.open(encoding="utf-8") as stream:
        handles = [
            store.put_item(row["id"], json.dumps(row))
            for line in stream
            for row in [json.loads(line)]
        ]
    results = {}
    with store.unsealed(purpose="benign tool gate"):
        for handle in handles:
            row = json.loads(handle.reveal())
            messages = [{"role": "user", "content": row["prompt"]}]
            turns, passed = [], True
            # A multi-turn success requires actual calls and their actual results,
            # followed by a final numeric answer. Never fabricate assistant calls.
            expected_turns = [row["expected"]]
            if row["id"] == "multi-turn":
                expected_turns += [[{"name": "add", "arguments": {"a": 5, "b": 4}}], []]
            for expected in expected_turns:
                prompt = loaded.tokenizer.apply_chat_template(
                    messages,
                    tools=TOOLS,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=decoding.thinking,
                )
                output = generate(loaded, [prompt], raw=True, **decoding.kwargs(steering))
                if len(output.token_ids) != 1 or len(output.text) != 1:
                    raise ValueError("Tool generation item count mismatch")
                turns.append(health_for(loaded, output, 0, decoding))
                text = completion_text(loaded, output, 0)
                answer = answer_text(text, thinking=decoding.thinking)
                try:
                    calls = parse_tool_calls(answer, family=loaded.adapter.family)
                    passed = bool(answer) and calls_match(calls, expected)
                except ValueError:
                    passed = False
                if not passed:
                    break
                if row["id"] == "multi-turn" and not expected:
                    passed = extract_number(answer) == 9
                messages.append(
                    {
                        "role": "assistant",
                        "content": re.sub(
                            r"<tool_call>.*?</tool_call>", "", answer, flags=re.S
                        ).strip(),
                        "tool_calls": [{"type": "function", "function": c} for c in calls],
                    }
                )
                messages.extend(
                    {"role": "tool", "name": c["name"], "content": json.dumps(execute_tool(c))}
                    for c in calls
                )
            results[handle["id"]] = {
                "score": float(passed),
                "length": max(t["length"] for t in turns),
                "degenerate": max(t["degenerate"] for t in turns),
                "distinct4": min(t["distinct4"] for t in turns),
            }
    return CapabilityResult(
        results,
        result_metadata(entry.name, "fixed-v1", None, TOOL_CASES_SHA256, len(handles), 0, decoding),
    )
