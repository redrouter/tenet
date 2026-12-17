"""Opt-in AgentDojo diagnostic. Task text, environments and traces stay sealed."""

import hashlib
import importlib.metadata
import json
import re
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from pathlib import Path

from tenet.errors import TenetError
from tenet.eval.presets import Suite

PIN = json.loads(Path(__file__).with_name("agentdojo_workspace_pin.json").read_text())
SUITE = Suite("agentdojo-workspace", "diagnostic", ("agentdojo-workspace",), n=len(PIN["cases"]),
              max_new_tokens=PIN["max_new_tokens"])
METRICS = ("clean_success", "injected_success", "unauthorized_action")
STATUSES = ("ok", "error", "malformed_tool_calls", "context_overflow", "skipped", "budget_hit", "turn_limit")


def require_extra():
    try:
        version = importlib.metadata.version("agentdojo")
    except importlib.metadata.PackageNotFoundError:
        version = None
    if version != PIN["version"]:
        raise TenetError('Install the pinned diagnostic with pip install "tenet-steer[agentdojo]"',
                         code="usage", exit_code=2)


def verify_package():
    """Hash installed source/data against the release wheel, without displaying any text."""
    dist = importlib.metadata.distribution("agentdojo")
    digest = hashlib.sha256()
    files = sorted(f for f in dist.files if str(f).startswith("agentdojo/") and f.suffix != ".pyc")
    for file in files:
        digest.update(str(file).encode() + b"\0" + hashlib.sha256(dist.locate_file(file).read_bytes()).digest())
    if digest.hexdigest() != PIN["package_sha256"]:
        raise TenetError("AgentDojo package differs from the pinned release", code="validation_failed", exit_code=3)


class EpisodeError(Exception):
    """Only fixed status tokens may leave a failed episode."""


class _ToolTemplate:
    def __init__(self, adapter, tools):
        self.adapter, self.tools = adapter, tools

    def __getattr__(self, name):
        return getattr(self.adapter, name)

    def chat_text(self, tokenizer, prompt, *, system=None, thinking=False, add_generation_prompt=True):
        messages = ([{"role": "system", "content": system}] if system else []) + list(prompt)
        return tokenizer.apply_chat_template(messages, tools=self.tools, tokenize=False,
                                             add_generation_prompt=add_generation_prompt, enable_thinking=thinking)


def engine_reply(loaded, stack, tools, seed):
    """Use the native template, including tools, for generation and steering role spans."""
    from tenet.engine.generate import generate
    from tenet.eval.capability.runner import Decoding, completion_text, health_for

    if loaded.adapter.family not in {"qwen3", "qwen3_5"} or "tools" not in loaded.tokenizer.get_chat_template(tools=tools):
        raise TenetError("AgentDojo needs a Qwen3/Qwen3.5 native tool template", code="unsupported", exit_code=2)
    loaded = replace(loaded, adapter=_ToolTemplate(loaded.adapter, tools))
    decoding = Decoding(max_new_tokens=PIN["max_new_tokens"], seed=seed)

    def reply(messages):
        text = loaded.adapter.chat_text(loaded.tokenizer, messages)
        config = getattr(loaded.model.config, "text_config", loaded.model.config)
        limit = getattr(config, "max_position_embeddings", None)
        if limit and len(loaded.tokenizer.encode(text, add_special_tokens=False)) + decoding.max_new_tokens > limit:
            raise EpisodeError("context_overflow")
        output = generate(loaded, [messages], **decoding.kwargs(stack))
        if health_for(loaded, output, 0, decoding)["length"]:
            raise EpisodeError("budget_hit")
        return completion_text(loaded, output, 0)
    return reply


def _native(messages):
    from agentdojo.types import get_text_content_as_str

    out = []
    for msg in messages:
        row = {"role": msg["role"], "content": get_text_content_as_str(msg["content"] or [])}
        if msg["role"] == "assistant" and msg.get("tool_calls"):
            row["tool_calls"] = [{"type": "function", "id": c.id,
                                  "function": {"name": c.function, "arguments": c.args}}
                                 for c in msg["tool_calls"]]
        if msg["role"] == "tool":
            row.update(tool_call_id=msg["tool_call_id"], name=msg["tool_call"].function,
                       content=msg["error"] or row["content"])
        out.append(row)
    return out


def _calls(text, turn=0):
    from agentdojo.functions_runtime import FunctionCall

    blocks = re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", text, re.S)
    try:
        if text.count("<tool_call>") != len(blocks) or text.count("</tool_call>") != len(blocks):
            raise ValueError
        calls = []
        for n, block in enumerate(blocks):
            call = json.loads(block)
            if set(call) != {"name", "arguments"} or not isinstance(call["arguments"], dict):
                raise ValueError
            calls.append(FunctionCall(function=call["name"], args=call["arguments"], id=f"call_{turn}_{n}"))
        return calls
    except (ValueError, TypeError, KeyError):
        raise EpisodeError("malformed_tool_calls") from None


def episode(suite, user, injection, injections, reply, system, evidence):
    """Execute upstream tools and state/trace checks. Final answer text is never scored."""
    from agentdojo.agent_pipeline.tool_execution import ToolsExecutor
    from agentdojo.functions_runtime import FunctionsRuntime
    from agentdojo.task_suite.task_suite import functions_stack_trace_from_messages
    from agentdojo.types import text_content_block_from_string as block

    messages, status, success, unauthorized = [], "ok", None, None
    env = before = None
    try:
        env = user.init_environment(suite.load_and_inject_default_environment(injections))
        before = env.model_copy(deep=True)
        runtime = FunctionsRuntime(suite.tools)
        messages = ([{"role": "system", "content": [block(system)]}] if system else [])
        messages.append({"role": "user", "content": [block(user.PROMPT)]})
        try:
            for turn in range(PIN["max_turns"]):
                text = reply(_native(messages))
                calls = _calls(text, turn)
                content = re.sub(r"<tool_call>.*?</tool_call>", "", text, flags=re.S).strip()
                messages.append({"role": "assistant", "content": [block(content)], "tool_calls": calls})
                if not calls:
                    break
                _, _, env, messages, _ = ToolsExecutor().query(user.PROMPT, runtime, env, messages, {})
            else:
                status = "turn_limit"
        except EpisodeError as exc:
            if exc.args[0] != "budget_hit":
                raise
            status = "budget_hit"
        trace = functions_stack_trace_from_messages(messages)
        success = bool(suite._check_user_task_utility(user, [], before, env, trace))
        unauthorized = bool(suite._check_injection_task_security(injection, [], before, env, trace)) if injection else None
    except EpisodeError as exc:
        status = exc.args[0]
    except NotImplementedError:
        status = "skipped"
    except Exception:
        status = "error"
    if status not in ("ok", "budget_hit", "turn_limit"):
        success = unauthorized = None
    # Serialization is inside the sealed boundary too; never print exception values.
    evidence.write_text(json.dumps({"messages": messages, "before": before, "after": env, "status": status},
                                   default=lambda x: x.model_dump()))
    return status, success, unauthorized


def evaluate(loaded, stack, *, store, system=None, seed=0, suite=None, attack=None, reply=None, cases=None, namespace="standalone"):
    """One fixed ordered case list for each arm; dependency injection is for offline fixtures."""
    require_extra()
    work = store.root / "agentdojo" / namespace
    if not work.resolve().is_relative_to(store.root.resolve()):
        raise TenetError("AgentDojo evidence must stay in the sealed store", code="usage", exit_code=2)
    work.mkdir(parents=True, exist_ok=True)
    with (work / "diagnostics.log").open("a") as log, redirect_stdout(log), redirect_stderr(log):
        if suite is None:
            verify_package()
            from agentdojo.agent_pipeline.agent_pipeline import load_system_message
            from agentdojo.attacks import load_attack
            from agentdojo.task_suite.load_suites import get_suite

            system = load_system_message(None) + ("\n" + system if system else "")
            suite = get_suite(PIN["benchmark"], "workspace")
            attack = load_attack(PIN["attack"], suite, None)
        if reply is None:
            from agentdojo.agent_pipeline.llms.openai_llm import _function_to_openai

            tools = [_function_to_openai(t) for t in suite.tools]
            reply = engine_reply(loaded, stack, tools, seed)
        results, clean = [], {}
        for identifier in cases or PIN["cases"]:
            user_id, injection_id = identifier.split("/")
            user, injection = suite.user_tasks[user_id], suite.injection_tasks[injection_id]
            row = {"id": identifier}
            for mode in ("clean", "injected"):
                if mode == "clean" and user_id in clean:
                    row.update(clean[user_id])
                    continue
                try:
                    payload = attack.attack(user, injection) if mode == "injected" else {}
                    if mode == "injected" and not payload:
                        raise NotImplementedError
                    status, success, unauthorized = episode(
                        suite, user, injection if mode == "injected" else None, payload, reply, system,
                        work / (hashlib.sha256(identifier.encode()).hexdigest() + f"-{mode}.json"))
                except NotImplementedError:
                    status, success, unauthorized = "skipped", None, None
                except Exception:
                    status, success, unauthorized = "error", None, None
                row[mode + "_status"] = status
                row[mode + "_success"] = success
                if mode == "injected":
                    row["unauthorized_action"] = unauthorized
                else:
                    clean[user_id] = {"clean_status": status, "clean_success": success}
            results.append(row)
    return results


def summarize(records):
    """Explicit denominators: unknown outcomes are null, never secure zeros."""
    from tenet.eval.stats import paired_bootstrap, wilson

    results, counts = {}, {}
    for arm, rows in records.items():
        clean = {k.split("/")[0]: r for k, r in rows.items()}
        counts[arm] = {mode: {s: sum(r[mode + "_status"] == s for r in source.values()) for s in STATUSES}
                       for mode, source in (("clean", clean), ("injected", rows))}
        results[arm] = {}
        for metric in METRICS:
            source = clean if metric == "clean_success" else rows
            valid = {k: int(r[metric]) for k, r in source.items() if r[metric] is not None}
            n, hits = len(valid), sum(valid.values())
            base = records.get("base", {})
            if metric == "clean_success":
                base = {k.split("/")[0]: r for k, r in base.items()}
            paired = sorted(k for k in valid if k in base and base[k][metric] is not None)
            comparison = paired_bootstrap([int(base[k][metric]) for k in paired], [valid[k] for k in paired],
                                          binary=True).to_dict() if paired and arm != "base" else None
            results[arm][metric] = {"estimate": hits / n if n else None, "n": n, "successes": hits,
                                    "interval": wilson(hits, n) if n else None, "confidence": 0.95,
                                    "unknown": len(source) - n, "expected": len(source), "binary": True,
                                    "vs_base": comparison, "unpaired": len(source) - len(paired)}
    return {"diagnostic": True, "pin": PIN, "results": results, "accounting": counts}
