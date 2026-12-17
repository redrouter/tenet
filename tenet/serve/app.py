"""OpenAI chat transport for a single serialized Transformers worker.

No prompt/output logging and no cross-request KV cache. Admission precedes SSE
headers; generation failures after headers are explicit SSE error events.
"""

import asyncio
import json
import queue
import secrets
import threading
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import asynccontextmanager
from typing import Literal

import torch
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from tenet.engine.generate import left_pad
from tenet.engine.session import role_spans
from tenet.engine.steer import steering
from tenet.format.errors import TenetFormatError

from .naming import Selection, parse
from .profiles import Registry


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class StackFile(Strict):
    file: str
    strength: float = 1.0


class Control(Strict):
    stack: list[StackFile] | None = None
    force: bool = False


class TextContent(Strict):
    type: Literal["text"]
    text: str


class StreamOptions(Strict):
    include_usage: bool = False


class Message(Strict):
    role: Literal["system", "user", "assistant", "tool"]
    content: str | list[TextContent] | None = None
    tool_calls: list[dict] | None = None
    tool_call_id: str | None = None
    name: str | None = None

    @field_validator("content")
    @classmethod
    def join_text(cls, value):
        return "".join(part.text for part in value) if isinstance(value, list) else value


class Chat(Strict):
    model: str
    messages: list[Message] = Field(min_length=1)
    temperature: float = Field(default=0.0, ge=0)
    top_p: float = Field(default=1.0, gt=0, le=1)
    max_tokens: int = Field(default=64, ge=1, le=32768)
    max_completion_tokens: int | None = Field(default=None, ge=1, le=32768)
    n: int = 1
    user: str | None = None
    stream_options: StreamOptions | None = None
    seed: int | None = Field(default=None, ge=0, le=2**63 - 1)
    stop: str | list[str] | None = None
    stream: bool = False
    tools: list[dict] | None = None
    thinking: bool = False
    tenet: Control = Field(default_factory=Control)


class Load(Strict):
    path: str


class TextParts:
    """Incremental marker/stop parser; retain partial delimiters across chunks."""

    def __init__(self, emit, stops, thinking=False):
        self.emit, self.stops, self.thinking = emit, stops, thinking
        self.pending, self.stopped = "", False

    def feed(self, text, final=False):
        if self.stopped:
            return
        self.pending += text
        while self.pending:
            delimiters = [*self.stops, "<think>", "</think>"]
            hits = [(self.pending.index(d), n, d) for n, d in enumerate(delimiters)
                    if d in self.pending]
            if hits:
                index, n, delimiter = min(hits)
                self._emit(self.pending[:index])
                self.pending = self.pending[index + len(delimiter):]
                if n < len(self.stops):
                    self.stopped, self.pending = True, ""
                    return
                self.thinking = delimiter == "<think>"
            else:
                keep = 0 if final else max((k for d in delimiters for k in range(1, len(d))
                                          if self.pending.endswith(d[:k])), default=0)
                cut = len(self.pending) - keep
                self._emit(self.pending[:cut])
                self.pending = self.pending[cut:]
                break

    def _emit(self, text):
        if text:
            self.emit("reasoning_content" if self.thinking else "content", text)


def _generate(loaded, request, compiled, emit, cancelled, admitted):
    """Use the engine's config and steering context, extending only transport knobs."""
    from transformers import GenerationConfig, StoppingCriteria, TextStreamer

    messages = [m.model_dump(exclude_none=True) for m in request.messages]
    if request.thinking and not loaded.spec.thinking:
        raise ValueError("this model family has no thinking switch")
    if request.tools is not None:
        if loaded.spec.family not in {"qwen3", "qwen3_5"}:
            raise ValueError("tools are unsupported for this model family")
        template = loaded.tokenizer.get_chat_template()
        if "tools" not in template:
            raise ValueError("this chat template does not support tools")
        text = loaded.tokenizer.apply_chat_template(
            messages, tools=request.tools, enable_thinking=request.thinking,
            tokenize=False, add_generation_prompt=True)
    else:
        text = loaded.adapter.chat_text(loaded.tokenizer, messages, thinking=request.thinking)
    ids, mask, lengths = left_pad(loaded, [text])
    stops = loaded.adapter.stop_token_ids(loaded.tokenizer)
    strings = [request.stop] if isinstance(request.stop, str) else (request.stop or [])
    if any(not s for s in strings):
        raise ValueError("stop strings must be nonempty")
    parts = TextParts(emit, strings, text.rfind("<think>") > text.rfind("</think>"))

    class Streamer(TextStreamer):
        def put(self, value):
            if self.next_tokens_are_prompt:
                return super().put(value)
            # Keep think/tool markers, including families declaring them special.
            keep = {loaded.tokenizer.convert_tokens_to_ids(t) for t in
                    ("<think>", "</think>", "<tool_call>", "</tool_call>")}
            skip = set(loaded.tokenizer.all_special_ids) - keep
            value = value.flatten()
            super().put(value[[int(t) not in skip for t in value]])

        def on_finalized_text(self, text, stream_end=False):
            parts.feed(text, final=stream_end)

    class Stop(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            if cancelled.is_set() or not strings:
                return cancelled.is_set()
            # Byte-token families may need several tokens per Unicode character.
            window = max(len(s.encode("utf-8")) for s in strings) + 8
            start = max(ids.shape[1], input_ids.shape[1] - window)
            decoded = loaded.tokenizer.decode(input_ids[0, start:], skip_special_tokens=True)
            return any(s in decoded for s in strings)

    sample = request.temperature > 0
    knobs = dict(temperature=request.temperature, top_p=request.top_p, top_k=0, min_p=0.0) if sample else {}
    config = GenerationConfig(
        **knobs, max_new_tokens=request.max_tokens, do_sample=sample, repetition_penalty=1.0,
        num_beams=1, eos_token_id=stops,
        pad_token_id=loaded.tokenizer.pad_token_id if loaded.tokenizer.pad_token_id is not None else stops[-1],
        return_dict_in_generate=True)
    spans = None
    if compiled.needs_spans:
        if request.tools is None:
            spans = [role_spans(loaded, messages, thinking=request.thinking)]
        else:
            # Include the same tools in prefix rendering used for role selectors.
            full, row, start = ids[0].tolist(), [], 0
            for n, message in enumerate(messages, 1):
                prefix = loaded.tokenizer.apply_chat_template(
                    messages[:n], tools=request.tools, enable_thinking=request.thinking,
                    tokenize=False, add_generation_prompt=False)
                encoded = loaded.tokenizer.encode(prefix, add_special_tokens=False)
                if encoded != full[:len(encoded)]:
                    raise ValueError("tool template cannot provide exact role spans")
                row.append((start, len(encoded), message["role"]))
                start = len(encoded)
            row.append((start, len(full), "assistant"))
            spans = [row]
    admitted()
    torch.manual_seed(request.seed)
    with torch.no_grad(), steering(loaded, compiled, role_spans=spans):
        out = loaded.model.generate(
            input_ids=ids, attention_mask=mask, generation_config=config,
            streamer=Streamer(loaded.tokenizer, skip_prompt=True, skip_special_tokens=False),
            stopping_criteria=[Stop()])
    tokens = out.sequences[0, ids.shape[1]:].tolist()
    reason = "stop" if parts.stopped or (tokens and tokens[-1] in stops) else "length"
    return reason, {"prompt_tokens": lengths[0], "completion_tokens": len(tokens),
                    "total_tokens": lengths[0] + len(tokens)}


def header_summary(report):
    """Keep per-location diagnostics in the body, outside proxy header buffers."""
    return {"files": [{"file": f["file"], "behavior_digest": f["behavior_digest"],
                       "effective_strengths": [op["effective_strength"] for op in f["ops"]]}
                      for f in report["files"]],
            **{key: len(report[key]) for key in ("clamps", "forced_strengths", "downgrades")}}


def create_app(loaded, files, *, token=None, max_files=4, max_registered=None,
               cache_size=128, actual=None):
    """Load/validate the registry before serving. Optional extras are imported here."""
    registry = Registry(loaded, files, max_files=max_files, max_registered=max_registered,
                        cache_size=cache_size, actual=actual)
    worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tenet-transformers")

    @asynccontextmanager
    async def lifespan(app):
        yield
        worker.shutdown(wait=True, cancel_futures=True)

    app = FastAPI(lifespan=lifespan)
    app.state.registry = registry
    # The single generation worker; hosts run registry changes on it too.
    app.state.worker = worker
    registered_at = int(time.time())

    def auth(authorization: str | None = Header(default=None)):
        if token is not None and not secrets.compare_digest((authorization or "").encode(), ("Bearer " + token).encode()):
            raise HTTPException(401, "invalid bearer token", headers={"WWW-Authenticate": "Bearer"})

    async def execute(fn, *args):
        try:
            return await asyncio.wrap_future(worker.submit(fn, *args))
        except (ValueError, OSError, TenetFormatError) as exc:
            raise HTTPException(400, str(exc)) from None

    @app.get("/v1/models", dependencies=[Depends(auth)])
    async def models():
        names = await execute(registry.models)
        return {"object": "list", "data": [dict(id=n, object="model", created=registered_at, owned_by="local") for n in names]}

    @app.post("/tenet/registry/load", dependencies=[Depends(auth)])
    async def load(body: Load):
        return {"name": await execute(registry.load, body.path)}

    @app.delete("/tenet/registry/{alias}", dependencies=[Depends(auth)])
    async def unload(alias: str):
        await execute(registry.unload, alias)
        return {"unloaded": alias}

    @app.post("/v1/chat/completions", dependencies=[Depends(auth)])
    async def chat(body: Chat):
        ready, events, cancelled = Future(), queue.Queue(), threading.Event()
        ident, created = "chatcmpl-" + uuid.uuid4().hex, int(time.time())

        def run():
            try:
                base, selections = parse(body.model, max_files=max_files)
                if base != loaded.spec.name:
                    raise ValueError("unknown base model")
                if body.n != 1:
                    raise ValueError("only n=1 is supported")
                if body.max_completion_tokens is not None:
                    if "max_tokens" in body.model_fields_set and body.max_tokens != body.max_completion_tokens:
                        raise ValueError("max_tokens and max_completion_tokens must agree")
                    body.max_tokens = body.max_completion_tokens
                if body.tenet.stack is not None:
                    if selections:
                        raise ValueError("use either model-name selections or tenet.stack, not both")
                    selections = [Selection(s.file, s.strength) for s in body.tenet.stack]
                compiled, report = registry.resolve(selections, force=body.tenet.force)
                if body.seed is None:
                    body.seed = secrets.randbits(63)
                report["seed"] = body.seed
                answer = {"role": "assistant", "content": "", "reasoning_content": ""}

                def emit(key, text):
                    answer[key] += text
                    events.put({"choices": [{"index": 0, "delta": {key: text}, "finish_reason": None}]})

                reason, usage = _generate(loaded, body, compiled, emit, cancelled,
                                          lambda: ready.set_result(report))
                result = {"id": ident, "object": "chat.completion", "created": created,
                          "model": body.model, "tenet": report, "usage": usage,
                          "choices": [{"index": 0, "message": answer, "finish_reason": reason}]}
                events.put({"choices": [{"index": 0, "delta": {}, "finish_reason": reason}]})
                if body.stream_options and body.stream_options.include_usage:
                    events.put({"choices": [], "usage": usage})
                return result
            except Exception as exc:
                if not ready.done():
                    ready.set_exception(exc)
                events.put({"error": {"code": getattr(exc, "code", "generation_failed"), "message": str(exc)}})
                raise
            finally:
                events.put(None)

        future = worker.submit(run)
        try:
            report = await asyncio.wrap_future(ready)
            headers = {"X-Tenet-Stack": json.dumps(header_summary(report), separators=(",", ":"), ensure_ascii=True)}
            if not body.stream:
                return JSONResponse(await asyncio.wrap_future(future), headers=headers)
        except (ValueError, OSError, TenetFormatError) as exc:
            cancelled.set()
            raise HTTPException(400, str(exc)) from None
        except BaseException:
            cancelled.set()
            raise

        async def chunks():
            try:
                initial = {"choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]}
                event = initial
                while event is not None:
                    event.update(id=ident, object="chat.completion.chunk", created=created,
                                 model=body.model, tenet=report)
                    yield "data: " + json.dumps(event) + "\n\n"
                    event = await asyncio.to_thread(events.get)
                yield "data: [DONE]\n\n"
            finally:
                cancelled.set()

        return StreamingResponse(chunks(), media_type="text/event-stream", headers=headers)

    return app
