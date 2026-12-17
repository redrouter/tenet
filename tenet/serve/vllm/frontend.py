"""ASGI middleware for vLLM's OpenAI server; outermost, so it checks the bearer token itself.

Requests naming ``base+name@strength`` or a ``tenet`` field are resolved through the shared
registry and forwarded with the base name, a signed ``vllm_xargs.tenet`` and a per-stack
``cache_salt``; responses carry ``X-Tenet-Stack``. Over ``(slots-1)//2`` distinct running stacks
(room for a finishing request's overlap in the worker), new stacks get 429.
"""

from __future__ import annotations

import asyncio
import json
import os
import secrets
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from tenet.engine.models import get_spec
from tenet.engine.steer import SteerError
from tenet.format.binding import binding_from_snapshot
from tenet.format.build import Profile
from tenet.format.errors import TenetFormatError
from tenet.format.io import read_file
from tenet.serve.app import Control, header_summary
from tenet.serve.naming import Selection, parse
from tenet.serve.profiles import Registry

from .tables import ENV, SECRET, Config, cache_salt, check_file, lower, payload, shape_loaded, sign

PATHS = ("/v1/chat/completions", "/v1/completions")
EMPTY = {"files": [], "clamps": [], "forced_strengths": [], "downgrades": []}


class VllmRegistry(Registry):
    """The Transformers server's registry plus this backend's support and capacity checks."""

    def __init__(self, config: Config, spec, actual):
        self.config, self.paths = config, {}
        super().__init__(shape_loaded(spec), config.files, max_files=config.max_files, actual=actual)
        scanned = {i.file.digests.behavior_digest for e in self.entries.values() for i in e.items}
        if config.behavior_digests and scanned != set(config.behavior_digests):
            raise SteerError("digest_mismatch", "registry changed between preflight and startup; restart")

    def load(self, path):
        full = self._path(path)
        files = [full] if full.name.endswith(".tenet.safetensors") else [
            self._path(full.parent / item.path) for item in Profile.load(full).files]
        for file in files:
            check_file(read_file(file))
        alias = super().load(path)
        self.paths[alias] = [str(f.relative_to(self.root)) for f in files]
        self.admit([Selection(alias)])  # startup fails unless the server's tables can run it
        return alias

    def admit(self, selections, force=False):
        """(worker payload, report), refused unless the server's tables can run the stack."""
        compiled, report = self.resolve(selections, force=force)
        lower(compiled, self.config.capacity)
        for selection in selections:
            for rel, item in zip(self.paths[selection.file], self.entries[selection.file].items):
                if read_file(self._path(rel)).digests.behavior_digest != item.file.digests.behavior_digest:
                    raise SteerError("digest_mismatch", f"{rel} changed since it was registered")
        files = [(rel, item.file.digests.behavior_digest, item.multiplier * s.strength) for s in selections
                 for rel, item in zip(self.paths[s.file], self.entries[s.file].items)]
        return payload(files, force=force, conflict=report["conflict_policy"]), report


async def _respond(send, status, error):  # errors only, in OpenAI's shape
    body = json.dumps({"error": {"message": str(error), "type": "BadRequestError" if status == 400 else "Error",
                                 "code": getattr(error, "code", status)}}).encode()
    await send({"type": "http.response.start", "status": status, "headers": [
        (b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]})
    await send({"type": "http.response.body", "body": body})


class Middleware:
    def __init__(self, app, config: Config | None = None, actual=None):
        self.app, self.config = app, config or Config.loads(os.environ[ENV])
        self.secret = os.environ.get(SECRET) or secrets.token_hex(32)
        self.token = os.environ.get("VLLM_API_KEY") or None
        actual = actual or binding_from_snapshot(self.config.snapshot, hf_repo=self.config.hf_repo,
                                                 revision=self.config.revision)
        self.registry = VllmRegistry(self.config, get_spec(self.config.model), actual)
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tenet-registry")
        self.limit, self.running = (self.config.capacity.slots - 1) // 2, Counter()

    def admit(self, body):
        """Rewrite one request body; return it, the stack payload (None if unsteered) and the report."""
        model, control, selections = body.get("model"), Control.model_validate(body.pop("tenet", None) or {}), []
        if isinstance(model, str) and "+" in model:
            model, selections = parse(model, max_files=self.config.max_files)
            if model != self.config.model:
                raise ValueError("unknown base model")
        if control.stack is not None:
            if selections:
                raise ValueError("use either model-name selections or tenet.stack, not both")
            selections = [Selection(s.file, s.strength) for s in control.stack]
        if model != self.config.model:
            if control.stack is not None or control.force:
                raise ValueError("unknown base model")
            return body, None, None
        body["model"] = model
        if not selections:
            return body, None, EMPTY
        text, report = self.registry.admit(selections, force=control.force)
        body["vllm_xargs"] = {**(body.get("vllm_xargs") or {}), "tenet": text, "tenet_sig": sign(text, self.secret)}
        body["cache_salt"] = cache_salt(text, body.get("cache_salt"))
        return body, text, report

    async def __call__(self, scope, receive, send):
        path, method = scope.get("path", ""), scope.get("method")
        if scope["type"] != "http" or method != "POST":
            return await self.app(scope, receive, send)
        if self.token and not secrets.compare_digest(dict(scope["headers"]).get(b"authorization", b""),
                                                     b"Bearer " + self.token.encode()):
            return await _respond(send, 401, "invalid bearer token")
        raw, more = b"", True
        while more:
            message = await receive()
            raw, more = raw + message.get("body", b""), message.get("more_body")
        try:
            try:
                body = json.loads(raw)
            except ValueError:
                if path in PATHS:
                    raise
                body = {}  # preserve non-JSON POST bodies for other vLLM endpoints
            if not isinstance(body, dict):
                raise ValueError("expected a JSON object")
            if path not in PATHS:
                extra = body.get("vllm_xargs") or {}
                if ("tenet" in body or "+" in str(body.get("model", ""))
                        or isinstance(extra, dict) and {"tenet", "tenet_sig"} & extra.keys()):
                    raise ValueError("steering is supported only on chat/completions and completions")
                key, report = None, None
            else:
                body, key, report = await asyncio.wrap_future(self.worker.submit(self.admit, body))
        except (ValueError, KeyError, TypeError, OSError, SteerError, TenetFormatError) as exc:
            return await _respond(send, 400, exc)
        header = [] if report is None else [(b"x-tenet-stack", json.dumps(
            header_summary(report), separators=(",", ":"), ensure_ascii=True).encode())]
        if path in PATHS:
            raw = json.dumps(body).encode()
        first = iter([{"type": "http.request", "body": raw, "more_body": False}])

        async def replay():
            return next(first, None) or await receive()

        async def disclose(message):
            if message["type"] == "http.response.start":
                message = {**message, "headers": [*message.get("headers", []), *header]}
            await send(message)

        scope = {**scope, "headers": [(k, v) for k, v in scope["headers"] if k.lower() != b"content-length"]
                 + [(b"content-length", str(len(raw)).encode())]}
        held = Counter([key] if key is not None else [])
        if held and key not in self.running and len(self.running) >= self.limit:
            return await _respond(send, 429, f"{self.limit} distinct stacks are running; retry shortly")
        self.running += held
        try:
            await self.app(scope, replay, disclose)
        finally:
            self.running -= held  # drops stacks that reach zero
