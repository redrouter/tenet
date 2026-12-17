"""One live model. Admit /v1 requests only while ready and drain them before closing the worker."""

import asyncio
import gc
import hmac
import logging
import threading
from concurrent.futures import Future
from contextlib import AsyncExitStack, suppress
from dataclasses import dataclass
from datetime import UTC, datetime

from starlette.exceptions import HTTPException
from starlette.responses import JSONResponse
from starlette.routing import Mount

from tenet.app.inference import PREFIX, _guard, build

BUSY = {"downloading", "loading", "unloading"}
log = logging.getLogger(__name__)


def now():
    return datetime.now(UTC).isoformat()


class EngineConflict(HTTPException):
    def __init__(self, detail):
        super().__init__(409, detail)


@dataclass
class Mounted:
    child: object
    inference: object
    stack: AsyncExitStack | None = None


def free_memory():
    import torch
    from fastapi.dependencies import models

    # FastAPI caches callables that close over the child and its model.
    for name, fn in vars(models).items():
        if name.endswith("_cached") and hasattr(fn, "cache_clear"):
            fn.cache_clear()
    gc.collect()
    with suppress(Exception):
        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()
    with suppress(Exception):
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()


async def _in_thread(fn, *args, **kwargs):
    """A daemon thread lets shutdown abandon an outstanding download."""
    future = Future()

    def run():
        if not future.set_running_or_notify_cancel():
            return
        try:
            future.set_result(fn(*args, **kwargs))
        except BaseException as exc:
            log.exception("Engine step failed")
            # Tracebacks can retain a partially loaded model.
            exc.__cause__ = exc.__context__ = None
            future.set_exception(exc.with_traceback(None))

    threading.Thread(target=run, daemon=True, name="tenet-engine").start()
    return await asyncio.wrap_future(future)


def _prepare(name, device, files_dir, token, max_files):
    from tenet.engine import load

    loaded = load.load_model(name, device=device)
    return Mounted(*build(loaded, files_dir, token=token, max_files=max_files, shared_workspace=True))


class Engine:
    def __init__(self, app, token=None):
        self.app, self.token = app, token
        self._off()
        self.current, self.task, self.running = None, None, False
        self.dispatches = set()
        self.route = Mount(PREFIX, app=_guard(self._dispatch))

    def status(self):
        return {"state": self.state, "model": self.model, "device": self.device,
                "revision": self.revision, "error": self.error, "progress": self.progress,
                "started": self.started}

    @property
    def busy(self):
        return self.state in BUSY or (self.task is not None and not self.task.done())

    async def _dispatch(self, scope, receive, send):
        if self.state == "ready":
            # Include body reads, authentication and streaming, even before worker.submit.
            done = asyncio.get_running_loop().create_future()
            self.dispatches.add(done)
            try:
                await self.current.child(scope, receive, send)
            finally:
                self.dispatches.remove(done)
                done.set_result(None)
            return
        if scope["type"] != "http":
            await send({"type": "websocket.close", "code": 1013})
            return
        headers = dict(scope.get("headers") or [])
        supplied = headers.get(b"authorization", b"")
        if self.token is not None and not hmac.compare_digest(supplied, f"Bearer {self.token}".encode()):
            response = JSONResponse({"detail": "Bearer token required"}, status_code=401,
                                    headers={"WWW-Authenticate": "Bearer"})
        else:
            message = "A model is loading" if self.state in {"loading", "downloading"} else "No model is loaded"
            response = JSONResponse({"error": {"message": message, "type": "model_not_loaded",
                                               "state": self.state}}, status_code=503)
        await response(scope, receive, send)

    def _install(self, mounted):
        inference = mounted.inference
        self.current = mounted
        self.app.state.inference = inference
        self.state, self.error, self.progress = "ready", None, None
        self.model, self.revision, self.device = inference.model, inference.revision, inference.device

    async def _enter(self, mounted):
        if self.running and mounted.stack is None:
            stack = AsyncExitStack()
            await stack.enter_async_context(mounted.child.router.lifespan_context(mounted.child))
            mounted.stack = stack

    async def _release(self):
        self.app.state.inference = None
        if self.current is None:
            return
        if self.dispatches:
            await asyncio.wait(self.dispatches)
        if self.current.stack is not None:
            # A disconnected client may still have work running on the executor.
            with suppress(RuntimeError):  # Already shut down.
                await asyncio.wrap_future(self.current.child.state.worker.submit(lambda: None))
            await self.current.stack.aclose()
        self.current = None
        free_memory()

    def _off(self):
        self.state, self.error, self.progress, self.started = "off", None, None, None
        self.model = self.device = self.revision = None

    def attach(self, loaded, files_dir, *, token=None, max_files=4, shared_workspace=False):
        """Mount an already loaded model before the app starts."""
        if self.running:
            raise RuntimeError("The app is running; use POST /api/engine/load")
        if self.current is not None:
            raise RuntimeError("A model is already mounted")
        child, inference = build(loaded, files_dir, token=self.token if token is None else token,
                                 max_files=max_files, shared_workspace=shared_workspace)
        self._install(Mounted(child, inference))
        self.started = now()
        return inference

    def load_blocking(self, name, *, device="auto", files_dir, shared_workspace):
        """Load a registered base and mount it before the app starts."""
        from tenet.engine import load

        loaded = load.load_model(name, device=device)
        return self.attach(loaded, files_dir, shared_workspace=shared_workspace)

    async def startup(self):
        self.running = True
        if self.current is not None:
            await self._enter(self.current)

    async def shutdown(self):
        self.running = False
        if self.task is not None and not self.task.done():
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)
        await self._unload()

    def check_idle(self):
        if self.busy:
            raise EngineConflict("The engine is busy")

    def start_load(self, spec, device, files_dir, *, cached, max_files=4):
        """Begin unloading the current model, downloading and loading `spec` in the background."""
        self.check_idle()
        self.state = "loading" if cached else "downloading"
        self.model, self.revision, self.device = spec.name, spec.revision, device
        self.error, self.started = None, now()
        self.progress = self._progress("load" if cached else "download", spec, device)
        self.task = asyncio.create_task(self._load(spec, device, files_dir, cached, max_files))

    @staticmethod
    def _progress(phase, spec, device, done=None, total=None):
        message = (f"Downloading {spec.hf_repo}" if phase == "download"
                   else f"Loading {spec.name} on {device}")
        return {"phase": phase, "done_bytes": done, "total_bytes": total, "message": message}

    async def _load(self, spec, device, files_dir, cached, max_files):
        from tenet.engine import catalog

        try:
            await self._release()
            if not cached:
                def report(done, total):
                    if self.state == "downloading":
                        self.progress = self._progress("download", spec, device, done, total)

                await _in_thread(catalog.pull, spec.name, progress=report, interval=0.25)
            self.state, self.progress = "loading", self._progress("load", spec, device)
            mounted = await _in_thread(_prepare, spec.name, device, files_dir, self.token, max_files)
            await self._enter(mounted)
            self._install(mounted)
        except asyncio.CancelledError:
            self._fail("Loading was cancelled")
            raise
        except Exception as exc:
            self._fail(catalog.error_summary(exc)[2])
            await self._release()

    def _fail(self, message):
        self.state, self.error, self.progress = "error", message, None

    async def unload(self):
        self.check_idle()
        self.task = asyncio.create_task(self._unload())
        await asyncio.shield(self.task)

    async def _unload(self):
        self.state = "unloading"
        await self._release()
        self._off()

    async def reload_files(self):
        self.check_idle()
        mounted = self.current
        if mounted is None:
            raise EngineConflict("No model is loaded")
        inference = mounted.inference
        if not inference.shared:
            raise EngineConflict("Steering files were fixed at launch with --files")
        self.task = asyncio.wrap_future(mounted.child.state.worker.submit(inference.reload))
        return await asyncio.shield(self.task)
