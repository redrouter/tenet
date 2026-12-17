"""Mount the OpenAI-compatible chat server from tenet.serve on the app's origin.

The app loads one model and hands that same object to tenet.serve, so the
Workbench, the prompt grid and any OpenAI client share one copy of the weights
and one serialized generation worker. Only `/v1/...` is exposed; registry
hot-load routes stay unmounted. The rules match `/api`: the bearer token (when
set) and, for state-changing requests, a same-origin check.
"""

from copy import copy
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

from starlette.requests import Request
from starlette.responses import JSONResponse

PREFIX = "/v1"


@dataclass
class Inference:
    """What GET /api/inference reports. `registry` belongs to the serve worker."""

    model: str
    revision: str | None
    device: str
    files_dir: Path
    registry: object
    skipped: list[dict[str, str]] = field(default_factory=list)
    # True when the workspace files folder is the registry and can be rescanned.
    shared: bool = False

    def reload(self):
        self.skipped = admit_files(self.registry, self.files_dir)
        return self.describe()

    def describe(self):
        files = [{"name": alias, "kind": "profile" if entry.source.suffix == ".json" else "file",
                  "source": entry.source.name,
                  "files": [{"label": label, "behavior_digest": item.file.digests.behavior_digest,
                             "multiplier": item.multiplier} for label, item in zip(entry.labels, entry.items)]}
                 for alias, entry in sorted(self.registry.entries.items())]
        return {"enabled": True, "model": self.model, "revision": self.revision,
                "device": self.device, "files_dir": str(self.files_dir), "files": files, "skipped": self.skipped}


OFF = {"enabled": False, "model": None, "revision": None, "device": None, "files_dir": None, "files": [], "skipped": []}


def _guard(child):
    """Restore the full path for the child app and apply the /api origin rule."""

    async def app(scope, receive, send):
        if scope["type"] == "http":
            request = Request(scope)
            origin = request.headers.get("origin")
            try:
                parts = urlsplit(origin) if origin else None
            except ValueError:
                parts = urlsplit("invalid:")
            foreign = parts is not None and (parts.scheme, parts.netloc) != (request.url.scheme, request.url.netloc)
            if request.method not in {"GET", "HEAD", "OPTIONS"} and (
                    foreign or request.headers.get("sec-fetch-site") == "cross-site"):
                await JSONResponse({"detail": "Same-origin request required"}, status_code=403)(scope, receive, send)
                return
            scope = {**scope, "root_path": scope.get("app_root_path", "")}
        await child(scope, receive, send)

    return app


def admit_files(registry, files_dir):
    """Revalidate every file and profile on the worker, then publish the new entries."""
    from tenet.format.errors import TenetFormatError

    # Reuse the base binding and compiled cache, but keep listings complete during the scan.
    fresh = copy(registry)
    fresh.entries = {}
    skipped = []
    for path in sorted(files_dir.glob("*.tenet.safetensors")) + sorted(files_dir.glob("*.json")):
        try:
            fresh.load(path.name)
        except (ValueError, OSError, TenetFormatError) as exc:
            skipped.append({"source": path.name, "reason": getattr(exc, "code", "invalid_registry_file")})
    registry.entries, registry.actual = fresh.entries, fresh.actual
    registry.cache.clear()  # Also invalidate when no files survived.
    return skipped


def build(loaded, files_dir, *, token=None, max_files=4, shared_workspace=False):
    """Create the serve child for `loaded` with `files_dir` as its registry."""
    from tenet.serve.app import create_app as serve_app

    files_dir = Path(files_dir)
    skipped = []
    if shared_workspace:
        # Start empty, then admit each workspace file independently. Explicit
        # directories retain the server's strict startup behavior.
        with TemporaryDirectory() as empty:
            child = serve_app(loaded, empty, token=token, max_files=max_files)
        registry = child.state.registry
        registry.root = files_dir.resolve(strict=True)
        skipped = admit_files(registry, files_dir)
    else:
        child = serve_app(loaded, files_dir, token=token, max_files=max_files)
    return child, Inference(loaded.spec.name, loaded.spec.revision, str(loaded.device),
                            files_dir.resolve(), child.state.registry, skipped, shared_workspace)


def mount(app, loaded, files_dir, *, token=None, max_files=4, shared_workspace=False):
    """Serve `loaded` at /v1 on `app`, with `files_dir` as the steering registry."""
    return app.state.engine.attach(loaded, files_dir, token=token, max_files=max_files,
                                   shared_workspace=shared_workspace)
