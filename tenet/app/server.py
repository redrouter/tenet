"""ASGI application. Run with uvicorn's default 127.0.0.1 binding.

Programmatic serving should use HOST; create_app does not open a listening socket.
"""

import hmac
import importlib
import pkgutil
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

from tenet import __version__
from tenet.app import routes
from tenet.app.engine import Engine
from tenet.app.jobs import JobManager

HOST = "127.0.0.1"
_UNCONFIGURED_WORKSPACE = object()
WEB_DIST = Path(__file__).resolve().parents[2] / "web" / "dist"
WEB_PACKAGE_JSON = WEB_DIST.parent / "package.json"
PACKAGE_WEB_DIST = Path(__file__).resolve().parent / "dist"


def create_app(runs_dir="runs", token=None, *, workers=1, allowed_hosts=None,
               workspace_dir=_UNCONFIGURED_WORKSPACE):
    """Create the local app with optional bearer authentication and workspace.

    Omit workspace_dir to leave workspace routes unavailable. An explicit None
    selects Workspace's environment/default path, as used by the CLI launcher.
    """
    if token == "":
        raise ValueError("token must not be empty")
    manager = JobManager(runs_dir, workers)

    @asynccontextmanager
    async def lifespan(app):
        try:
            await manager.start()
            await app.state.engine.startup()
            yield
        finally:
            await app.state.engine.shutdown()
            await manager.close()

    app = FastAPI(title="Tenet", version=__version__, lifespan=lifespan)
    app.state.jobs = manager
    # /v1 is always mounted; it serves the loaded model or answers 503 JSON.
    app.state.engine = Engine(app, token)
    app.router.routes.insert(0, app.state.engine.route)
    if workspace_dir is not _UNCONFIGURED_WORKSPACE:
        from tenet.app.workspace import Workspace

        app.state.workspace = Workspace(workspace_dir)

    @app.middleware("http")
    async def authenticate(request: Request, call_next):
        if request.url.path == "/api" or request.url.path.startswith("/api/"):
            if request.method not in {"GET", "HEAD", "OPTIONS"}:
                origin = request.headers.get("origin")
                expected = (request.url.scheme, request.url.netloc)
                try:
                    supplied_origin = urlsplit(origin) if origin else None
                except ValueError:
                    return JSONResponse({"detail": "Invalid Origin"}, status_code=403)
                if (request.headers.get("sec-fetch-site") == "cross-site" or
                        (supplied_origin is not None and
                         (supplied_origin.scheme, supplied_origin.netloc) != expected)):
                    return JSONResponse({"detail": "Same-origin request required"}, status_code=403)
        if token is not None and (request.url.path == "/api" or
                                  request.url.path.startswith("/api/")):
            supplied = request.headers.get("authorization", "")
            if not hmac.compare_digest(supplied.encode(), f"Bearer {token}".encode()):
                return JSONResponse({"detail": "Bearer token required"}, status_code=401,
                                    headers={"WWW-Authenticate": "Bearer"})
        return await call_next(request)

    app.add_middleware(TrustedHostMiddleware, allowed_hosts=(
        ["127.0.0.1", "localhost", "[::1]"] if allowed_hosts is None else allowed_hosts))

    for module in sorted(pkgutil.iter_modules(routes.__path__), key=lambda item: item.name):
        if not module.name.startswith("_"):
            route_module = importlib.import_module(f"{routes.__name__}.{module.name}")
            app.include_router(route_module.router, prefix="/api")

    candidates = [PACKAGE_WEB_DIST]
    if WEB_PACKAGE_JSON.is_file():
        candidates.insert(0, WEB_DIST)
    dist = next((p.resolve() for p in candidates
                 if (p / "index.html").is_file()), None)

    missing_assets = ("Web UI assets are missing. Reinstall the release wheel with "
                      "pip install --force-reinstall 'tenet-steer[app]', or in a checkout "
                      "run: cd web && npm ci && npm run build")
    if dist is None:
        print(missing_assets, file=sys.stderr)

    @app.get("/{path:path}", include_in_schema=False)
    async def frontend(path: str):
        if path == "api" or path.startswith("api/"):
            raise HTTPException(404, "Unknown API route")
        if dist is None:
            raise HTTPException(503, missing_assets)
        candidate = (dist / path).resolve()
        if not candidate.is_relative_to(dist):
            raise HTTPException(404, "Not found")
        if path.startswith("assets/") and not candidate.is_file():
            raise HTTPException(404, "Asset not found")
        return FileResponse(candidate if candidate.is_file() else dist / "index.html")

    return app
