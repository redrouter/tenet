"""Workspace metadata and validated imports; no model execution."""

import json
import os
import shutil
import tempfile
from pathlib import Path

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool

from tenet.app.uploads import upload
from tenet.app.workspace import validation_report
from tenet.concepts.schema import ConceptError
from tenet.format.audit import audit_file
from tenet.format.container import MAX_FILE_BYTES
from tenet.format.errors import TenetFormatError
from tenet.format.io import EXTENSION, read_file
from tenet.format.validate import check_bytes

router = APIRouter()
INPUT_UPLOAD_LIMIT = 8 << 20


def workspace(request):
    if not hasattr(request.app.state, "workspace"):
        raise HTTPException(503, "workspace not configured")
    return request.app.state.workspace


def failure(exc):
    if isinstance(exc, (ConceptError, FileExistsError)):
        report = validation_report(exc)
        status = 404 if report["code"] == "not_found" else 409 if report["code"] in {"already_exists", "bundled_name_conflict"} else 422
        return HTTPException(status, report)
    if isinstance(exc, FileNotFoundError) or getattr(exc, "code", None) == "not_found":
        return HTTPException(404, "Unknown workspace artifact")
    # Import errors can contain user-supplied fields; never echo uploaded text.
    return HTTPException(422, "Invalid artifact, name or workspace configuration")


@router.get("/workspace")
def configuration(request: Request):
    """Pin job and copy-command paths to the app's configured workspace."""
    return {"root": str(workspace(request).root), "runs_root": str(request.app.state.jobs.root.resolve())}


@router.get("/concepts")
def concepts(request: Request):
    try:
        return {"concepts": workspace(request).concepts()}
    except (ValueError, OSError, ConceptError) as exc:
        raise failure(exc) from None


@router.post("/concepts/import")
async def import_concept(request: Request, name: str, title: str, kind: str = "pairs",
                         language: str = "en", licence: str = "user-provided"):
    store = workspace(request)

    def save(filename, data):
        suffix = Path(filename or "").suffix.lower()
        if suffix not in {".csv", ".jsonl", ".ndjson"}:
            raise HTTPException(422, "Use CSV or JSONL pairs, or JSONL marked transcripts")
        try:
            with tempfile.TemporaryDirectory() as folder:
                store.path("concepts", filename)
                path = Path(folder) / filename
                with path.open("wb") as stream:
                    shutil.copyfileobj(data, stream, 64 << 10)
                return store.import_concept(path, name=name, title=title,
                    kind=kind, language=language, licence=licence)
        except (ValueError, OSError, ConceptError) as exc:
            raise failure(exc) from None

    async with upload(request, INPUT_UPLOAD_LIMIT) as (filename, data):
        return await run_in_threadpool(save, filename, data)


@router.get("/concepts/{name}")
def concept(request: Request, name: str):
    try:
        return workspace(request).document(name, include_items=True)
    except (ValueError, OSError, ConceptError) as exc:
        raise failure(exc) from None


def file_path(request, name):
    if not name.endswith(EXTENSION):
        raise ValueError("Expected .tenet.safetensors")
    return workspace(request).path("files", name)


def file_summary(name, file):
    m = file.manifest
    return {"name": name, "behavior_digest": m.digests.behavior_digest,
            "binding": m.binding.model_dump(mode="json"),
            "ops": [{"id": op.id, "kind": op.kind, "site": op.site, "layers": op.layers,
                     "default_strength": op.strength.default,
                     "range": [op.strength.min if op.strength.min is not None else op.strength.default,
                               op.strength.max if op.strength.max is not None else op.strength.default]}
                    for op in m.ops]}


@router.get("/files")
def files(request: Request):
    try:
        out = []
        for name in workspace(request).names("files", EXTENSION):
            try:
                out.append(file_summary(name, read_file(file_path(request, name))))
            except (ValueError, OSError, TenetFormatError) as exc:
                out.append({"name": name, "valid": False,
                            "error_code": getattr(exc, "code", "invalid_artifact")})
        return {"files": out}
    except (ValueError, OSError, TenetFormatError) as exc:
        raise failure(exc) from None


@router.post("/files/upload")
async def upload_file(request: Request, name: str | None = Query(default=None)):
    store = workspace(request)

    def save(filename, stream):
        target = name or filename
        try:
            if not target:
                raise ValueError("A filename is required")
            file_path(request, target)
            # The validator currently consumes bytes; materialize once, only in
            # the worker, and never read beyond the format's own cap.
            data = stream.read(MAX_FILE_BYTES + 1)
            if len(data) > MAX_FILE_BYTES:
                raise HTTPException(413, "Upload too large")
            checked = check_bytes(data)
            checked.report.raise_for_errors()
            store.save("files", target, data)
            return {"valid": True, "file": file_summary(target, checked)}
        except (ValueError, OSError, TenetFormatError) as exc:
            raise failure(exc) from None

    async with upload(request, MAX_FILE_BYTES + (1 << 20)) as (filename, data):
        return await run_in_threadpool(save, filename, data)


IMPORT_BODY_LIMIT = 4 << 10


def coded(status, code, message):
    """Fixed codes and messages only; request text is never echoed."""
    return HTTPException(status, {"code": code, "message": message})


async def import_body(request):
    data = b""
    async for chunk in request.stream():
        data += chunk
        if len(data) > IMPORT_BODY_LIMIT:
            raise HTTPException(413, "Request body too large")
    try:
        body = json.loads(data)
    except (ValueError, UnicodeDecodeError, RecursionError):
        body = None
    if not isinstance(body, dict) or not isinstance(body.get("name"), str):
        raise HTTPException(422, 'Expected a JSON body {"name": <registered name>}')
    return body["name"]


def read_registered(source, root):
    """Bytes of a served file that is still a plain file inside the registry directory."""
    if source.is_symlink() or not source.resolve(strict=True).is_relative_to(root):
        raise OSError("registered source moved")
    # O_NOFOLLOW closes the gap between the check above and the read.
    with open(os.open(source, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)), "rb") as stream:
        return stream.read(MAX_FILE_BYTES + 1)


@router.post("/files/import-registered")
async def import_registered(request: Request):
    """Copy a file served by the mounted model server into the workspace."""
    inference = getattr(request.app.state, "inference", None)
    alias = await import_body(request)
    # The alias is only a dictionary key; the path is the registry entry's own source.
    entry = inference.registry.entries.get(alias) if inference is not None else None
    if entry is None:
        raise HTTPException(404, "Unknown registered file")
    if entry.source.suffix == ".json" or len(entry.items) != 1:
        raise coded(422, "profile_not_importable", "Profiles combine several files; import a single file")
    store = workspace(request)
    admitted = entry.items[0].file.digests
    changed = coded(409, "registered_file_changed", "The served file no longer matches what the server admitted")

    def existing(target):
        # A symlink or unreadable occupant is a conflict; it is never read or written through.
        try:
            current = read_file(file_path(request, target))
        except (ValueError, OSError, TenetFormatError):
            current = None
        if current is None or current.manifest.digests.behavior_digest != admitted.behavior_digest:
            raise coded(409, "workspace_name_conflict", "The workspace holds a different file under this name")
        return {"imported": False, "file": file_summary(target, current)}

    def copy():
        target = entry.source.name
        if not target.endswith(EXTENSION) or not store.valid_name(target):
            raise coded(422, "name_not_importable", "The served file's name is not a valid workspace filename")
        try:
            path = store.directory("files") / target
        except (ValueError, OSError) as exc:
            raise failure(exc) from None
        # The workspace is checked first: a copy made earlier stays the answer
        # even after the served file is rebuilt or removed.
        if os.path.lexists(path):
            return existing(target)
        try:
            data = read_registered(entry.source, inference.registry.root)
            if len(data) > MAX_FILE_BYTES:
                raise changed
            checked = check_bytes(data)
            checked.report.raise_for_errors()
        except (ValueError, OSError, TenetFormatError):
            raise changed from None
        digests = checked.manifest.digests
        if (digests.behavior_digest, digests.content_digest) != (admitted.behavior_digest, admitted.content_digest):
            raise changed
        try:
            store.save("files", target, data)
        except FileExistsError:
            return existing(target)
        except (ValueError, OSError) as exc:
            raise failure(exc) from None
        return {"imported": True, "file": file_summary(target, checked)}

    return await run_in_threadpool(copy)


@router.get("/files/{name}/download")
def download(request: Request, name: str):
    try:
        path = file_path(request, name)
        read_file(path)  # Fail closed if a local operator replaced the file.
        return FileResponse(path, media_type="application/octet-stream", filename=name)
    except (ValueError, OSError, TenetFormatError) as exc:
        raise failure(exc) from None


@router.get("/files/{name}")
def file(request: Request, name: str):
    try:
        checked = read_file(file_path(request, name))
        return {"manifest": checked.manifest.model_dump(mode="json"),
                "audit": audit_file(checked).data}
    except (ValueError, OSError, TenetFormatError) as exc:
        raise failure(exc) from None
