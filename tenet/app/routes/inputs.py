"""Workspace prompt lists and distillation pools. Only metadata leaves these routes."""

from tempfile import NamedTemporaryFile

from fastapi import APIRouter, HTTPException, Request
from starlette.concurrency import run_in_threadpool

from tenet.app.uploads import upload
from tenet.concepts.registry import harmless_set_names, load_harmless_set, parse_prompt_list
from tenet.distill import read_pool

from .workspace import INPUT_UPLOAD_LIMIT, workspace

router = APIRouter()
KINDS = {"prompt-list": ("prompts", ".json"), "training-pool": ("pools", ".jsonl")}


def workspace_entry(kind, path):
    return {"kind": kind, "name": path.name, "source": "workspace", "value": str(path)}


@router.get("/inputs")
def inputs(request: Request):
    store = workspace(request)
    entries = []
    try:
        for kind, (folder, suffix) in KINDS.items():
            for name in store.names(folder, suffix):
                if store.valid_name(name):
                    entries.append(workspace_entry(kind, store.path(folder, name)))
    except (OSError, ValueError):
        raise HTTPException(422, {"code": "invalid_workspace"}) from None
    for name in harmless_set_names():
        bundled = load_harmless_set(name)
        entries.append({"kind": "prompt-list", "name": name, "source": "bundled",
                        "value": f"bundled:{name}", "language": bundled.language, "count": len(bundled.items)})
    return {"inputs": entries}


def save_input(store, kind, filename, stream):
    folder, suffix = KINDS[kind]
    if not filename or not filename.endswith(suffix):
        raise HTTPException(422, {"code": "invalid_name"})
    try:
        store.path(folder, filename)
    except ValueError:
        raise HTTPException(422, {"code": "invalid_path"}) from None

    data = stream.read()  # upload() bounded the complete request before this worker started.
    try:
        text = data.decode("utf-8")
        if kind == "prompt-list":
            counts = {"count": len(parse_prompt_list(text, "harmless"))}
        else:
            if "\x00" in text:  # json.loads(bytes) in read_pool also recognizes UTF-16/32.
                raise ValueError("Expected UTF-8 JSONL")
            # read_pool consumes a path. Validate privately before creating any workspace entry.
            with NamedTemporaryFile() as tmp:
                tmp.write(data)
                tmp.flush()
                pool = read_pool(tmp.name)
            counts = {"counts": {"target": len(pool.target), "benign": len(pool.benign)}}
    except UnicodeDecodeError:
        raise HTTPException(422, {"code": "invalid_encoding"}) from None
    except (ValueError, RecursionError):
        raise HTTPException(422, {"code": "invalid_input"}) from None

    try:
        path = store.save(folder, filename, data)
    except FileExistsError:
        raise HTTPException(409, {"code": "already_exists"}) from None
    except (ValueError, NotADirectoryError):
        raise HTTPException(422, {"code": "invalid_path"}) from None
    return {"input": {**workspace_entry(kind, path), **counts}}


@router.post("/inputs/{kind}")
async def import_input(kind: str, request: Request):
    store = workspace(request)
    if kind not in KINDS:
        raise HTTPException(422, {"code": "invalid_kind"})
    try:
        async with upload(request, INPUT_UPLOAD_LIMIT) as (filename, stream):
            return await run_in_threadpool(save_input, store, kind, filename, stream)
    except HTTPException as exc:
        if isinstance(exc.detail, dict):
            raise
        code = "too_large" if exc.status_code == 413 else "invalid_upload"
        raise HTTPException(exc.status_code, {"code": code}) from None
