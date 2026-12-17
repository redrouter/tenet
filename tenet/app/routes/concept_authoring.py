"""Define a behavior from a sentence, an upload or marked transcripts.

These call the same functions as `tenet concept generate|accept|import`. Drafts live in the workspace
concepts folder as `<name>.json` with status `draft`; the concept list shows them as invalid with code
`concept_draft` until every pair is accepted. The local writer needs a loaded model, so the web app runs it
as a job (`POST /api/jobs` with the CLI argv) instead.
"""

import os
import shutil
import tempfile
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, StrictStr
from starlette.concurrency import run_in_threadpool

import tenet.concepts.generate as gen
from tenet.app.routes.workspace import failure, upload, workspace
from tenet.app.workspace import concept_document
from tenet.concepts import list_concepts
from tenet.concepts.importers import import_pairs, import_transcripts
from tenet.concepts.io import dumps
from tenet.concepts.schema import ConceptError

router = APIRouter()


class Generation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    description: StrictStr = Field(min_length=1, max_length=500)
    name: StrictStr
    title: StrictStr | None = None
    pairs: int = Field(default=32, ge=1, le=1000)
    writer: Literal["local", "openai"]
    model: StrictStr | None = None
    base_url: StrictStr | None = None
    intent: Literal["induce", "suppress"] = "induce"


class Review(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ids: list[StrictStr] | None = None  # None accepts every pair not rejected.
    reject: list[StrictStr] = []


def _draft_path(request, name):
    if name in list_concepts():
        raise ConceptError("Bundled name collision", code="bundled_name_conflict")
    return workspace(request).path("concepts", name + ".json")


@router.post("/concepts/generate")
def generate(request: Request, body: Generation):
    try:
        gen.check_description(body.description)
        if body.writer == "local":
            argv = ["concept", "generate", body.description, "--writer", "local", "--pairs", str(body.pairs),
                    "--out", str(_draft_path(request, body.name)), "--name", body.name, "--intent", body.intent]
            raise HTTPException(409, {"code": "use_job", "argv": argv + (["--model", body.model] if body.model else [])})
        path = _draft_path(request, body.name)
        base_url = os.environ.get("TENET_WRITER_BASE_URL")
        if not base_url or (body.base_url is not None and body.base_url != base_url):
            raise ConceptError("Writer endpoint unavailable or differs from server configuration",
                               code="writer_unavailable", exit_code=2)
        writer = gen.OpenAIWriter(base_url, body.model)
        pack, report = gen.generate_pack(body.description, body.pairs, writer, name=body.name, title=body.title, intent=body.intent)
        workspace(request).save("concepts", path.name, gen.dumps_draft(pack).encode())
        return {"status": "draft", "name": pack.name, **report, "generator": pack.generator.model_dump(mode="json")}
    except (ValueError, OSError, ConceptError) as exc:
        raise failure(exc) from None


@router.get("/concepts/drafts/{name}")
def draft(request: Request, name: str):
    try:
        return gen.load_draft(_draft_path(request, name)).model_dump(mode="json")
    except (ValueError, OSError, ConceptError) as exc:
        raise failure(exc) from None


@router.post("/concepts/drafts/{name}/accept")
def accept_draft(request: Request, name: str, body: Review):
    try:
        path = _draft_path(request, name)
        result, report = gen.accept(gen.load_draft(path), body.ids, body.reject)
        accepted = report["status"] == "accepted"
        temporary = path.with_name(f".{path.name}.tmp")  # Never listed: not a .json name.
        temporary.write_text(dumps(result) if accepted else gen.dumps_draft(result), encoding="utf-8")
        os.replace(temporary, path)
        return {**report, "concept": concept_document(result) if accepted else None}
    except (ValueError, OSError, ConceptError) as exc:
        raise failure(exc) from None


@router.post("/concepts/import/{kind}")
async def import_kind(request: Request, kind: Literal["pairs", "transcripts"], name: str, title: str,
                      language: str = "en", licence: str = "user-provided"):
    store = workspace(request)

    def save(filename, data):
        suffix = Path(filename or "").suffix.lower()
        if suffix not in (allowed := {".csv", ".jsonl", ".ndjson"} if kind == "pairs" else {".jsonl", ".ndjson"}):
            raise HTTPException(422, {"code": "invalid_format", "allowed": sorted(allowed)})
        try:
            target = _draft_path(request, name)
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / ("upload" + suffix)
                with path.open("wb") as stream:
                    shutil.copyfileobj(data, stream, 64 << 10)
                importer = import_pairs if kind == "pairs" else import_transcripts
                concept, report = importer(path, name=name, title=title, language=language, licence=licence)
            store.save("concepts", target.name, dumps(concept).encode())
            return {"valid": True, "report": report, "concept": concept_document(concept), "saved": True}
        except (ValueError, OSError, ConceptError) as exc:
            raise failure(exc) from None

    async with upload(request, 8 << 20) as (filename, data):
        return await run_in_threadpool(save, filename, data)
