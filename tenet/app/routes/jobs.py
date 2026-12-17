import asyncio
import json
from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictStr

from tenet.app.jobs import TERMINAL

router = APIRouter()


class Confirmation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    confirm_download: StrictBool = False


class Submission(Confirmation):
    argv: list[StrictStr] = Field(min_length=1)
    label: StrictStr | None = None


def option(argv, flag):
    """Match argparse's last value for either spelling of a store option."""
    for i in reversed(range(len(argv))):
        if argv[i].startswith(flag + "="):
            return argv[i].partition("=")[2]
        if argv[i] == flag and i + 1 < len(argv):
            return argv[i + 1]


def eval_downloads(argv):
    from tenet.cli.commands import eval as evaluation
    from tenet.cli.main import Parser, UsageError
    from tenet.eval.judge_downloads import missing_judges

    # Use the CLI parser for repeatable roles and the offline report subcommand.
    parser = Parser(prog="tenet")
    evaluation.register(parser.add_subparsers())
    try:
        args = parser.parse_args(argv)
    except UsageError:
        return []  # Invalid CLI invocations cannot start an evaluation.
    if args.handler is evaluation.run and not args.suite:
        return missing_judges(evaluation.selected_judges(args.judge))
    return []


def parity_download(argv, name):
    from tenet.cli.commands.quant_parity import MODEL_ACTIONS, REFERENCE
    from tenet.engine.catalog import cached_bytes, download_required
    from tenet.engine.models import get_spec
    from tenet.engine.runtime_files import RUNTIME_FILES

    action = next((arg for arg in argv[1:] if arg not in {"--quiet", "--json"}), None)
    if action not in MODEL_ACTIONS:
        return None
    if action == "measure" and (checkpoint := option(argv, "--checkpoint")):
        repo, _, revision = checkpoint.partition("@")
        # A checkpoint replaces the base. Unknown pins have no offline size manifest.
        files = RUNTIME_FILES.get((repo, revision))
        remaining = files.download_bytes - cached_bytes(repo, revision, files.sizes) if files else None
        if remaining == 0:
            return None
        return {"code": "download_required", "model": repo, "repo": repo, "revision": revision,
                "download_bytes": remaining}
    name = name or REFERENCE
    if action != "ingest":
        return download_required(name)
    try:
        spec = get_spec(name, for_steering=False)
    except KeyError:
        return None
    sizes = RUNTIME_FILES[spec.hf_repo, spec.revision].sizes
    tokenizer = {k: v for k, v in sizes.items() if k.startswith(("tokenizer", "chat_template"))}
    remaining = sum(tokenizer.values()) - cached_bytes(spec.hf_repo, spec.revision, tokenizer)
    if remaining:
        return {"code": "download_required", "model": f"{spec.name} tokenizer", "repo": spec.hf_repo,
                "revision": spec.revision, "download_bytes": remaining}


async def require_downloaded(argv, *, confirmed=False):
    from tenet.engine.catalog import download_required

    argv = argv[:argv.index("--")] if "--" in argv else argv
    if not argv or "--help" in argv or "-h" in argv:
        return
    name = option(argv, "--model")
    if argv[0] == "quant-parity":
        if not confirmed and (detail := await asyncio.to_thread(parity_download, argv, name)):
            raise HTTPException(409, detail)
        return
    if not name or argv[0] == "bench" or (argv[0] == "concept" and option(argv, "--writer") != "local"):
        return
    if (argv[0] == "extract" and "--list" in argv) or (argv[0] == "serve-vllm" and "--dry-run" in argv):
        return
    cache_only = argv[0] in {"eval", "tune", "inspect"}
    if cache_only or not confirmed:
        detail = await asyncio.to_thread(download_required, name)
        if detail:
            if cache_only:
                detail = {**detail, "code": "model_not_downloaded"}
            raise HTTPException(409, detail)
    if argv[0] == "eval" and not confirmed:
        judges = await asyncio.to_thread(eval_downloads, argv)
        if judges:
            raise HTTPException(409, {"code": "download_required", "model": "evaluation judges",
                                      "judges": judges, "download_bytes": sum(j["download_bytes"] for j in judges)})


def manager(request):
    return request.app.state.jobs


def lookup(request, job_id):
    job = manager(request).jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "Unknown job")
    return job


@router.get("/jobs")
async def jobs(request: Request, limit: Annotated[int, Query(ge=1, le=1000)] = 100):
    values = sorted(manager(request).jobs.values(), key=lambda j: j["created"], reverse=True)
    return {"jobs": values[:limit]}


@router.post("/jobs")
async def submit(request: Request, submission: Submission):
    await require_downloaded(submission.argv, confirmed=submission.confirm_download)
    try:
        return await manager(request).submit(submission.argv, submission.label)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except (OSError, RuntimeError) as exc:
        raise HTTPException(503, str(exc)) from exc


@router.get("/jobs/{job_id}")
async def get_job(request: Request, job_id: str):
    return lookup(request, job_id)


@router.post("/jobs/{job_id}/cancel")
async def cancel(request: Request, job_id: str):
    return await manager(request).cancel(lookup(request, job_id))


@router.post("/jobs/{job_id}/requeue")
async def requeue(request: Request, job_id: str, body: Confirmation | None = None):
    job = lookup(request, job_id)
    await require_downloaded(job["argv"], confirmed=body is not None and body.confirm_download)
    try:
        return manager(request).requeue(job)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc


@router.get("/jobs/{job_id}/result")
async def result(request: Request, job_id: str):
    job = lookup(request, job_id)
    if job["state"] not in TERMINAL:
        raise HTTPException(409, "Job has not finished")
    try:
        return json.loads((manager(request).folder(job) / "stdout.json").read_text())
    except (OSError, ValueError) as exc:
        raise HTTPException(409, "Command did not produce a JSON envelope") from exc


@router.get("/jobs/{job_id}/events")
async def events(request: Request, job_id: str):
    job = lookup(request, job_id)
    header = request.headers.get("last-event-id", "0")
    try:
        offset = int(header)
        if offset < 0:
            raise ValueError
    except ValueError:
        raise HTTPException(400, "Last-Event-ID must be a nonnegative event number") from None

    async def stream():
        count = 0
        with (manager(request).folder(job) / "events.jsonl").open() as log:
            while True:
                if await request.is_disconnected():
                    return
                line = log.readline()
                if line:
                    count += 1
                    if count > offset:
                        yield f"id: {count}\ndata: {line.strip()}\n\n"
                elif job["state"] in TERMINAL and job_id not in manager(request).processes:
                    return
                else:
                    yield ": keep-alive\n\n"
                    await asyncio.sleep(0.1)

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
