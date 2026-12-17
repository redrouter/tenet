"""Serve the built leaderboard JSON (`tenet board build`) to the app, read-only.

The workspace's `board/leaderboard.json` wins over the repository's `site/dist/leaderboard.json`.
Every row is re-validated as an aggregate-only submission, so the app never serves free text.
"""

import json
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from pydantic import ValidationError

from tenet.eval.board.schema import TRACKS, Submission
from tenet.eval.board.store import leaderboard

router = APIRouter()

REPOSITORY_BOARD = Path(__file__).resolve().parents[3] / "site" / "dist" / "leaderboard.json"
MAX_BYTES = 64 << 20


def candidates(request):
    workspace = getattr(request.app.state, "workspace", None)
    if workspace is not None:
        yield "workspace", workspace.root / "board" / "leaderboard.json"
    yield "repository", REPOSITORY_BOARD


def load(path, *, repository=False):
    if path.is_symlink() or path.stat().st_size > MAX_BYTES:
        raise ValueError("Board file must be a regular file under 64 MiB")
    data = json.loads(path.read_text())
    if data.get("schema_version") != "tenet.board.dataset/1" or not isinstance(data.get("groups"), list):
        raise ValueError("Unknown board schema")
    entries = []
    for group in data["groups"]:
        for row in group["entries"]:
            entry = Submission.model_validate_json(json.dumps(row["submission"]))
            entries.append(entry)
    # Only the repository build is a trusted source of maintainer-approved tiers.
    approved = [e.submission_id for e in entries] if repository else ()
    canonical = leaderboard(entries, trusted_verified=approved)
    if json.dumps(canonical["groups"], sort_keys=True) != json.dumps(data["groups"], sort_keys=True):
        raise ValueError("Board grouping or ranks do not match its submissions")
    return canonical


@router.get("/board")
def board(request: Request):
    for source, path in candidates(request):
        if path.is_file():
            try:
                return {"source": source, "board": load(path, repository=source == "repository")}
            except (OSError, ValueError, KeyError, TypeError, AttributeError, ValidationError):
                # Never echo board contents; the operator can run `tenet board build` again.
                raise HTTPException(422, f"The {source} leaderboard file is not a valid board build") from None
    return {"source": None, "board": {"schema_version": "tenet.board.dataset/1", "tracks": TRACKS, "groups": []}}
