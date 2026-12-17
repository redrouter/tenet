"""Inference status for the Workbench: GET /api/inference."""

from fastapi import APIRouter, Request

from tenet.app.inference import OFF

router = APIRouter()


@router.get("/inference")
def inference(request: Request):
    """{enabled, model, revision, device, files_dir, files, skipped}; files are registered names."""
    state = getattr(request.app.state, "inference", None)
    return OFF if state is None else state.describe()
