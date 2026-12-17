"""Manage the app's one shared base model."""

import argparse
import asyncio

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, StrictBool, StrictStr

from tenet.app.routes.devices import devices as device_inventory

router = APIRouter()


class Load(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model: StrictStr
    device: StrictStr = "auto"
    confirm_download: StrictBool = False


@router.get("/engine")
def describe(request: Request):
    from tenet.engine.catalog import list_models

    devices = device_inventory()
    return {**request.app.state.engine.status(), "models": list_models(devices=devices), "devices": devices}


@router.post("/engine/load", status_code=202)
async def load(request: Request, body: Load):
    from tenet.engine import catalog
    from tenet.engine.devices import DeviceUnavailable, parse_device, pick_device
    from tenet.engine.models import ModelNotValidated, get_spec

    current = request.app.state.engine
    current.check_idle()
    try:
        spec = get_spec(body.model, for_steering=True)
        device = parse_device(body.device)
        pick_device(device)
    except (KeyError, ModelNotValidated, argparse.ArgumentTypeError, DeviceUnavailable) as exc:
        raise HTTPException(422, catalog.error_summary(exc)[2]) from None
    workspace = getattr(request.app.state, "workspace", None)
    if workspace is None:
        raise HTTPException(409, "No workspace is configured for steering files")
    detail = await asyncio.to_thread(catalog.download_required, spec.name)
    if detail and not body.confirm_download:
        raise HTTPException(409, detail)
    files = workspace.directory("files")
    files.mkdir(parents=True, exist_ok=True)
    current.start_load(spec, device, files, cached=detail is None)
    return await asyncio.to_thread(describe, request)


@router.post("/engine/unload")
async def unload(request: Request):
    await request.app.state.engine.unload()
    return await asyncio.to_thread(describe, request)


@router.post("/engine/reload-files")
async def reload_files(request: Request):
    return await request.app.state.engine.reload_files()
