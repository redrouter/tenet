"""Live device inventory for the Workbench."""

from fastapi import APIRouter

from tenet.engine.devices import auto_device, list_devices

router = APIRouter()


@router.get("/devices")
def devices():
    return {"auto": auto_device(), "devices": list_devices()}
