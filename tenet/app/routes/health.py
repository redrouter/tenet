from fastapi import APIRouter

from tenet import __version__

router = APIRouter()


@router.get("/health")
def health():
    from tenet.engine.load import pick_device

    return {"ok": True, "version": __version__, "device": pick_device("auto").type}
