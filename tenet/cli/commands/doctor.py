"""Local environment inspection: no network requests or model loading."""

import importlib.metadata
import platform
import shutil
import sys
from pathlib import Path

from tenet.cli import Result


def _extras():
    # Evaluate the distribution's own extra markers instead of keeping a registry.
    from packaging.requirements import Requirement

    dist = importlib.metadata.distribution("tenet-steer")
    result = {}
    for extra in dist.metadata.get_all("Provides-Extra", []):
        requirements = [Requirement(value) for value in dist.requires or []]
        requirements = [
            req
            for req in requirements
            if req.marker
            and req.marker.evaluate({"extra": extra})
            and not req.marker.evaluate({"extra": ""})
        ]
        missing = []
        for req in requirements:
            try:
                version = importlib.metadata.version(req.name)
                if not req.specifier.contains(version, prereleases=True):
                    missing.append(str(req))
            except importlib.metadata.PackageNotFoundError:
                missing.append(str(req))
        result[extra] = {"available": not missing, "missing": missing}
    return result


def register(subparsers):
    parser = subparsers.add_parser(
        "doctor", help="Inspect the local environment without network access"
    )
    parser.set_defaults(handler=run)


def run(args):
    from tenet.engine.devices import list_devices

    inventory = list_devices()
    available = {device["type"] for device in inventory}
    torch_version = None
    torch_error = None
    try:
        import torch

        torch_version = torch.__version__
    except (ImportError, OSError, RuntimeError) as exc:
        torch_error = str(exc)
    # Importing constants uses huggingface_hub's full environment-variable precedence.
    from huggingface_hub.constants import HF_HUB_CACHE

    cache_disk = Path(HF_HUB_CACHE).expanduser()
    while not cache_disk.exists():
        cache_disk = cache_disk.parent

    return Result(
        {
            "python": {"version": platform.python_version(), "executable": sys.executable},
            "torch": {"version": torch_version, "error": torch_error},
            "devices": {kind: kind in available for kind in ("cpu", "cuda", "mps")},
            "device_inventory": inventory,
            "extras": _extras(),
            "disk": {"path": str(Path.cwd()), "free_bytes": shutil.disk_usage(Path.cwd()).free},
            "hugging_face_cache": HF_HUB_CACHE,
            "cache_disk": {
                "path": str(cache_disk),
                "free_bytes": shutil.disk_usage(cache_disk).free,
            },
        }
    )
