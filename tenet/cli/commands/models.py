"""Pinned base models: list cache state and sizes, download a pinned revision.

Exit 0 succeeds; 2 usage; 3 unknown or unvalidated model; 5 unavailable (not
downloaded while offline, Hugging Face unreachable or refusing, out of memory);
1 any other failure, including a full disk.
"""

import os
import sys

from tenet.cli import Result, command_group
from tenet.errors import TenetError


def register(subparsers):
    group = command_group(subparsers, "models",
                          help="List and download pinned base models (unknown model: exit 3; offline: exit 5)")
    listing = group.add_parser("list", help="List pinned models: downloaded or not, sizes, fit on the auto device")
    listing.set_defaults(handler=run_list)
    pull = group.add_parser("pull", help="Download a pinned model's revision into the Hugging Face cache "
                                         "(unknown: exit 3; offline or unreachable: exit 5)")
    pull.add_argument("name", help="Registered model name or Hugging Face repo")
    pull.set_defaults(handler=run_pull)


def _size(value):
    return "unknown" if value is None else f"{value / 1e9:.2f} GB"


def run_list(args):
    from tenet.engine.catalog import list_models
    from tenet.engine.devices import auto_device, list_devices

    devices = {"auto": auto_device(), "devices": list_devices()}
    models = list_models(devices=devices)
    total = next((d["total_bytes"] for d in devices["devices"] if d["id"] == devices["auto"]), None)
    lines = [f"Auto device: {devices['auto']} ({_size(total)} total)"]
    for m in models:
        fits = {True: "fits", False: "too large", None: "fit unknown"}[m["fits"]]
        flags = [flag for flag, on in (("downloaded", m["cached"]), ("reference", m["reference"]),
                                       ("recommended", m["recommended"])) if on]
        lines.append(f"{m['name']:<16} download {_size(m['download_bytes'])}, "
                     f"memory estimate {_size(m['memory_estimate_bytes'])}, {fits}"
                     + (f" [{', '.join(flags)}]" if flags else ""))
    data = {"auto_device": devices["auto"], "auto_device_total_bytes": total, "models": models}
    return Result(data, text="\n".join(lines))


def run_pull(args):
    from tenet.app.progress import emit
    from tenet.engine.catalog import announce_download, error_summary, pull

    def progress(done, total):
        message = f"Downloaded {_size(done)} of {_size(total)}"
        if os.environ.get("TENET_JOB_ID"):
            emit(done, total, message)
        else:
            print(message, file=sys.stderr, flush=True)

    try:
        announce_download(args.name)
        data = pull(args.name, progress=progress)
    except Exception as exc:
        code, status, message = error_summary(exc)
        if status == 1 and code == "failure" and not isinstance(exc, OSError):
            raise
        raise TenetError(message, code=code, exit_code=status) from exc
    verb = "Downloaded" if data["downloaded"] else "Already downloaded"
    return Result(data, text=f"{verb} {data['name']} ({data['repo']}@{data['revision']}), "
                             f"{_size(data['download_bytes'])}")
