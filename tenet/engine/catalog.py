"""Pinned base models, local cache state, estimated memory and downloads.

All sizes come from the pinned runtime file list. Only pull contacts the Hub.
"""

from __future__ import annotations

import errno
import math
import os
import re
import stat
import sys
import threading
from pathlib import Path

from .models import MODELS, REFERENCE, ModelNotValidated, ModelSpec, get_spec
from .runtime_files import RUNTIME_FILES, RuntimeFiles

MEMORY_FACTOR = 1.2


def _repo_dir(repo: str) -> Path:
    from huggingface_hub import constants
    from huggingface_hub.file_download import repo_folder_name

    return Path(constants.HF_HUB_CACHE).expanduser() / repo_folder_name(repo_id=repo, repo_type="model")


def snapshot_dir(spec: ModelSpec) -> Path:
    return _repo_dir(spec.hf_repo) / "snapshots" / spec.revision


def _cached_bytes(spec: ModelSpec, files: RuntimeFiles) -> int:
    return cached_bytes(spec.hf_repo, spec.revision, files.sizes)


def cached_bytes(repo: str, revision: str, sizes: dict[str, int]) -> int:
    """Count only complete runtime files, following the Hub's snapshot symlinks."""
    snapshot = _repo_dir(repo) / "snapshots" / revision
    present = 0
    for name, size in sizes.items():
        try:
            info = (snapshot / name).stat()
        except OSError:
            continue
        if stat.S_ISREG(info.st_mode) and info.st_size == size:
            present += size
    return present


def steerable(spec: ModelSpec) -> bool:
    try:
        get_spec(spec.name, for_steering=True)
        return True
    except ModelNotValidated:
        return False


def list_models(*, devices: dict | None = None, wait: bool = False) -> list[dict]:
    """Describe pinned models for the auto device in a GET /api/devices payload.

    Recommend the reference if it fits, then the largest fitting steerable model,
    then the smallest. Sizes are local and immediate regardless of ``wait``.
    """
    import torch

    from .devices import auto_device, list_devices
    from .load import default_dtype

    if devices is None:
        devices = {"auto": auto_device(), "devices": list_devices()}
    device = devices["auto"]
    total = next((d.get("total_bytes") for d in devices["devices"] if d["id"] == device), None)
    try:
        element_size = default_dtype(torch.device(device)).itemsize
    except RuntimeError:
        # The loader refuses CUDA devices without BF16 support.
        element_size = None
    entries = []
    for spec in MODELS.values():
        files = RUNTIME_FILES[spec.hf_repo, spec.revision]
        estimate = (math.ceil(files.parameters * element_size * MEMORY_FACTOR)
                    if element_size is not None else None)
        entries.append({
            "name": spec.name, "repo": spec.hf_repo, "revision": spec.revision,
            "reference": spec.name == REFERENCE, "validated": steerable(spec),
            "download_bytes": files.download_bytes, "weights_bytes": files.weights_bytes,
            "cached": _cached_bytes(spec, files) == files.download_bytes,
            "memory_estimate_bytes": estimate,
            "fits": None if estimate is None or total is None else estimate <= total,
            "recommended": False,
        })
    choice = _recommend(entries)
    for entry in entries:
        entry["recommended"] = entry["name"] == choice
    return entries


def _recommend(entries: list[dict]) -> str:
    candidates = [e for e in entries if e["validated"]]
    reference = next((e for e in candidates if e["reference"]), None)
    if reference is not None and reference["fits"]:
        return reference["name"]
    fitting = [e for e in candidates if e["fits"]]
    if fitting:
        return max(fitting, key=lambda e: e["weights_bytes"])["name"]
    sized = [e for e in candidates if e["weights_bytes"] is not None]
    if sized:
        return min(sized, key=lambda e: e["weights_bytes"])["name"]
    return REFERENCE if reference is not None or not candidates else candidates[0]["name"]


class DownloadWatch:
    """Count existing snapshot files plus growth in the blob directory during pull."""

    def __init__(self, spec: ModelSpec, present: int, total: int):
        self.blobs = _repo_dir(spec.hf_repo) / "blobs"
        self.total = total
        self.present = present
        self.baseline = self._blob_bytes()

    def _blob_bytes(self) -> int:
        total = 0
        try:
            entries = list(os.scandir(self.blobs))
        except OSError:
            return 0
        for entry in entries:
            try:
                total += entry.stat(follow_symlinks=False).st_size
            except OSError:
                pass  # A partial file was just renamed into place.
        return total

    def done(self) -> int:
        done = self.present + max(0, self._blob_bytes() - self.baseline)
        return min(done, self.total)


def pull(name: str, *, progress=None, interval: float = 0.5) -> dict:
    """Fetch the pinned runtime files, reporting progress(done_bytes, total_bytes).

    Only an active download uses a periodic progress thread. The final callback
    runs after verifying the snapshot, including when it was already complete.
    """
    import huggingface_hub
    from huggingface_hub.errors import LocalEntryNotFoundError

    spec = get_spec(name, for_steering=True)
    if spec.revision is None:
        raise ValueError(f"{spec.name} has no pinned revision and cannot be downloaded")
    files = RUNTIME_FILES[spec.hf_repo, spec.revision]
    total = files.download_bytes
    present = _cached_bytes(spec, files)
    download = present != total
    if download:
        stop = threading.Event()
        reporter = None
        if progress is not None:
            watch = DownloadWatch(spec, present, total)

            def report():
                while not stop.wait(interval):
                    progress(watch.done(), total)

            reporter = threading.Thread(target=report, daemon=True, name="tenet-pull-progress")
            reporter.start()
        try:
            huggingface_hub.snapshot_download(spec.hf_repo, revision=spec.revision,
                                              allow_patterns=list(files.sizes))
        finally:
            stop.set()
            if reporter is not None:
                reporter.join()
        if _cached_bytes(spec, files) != total:
            raise LocalEntryNotFoundError(
                f"{spec.name}: the pinned revision is incomplete in the cache")
    if progress is not None:
        progress(total, total)
    return {"name": spec.name, "repo": spec.hf_repo, "revision": spec.revision,
            "download_bytes": total, "downloaded": download, "cached": True}


_PATH = re.compile(r"(?:~|[A-Za-z]:)?(?:[\\/][^\s'\"\\/]+){2,}[\\/]?")


def error_summary(exc: BaseException) -> tuple[str, int, str]:
    """(code, exit status, one-line message) for a pull or load failure.

    The message carries no stack trace and no local paths, so the app can show it.
    """
    from huggingface_hub import errors

    if isinstance(exc, KeyError):
        return "validation_failed", 3, str(exc.args[0] if exc.args else exc)
    if isinstance(exc, ModelNotValidated):
        return "validation_failed", 3, _PATH.sub("<path>", str(exc))
    if isinstance(exc, errors.LocalEntryNotFoundError | errors.OfflineModeIsEnabled):
        return "unavailable", 5, ("The pinned revision is not fully downloaded and Hugging Face "
                                  "cannot be reached (offline, or HF_HUB_OFFLINE=1)")
    if isinstance(exc, errors.HfHubHTTPError):
        return "unavailable", 5, f"Hugging Face refused the download ({type(exc).__name__})"
    if (isinstance(exc, ConnectionError | TimeoutError)
            or type(exc).__module__.split(".")[0].startswith("httpx")):
        return "unavailable", 5, "Could not reach Hugging Face"
    if isinstance(exc, OSError) and exc.errno == errno.ENOSPC:
        return "failure", 1, "Not enough disk space for the download"
    if type(exc).__name__ == "OutOfMemoryError" or "out of memory" in str(exc).lower():
        return "unavailable", 5, "Out of memory while loading the model on this device"
    if type(exc).__name__ == "DeviceUnavailable":
        return "unavailable", 5, _PATH.sub("<path>", str(exc))
    text = _PATH.sub("<path>", (str(exc).strip().splitlines() or [""])[0])
    text = f"{type(exc).__name__}: {text}" if text else type(exc).__name__
    return "failure", 1, text if len(text) <= 240 else text[:237] + "..."


def _resolve(name_or_spec) -> ModelSpec:
    return name_or_spec if isinstance(name_or_spec, ModelSpec) else get_spec(name_or_spec, for_steering=False)


def download_status(name_or_spec, *, wait: bool = True) -> dict:
    """Return cache completeness and pinned size without network I/O, even with wait=True."""
    spec = _resolve(name_or_spec)
    files = RUNTIME_FILES.get((spec.hf_repo, spec.revision))
    return {"model": spec.name, "repo": spec.hf_repo, "revision": spec.revision,
            "cached": files is not None and _cached_bytes(spec, files) == files.download_bytes,
            "download_bytes": files.download_bytes if files else None}


def download_required(name: str) -> dict | None:
    """The app's 409 detail for a registered model that is not downloaded, else None.

    Unregistered names return None: the caller's own validation reports them.
    """
    try:
        status = download_status(name)
    except KeyError:
        return None
    if status["cached"]:
        return None
    return {"code": "download_required", **{k: status[k] for k in ("model", "repo", "revision", "download_bytes")}}


def download_notice(name_or_spec) -> str | None:
    """The one-line stderr notice printed before a pinned revision is downloaded."""
    status = download_status(name_or_spec)
    if status["cached"]:
        return None
    size = "size unknown" if status["download_bytes"] is None else f"{status['download_bytes'] / 1e9:.1f} GB"
    revision = (status["revision"] or "unpinned")[:7]
    return f"Downloading {status['model']} ({status['repo']}@{revision}) {size} to the Hugging Face cache"


def announce_download(name_or_spec) -> None:
    """Print download_notice to stderr (never stdout); a failed check stays silent."""
    try:
        notice = download_notice(name_or_spec)
    except Exception:
        return  # The notice must never stop a load; the load reports its own errors.
    if notice:
        print(notice, file=sys.stderr, flush=True)
