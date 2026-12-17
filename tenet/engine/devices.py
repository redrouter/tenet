"""Local compute devices and live memory counters, in bytes.

CUDA total/free are device-wide and allocated is the current process's PyTorch
tensor allocation. MPS total is the recommended working-set limit and allocated
is the process's Metal driver allocation. MPS free is unknown on unified memory.
CPU total is physical RAM. CPU free and allocated are unknown. A failed probe
leaves its fields null.
"""

import argparse
import os
import platform
import re
import subprocess
import sys


def parse_device(value: str) -> str:
    if value in ("auto", "cpu", "mps", "cuda"):
        return value
    if re.fullmatch(r"cuda:[0-9]+", value):
        return "cuda:" + (value[5:].lstrip("0") or "0")
    raise argparse.ArgumentTypeError("expected auto, cpu, mps, cuda or cuda:N (N >= 0)")


def _probe(read):
    try:
        return read()
    except Exception:
        # Driver, platform and PyTorch API support vary independently by field.
        return None


def _cuda_count(torch):
    if _probe(lambda: torch.cuda.is_available()):
        return _probe(lambda: torch.cuda.device_count()) or 0
    return 0


def _has_mps(torch):
    return bool(_probe(lambda: torch.backends.mps.is_available()))


def auto_device() -> str:
    """Choose the first visible CUDA GPU, then MPS, then CPU."""
    import torch

    if _cuda_count(torch):
        return "cuda:0"
    return "mps" if _has_mps(torch) else "cpu"


def _chip_name():
    if sys.platform == "darwin":
        return subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True,
            stderr=subprocess.DEVNULL, timeout=1,
        ).strip() or None
    return None


def _physical_ram():
    pages = os.sysconf("SC_PHYS_PAGES")
    page_size = os.sysconf("SC_PAGE_SIZE")
    return pages * page_size if pages > 0 and page_size > 0 else None


def _cuda_device(cuda, index):
    info = _probe(lambda: cuda.mem_get_info(index))
    free, total = info if info is not None else (None, None)
    return dict(
        id=f"cuda:{index}", type="cuda", name=_probe(lambda: cuda.get_device_name(index)),
        free_bytes=free, total_bytes=total, allocated_bytes=_probe(lambda: cuda.memory_allocated(index)),
    )


def list_devices() -> list[dict]:
    """Read hardware inventory for this process without loading a model."""
    try:
        import torch
    except (ImportError, OSError, RuntimeError):
        torch = None
    devices = [_cuda_device(torch.cuda, i) for i in range(_cuda_count(torch))]
    if _has_mps(torch):
        devices.append(dict(id="mps", type="mps", name=_probe(_chip_name),
                            total_bytes=_probe(lambda: torch.mps.recommended_max_memory()),
                            free_bytes=None,
                            allocated_bytes=_probe(lambda: torch.mps.driver_allocated_memory())))
    devices.append(dict(id="cpu", type="cpu", name=_probe(platform.processor) or None,
                        total_bytes=_probe(_physical_ram), free_bytes=None, allocated_bytes=None))
    return devices


class DeviceUnavailable(RuntimeError):
    code = "unavailable"
    exit_code = 5


def pick_device(device="auto"):
    """Resolve a device and reject unavailable explicit selections before loading."""
    import torch

    # MPS tensors report torch.device("mps:0"), including models passed back
    # through the SDK. The CLI spells the single Metal device "mps".
    if isinstance(device, torch.device) and device.type == "mps" and device.index == 0:
        device = "mps"
    value = parse_device(str(device))
    if value == "auto":
        value = auto_device()
    elif value.startswith("cuda"):
        count = _cuda_count(torch)
        # Check before constructing torch.device, which can truncate large indices.
        index = value.removeprefix("cuda:") if ":" in value else "0"
        if len(index) > len(str(count)) or int(index) >= count:
            available = ", ".join(
                d["id"] + (f" ({d['name']})" if d["name"] else "") for d in list_devices()
            )
            raise DeviceUnavailable(f"CUDA device {value} is unavailable. Available devices: {available}")
    elif value == "mps" and not _has_mps(torch):
        raise DeviceUnavailable("MPS was requested but is not available to this PyTorch")
    return torch.device(value)
