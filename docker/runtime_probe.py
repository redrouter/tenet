"""GPU image probe, before mounting volumes; emits metadata, never model text.

Run with: docker run --rm -i --gpus all --entrypoint python3 IMAGE \
    < docker/runtime_probe.py
This loads no model. Use gpu_smoke.py separately for benign HTTP inference.
"""

import importlib.metadata as metadata
import json
import os
import shutil
import sys
from pathlib import Path

import torch


def main():
    if os.getuid() != 1000 or os.getgid() != 1000:
        raise SystemExit("Expected the documented non-root uid/gid 1000:1000")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable")
    tensor = torch.ones(2, device="cuda")
    if (tensor + tensor).cpu().tolist() != [2.0, 2.0]:
        raise SystemExit("CUDA tensor addition failed")
    packages = {}
    for package in ("tenet-steer", "vllm", "transformers", "huggingface-hub", "flashinfer-python"):
        try:
            packages[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            packages[package] = None
    report = {
        "uid": os.getuid(), "gid": os.getgid(), "python": sys.version.split()[0],
        "torch": torch.__version__, "torch_cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(), "packages": packages,
        "cuda_tensor_add": "pass", "nvcc": shutil.which("nvcc"),
        "empty_image_cache": not any(Path("/workspace/cache").iterdir()),
        "empty_image_runs": not any(Path("/workspace/runs").iterdir()),
        "web_index": Path("/opt/tenet/web/dist/index.html").is_file(),
    }
    if not all(report[key] for key in ("empty_image_cache", "empty_image_runs", "web_index")):
        raise SystemExit("Expected empty cache/runs and a built frontend before volume mounts")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
