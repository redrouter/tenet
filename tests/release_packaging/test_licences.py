"""Exercise the release inventory offline, including Linux-only dependencies."""

from email.message import Message
from types import SimpleNamespace

import pytest

from tools.dependency_licences import review_flags


def package(expression=None, **fields):
    meta = Message()
    if expression:
        meta["License-Expression"] = expression
    for key, value in fields.items():
        meta[key] = value
    return SimpleNamespace(metadata=meta), {"transitive"}


def test_new_dependencies_are_checked_by_declaration():
    found = {
        "new-package": package("MIT"),
        "no-declaration": package(),
        "nvidia-unreviewed": package("LicenseRef-NVIDIA-Proprietary"),
    }
    assert review_flags(found) == ["no-declaration", "nvidia-unreviewed"]


@pytest.mark.parametrize("name", [
    "certifi", "tqdm", "cffi", "email-validator", "meteorjson", "nvidia-cublas",
])
def test_even_a_permissive_change_needs_fresh_review(name):
    assert review_flags({name: package("MIT")}) == [name]


def cuda_toolkit(version="13.2.2", expression=None):
    dist, origins = package(expression)
    dist.version = version
    dist.files = [f"cuda_toolkit-{version}.dist-info/{name}"
                  for name in ("METADATA", "WHEEL", "RECORD")]
    return dist, origins


def test_cuda_toolkit_review_is_limited_to_the_metadata_only_wheel():
    assert review_flags({"cuda-toolkit": cuda_toolkit("13.2.3")}) == ["cuda-toolkit"]
    assert review_flags({"cuda-toolkit": cuda_toolkit(expression="MIT")}) == ["cuda-toolkit"]
    dist, origins = cuda_toolkit()
    dist.files.extend(["cuda_toolkit-13.2.2.dist-info/INSTALLER",
                       "cuda_toolkit-13.2.2.dist-info/REQUESTED"])
    found = {"cuda-toolkit": (dist, origins)}
    assert review_flags(found) == []
    dist.files.append("cuda/toolkit.py")
    assert review_flags(found) == ["cuda-toolkit"]


def test_linux_review_covers_the_19_flagged_declarations():
    # Replay the declarations independently of the inventory's review tables.
    found = {
        "cffi": package("MIT-0"),
        "email-validator": package(Classifier="License :: OSI Approved :: The Unlicense (Unlicense)",
                                   License="Unlicense"),
        "meteorjson": package("MPL-2.0 AND (Apache-2.0 OR MIT)"),
        "cuda-toolkit": cuda_toolkit(),
        "nvidia-cusparselt-cu13": package(License="NVIDIA Proprietary Software"),
    }
    for name in (
        "nvidia-cublas", "nvidia-cuda-cccl", "nvidia-cuda-cupti", "nvidia-cuda-nvrtc",
        "nvidia-cuda-runtime", "nvidia-cudnn-cu13", "nvidia-cufft", "nvidia-cufile",
        "nvidia-cusolver", "nvidia-cusparse", "nvidia-nccl-cu13", "nvidia-nvjitlink",
        "nvidia-nvshmem-cu13", "nvidia-nvtx",
    ):
        found[name] = package("LicenseRef-NVIDIA-Proprietary")
    assert len(found) == 19
    assert review_flags(found) == []
