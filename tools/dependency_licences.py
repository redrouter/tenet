"""Print installed runtime dependency licences and data sources, without dataset rows.

Install all extras before running this script. It walks installed metadata only;
results describe this platform/resolution, not every possible future install.
"""

import importlib.metadata as metadata
import platform
import re
import sys
import tomllib
from collections import deque
from pathlib import Path
from typing import NamedTuple

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name


def licence(dist):
    expression = dist.metadata.get("License-Expression")
    if expression:
        return expression
    classifiers = [c.rsplit(" :: ", 1)[-1] for c in dist.metadata.get_all("Classifier", [])
                   if c.startswith("License ::") and c.count(" :: ") >= 2]
    if classifiers:
        return "; ".join(classifiers)
    short = (dist.metadata.get("License") or "").strip()
    return short if short and len(short) < 150 and "\n" not in short else "UNKNOWN (review licence file)"


# Exact aliases from installed metadata; unrecognized declarations fail closed.
PERMISSIVE = {
    "MIT", "BSD-1-Clause", "BSD-2-Clause", "BSD-3-Clause", "BSD-4-Clause", "Apache-2.0", "ISC",
    "PSF-2.0", "Zlib", "0BSD", "CC0-1.0", "BSL-1.0", "CNRI-Python",
}
ALIASES = {
    "MIT License": "MIT", "BSD License": "BSD-3-Clause",
    "Apache Software License": "Apache-2.0", "Apache 2.0": "Apache-2.0",
    "Apache 2.0 License": "Apache-2.0", "ISC License (ISCL)": "ISC",
    "Python Software Foundation License": "PSF-2.0",
    "Boost Software License 1.0 (BSL-1.0)": "BSL-1.0",
    "zlib/libpng License": "Zlib",
    "CC0 1.0 Universal (CC0 1.0) Public Domain Dedication": "CC0-1.0",
    "CNRI Python License (CNRI-Python)": "CNRI-Python",
}
# Review applies to the declaration as well as the name: changes need review again.
REVIEWED_EXCEPTIONS = {
    "certifi": {"Mozilla Public License 2.0 (MPL 2.0)", "MPL-2.0"},
    "tqdm": {"MPL-2.0 AND MIT"},
    "cffi": {"MIT-0"},
    "email-validator": {"The Unlicense (Unlicense)"},
    "meteorjson": {"MPL-2.0 AND (Apache-2.0 OR MIT)"},
}


# This PyTorch dependency declares no licence. The reviewed wheel contains
# only distribution metadata, so a different version needs its own review.
CUDA_TOOLKIT_VERSION = "13.2.2"


def reviewed_cuda_toolkit(dist):
    if dist.version != CUDA_TOOLKIT_VERSION:
        return False
    meta = dist.metadata
    if any(field in meta for field in ("License", "License-Expression", "License-File")):
        return False
    if any(c.startswith("License ::") for c in meta.get_all("Classifier", [])):
        return False
    prefix = f"cuda_toolkit-{dist.version}.dist-info/"
    files = {str(path) for path in dist.files or ()}
    required = {prefix + name for name in ("METADATA", "WHEEL", "RECORD")}
    # pip and uv can add bookkeeping to the installed wheel's RECORD.
    bookkeeping = {prefix + name for name in ("INSTALLER", "REQUESTED", "direct_url.json")}
    return required <= files <= required | bookkeeping


class NvidiaWheel(NamedTuple):
    version: str
    parents: str
    evidence: str = "License.txt (CUDA EULA)"
    declaration: str = "LicenseRef-NVIDIA-Proprietary"


# Separate PyPI installs for PyTorch. The review covers Tenet's wheel and sdist only.
NVIDIA_WHEELS = {
    "nvidia-cublas": NvidiaWheel("13.4.1.3", "cuda-toolkit, nvidia-cudnn-cu13, nvidia-cusolver"),
    "nvidia-cuda-cccl": NvidiaWheel("13.3.5.0.6", "nvidia-nvshmem-cu13",
                                   "License.txt (CUDA EULA) and nvidia/cu13/cccl/LICENSE (component notices)"),
    "nvidia-cuda-cupti": NvidiaWheel("13.2.86", "cuda-toolkit"),
    "nvidia-cuda-nvrtc": NvidiaWheel("13.2.86", "cuda-toolkit, nvidia-cublas"),
    "nvidia-cuda-runtime": NvidiaWheel("13.2.86", "cuda-toolkit"),
    "nvidia-cudnn-cu13": NvidiaWheel("9.26.0.51", "torch", "License.txt (NVIDIA SDK agreement)"),
    "nvidia-cufft": NvidiaWheel("12.2.0.57", "cuda-toolkit"),
    "nvidia-cufile": NvidiaWheel("1.17.1.22", "cuda-toolkit"),
    "nvidia-cusolver": NvidiaWheel("12.2.0.11", "cuda-toolkit"),
    "nvidia-cusparse": NvidiaWheel("12.7.10.12", "cuda-toolkit, nvidia-cusolver"),
    "nvidia-cusparselt-cu13": NvidiaWheel("0.8.1", "torch",
                                         "nvidia/cusparselt/LICENSE.txt (NVIDIA SDK agreement)",
                                         "NVIDIA Proprietary Software"),
    "nvidia-nccl-cu13": NvidiaWheel("2.30.7", "torch", "License.txt (BSD-3-Clause and NVTX notice)"),
    "nvidia-nvjitlink": NvidiaWheel("13.5.79", "cuda-toolkit, nvidia-cufft, nvidia-cusolver, nvidia-cusparse",
                                   "LICENSE (CUDA EULA)"),
    "nvidia-nvshmem-cu13": NvidiaWheel("3.7.2", "torch"),
    "nvidia-nvtx": NvidiaWheel("13.2.86", "cuda-toolkit", "License.txt (Apache-2.0 WITH LLVM-exception)"),
}


def permissive(declaration):
    for part in declaration.split("; "):
        part = ALIASES.get(part, part)
        # Accept combinations only when every operand is explicitly permitted.
        part = part.replace("Apache-2.0 WITH LLVM-exception", "Apache-2.0")
        if not re.fullmatch(r"[A-Za-z0-9.() -]+", part):
            return False
        operands = re.split(r"\s+(?:AND|OR)\s+", part)
        if any(value.strip("() ") not in PERMISSIVE for value in operands):
            return False
    return True


def review_flags(found):
    flagged = []
    for name, (dist, _) in sorted(found.items()):
        declaration = licence(dist)
        if name == "cuda-toolkit":
            reviewed = reviewed_cuda_toolkit(dist)
        elif name in NVIDIA_WHEELS:
            reviewed = declaration == NVIDIA_WHEELS[name].declaration
        elif name in REVIEWED_EXCEPTIONS:
            reviewed = declaration in REVIEWED_EXCEPTIONS[name]
            # The classifier takes precedence in licence(). Don't let it mask
            # a conflicting legacy License field on the reviewed wheel.
            if name == "email-validator" and dist.metadata.get("License") not in (None, "Unlicense"):
                reviewed = False
        else:
            reviewed = permissive(declaration)
        if not reviewed:
            flagged.append(name)
    return flagged


def check_notice(project, notice):
    declared = list(project["dependencies"])
    for extra, requirements in project["optional-dependencies"].items():
        if extra != "dev":
            declared.extend(requirements)
    listed = {canonicalize_name(line.split("|")[1].strip())
              for line in notice.splitlines() if line.startswith("| ")}
    missing = {canonicalize_name(Requirement(req).name) for req in declared} - listed
    if missing:
        raise SystemExit("NOTICE missing runtime dependencies: " + ", ".join(sorted(missing)))


def runtime_distributions(project):
    extras = sorted(set(project["optional-dependencies"]) - {"dev"})
    queue = deque((Requirement(req), "core") for req in project["dependencies"])
    for extra in extras:
        queue.extend((Requirement(req), extra) for req in project["optional-dependencies"][extra])
    found, visited = {}, set()
    while queue:
        req, origin = queue.popleft()
        if req.marker and not req.marker.evaluate({"extra": ""}):
            continue
        key = canonicalize_name(req.name)
        dist = metadata.distribution(req.name)  # missing metadata must fail explicitly
        if dist.version not in req.specifier:
            raise SystemExit(f"incompatible installed version: {req}")
        found.setdefault(key, (dist, set()))[1].add(origin)
        for extra in {"", *req.extras}:
            if (key, extra) in visited:
                continue
            visited.add((key, extra))
            for value in dist.requires or []:
                child = Requirement(value)
                if child.marker is None or child.marker.evaluate({"extra": extra}):
                    child.marker = None
                    queue.append((child, "transitive"))
    return extras, found


def cell(value):
    return str(value).replace("|", "\\|").replace("\n", " ")


def print_linux_review():
    """Keep the evidence for the release review independent of the generating host."""
    print(f"""
## Linux dependency review for Tenet 0.1.0

This review covers the 19 flags from the CPython 3.12 Linux x86_64 resolution
with all runtime extras. We read PyPI wheel METADATA, including Requires-Dist
and active extras, and the licence files listed below. Bare filenames are
under the wheel's .dist-info/licenses/ directory.

None of these packages is bundled in the Tenet wheel or sdist. Both archives
contain Tenet files and notices. Installers fetch the Python dependencies
separately. A container image that includes them needs a separate review.

### Dependencies of the agentdojo extra

| Dependency | Version | Required by | Declared licence | Wheel evidence |
|---|---|---|---|---|
| cffi | 2.1.1 | cryptography via google-genai and google-auth | MIT-0 | LICENSE (MIT No Attribution) |
| email-validator | 2.4.0 | pydantic[email] requested by agentdojo | The Unlicense (Unlicense) | License field and LICENSE (Unlicense) |
| meteorjson | 3.13.0 | langgraph-sdk and langsmith via langchain | MPL-2.0 AND (Apache-2.0 OR MIT) | LICENSE-MPL-2.0, LICENSE-APACHE, LICENSE-MIT |

The meteorjson review retains the MPL requirement alongside the Apache or MIT choice.

### PyTorch and NVIDIA

On Linux, torch 2.15.0 pulls in cuda-toolkit {CUDA_TOOLKIT_VERSION} and the NVIDIA packages
below from PyPI, directly or transitively. The cuda-toolkit wheel contains
only METADATA, WHEEL and RECORD. It has no licence declaration or licence
file. This exception covers only that metadata-only version. A new version,
a licence declaration or additional payload requires another review.

We track the following proprietary declarations separately. NCCL and NVTX
include different terms in their licence files, recorded alongside the
declarations. This review grants no permission to redistribute NVIDIA software.

| Dependency | Version | Required by | Declared licence | Wheel evidence |
|---|---|---|---|---|""")
    for name, wheel in NVIDIA_WHEELS.items():
        print(f"| {name} | {wheel.version} | {wheel.parents} | {wheel.declaration} | {wheel.evidence} |")


def main():
    root = Path(__file__).resolve().parents[1]
    project = tomllib.loads((root / "pyproject.toml").read_text())["project"]
    if "--check-notice" in sys.argv:
        check_notice(project, (root / "NOTICE").read_text())
        return
    extras, found = runtime_distributions(project)
    print("# Third-party notices\n")
    print("Tenet code and synthetic format examples: Apache-2.0 (see LICENSE).")
    print("Format specification: CC BY 4.0 (see spec/LICENSE).")
    print("Bundled concept definitions and harmless sets: CC BY 4.0, attribution to the Tenet authors.")
    print("Upstream dependencies retain their own licences and notices; this inventory does not relicense them.\n")
    print("## Runtime dependency snapshot\n")
    print(f"Generated with `python tools/dependency_licences.py > NOTICE` on Python {platform.python_version()}, {platform.system()} {platform.machine()}.")
    print(f"Includes core, extras ({', '.join(extras)}), and their installed transitive dependencies; excludes dev tools.")
    print("Versions are observations. Unknown or non-permissive licences need review, as do changes to reviewed declarations.")
    print("Licences come from installed distribution SPDX expressions, classifiers or the License field.\n")
    print("| Dependency | Version | Required by | Declared licence |")
    print("|---|---|---|---|")
    for name, (dist, origins) in sorted(found.items()):
        print("| " + " | ".join(map(cell, (name, dist.version, ", ".join(sorted(origins)), licence(dist)))) + " |")
    print_linux_review()
    print("\n## Data sources\n")
    print("Only concept packs, harmless sets and synthetic format examples are bundled. Benchmark rows are fetched at runtime, never distributed.")
    print("All bundled concepts/sets declare CC-BY-4.0; see tenet/concepts/data/README.md. Synthetic examples derive from examples/files/generate.py.")
    print("The following are registry declarations, not an independent legal review of upstream datasets or borrowed subsets.\n")
    print("| Reference | Source | Declared licence |")
    print("|---|---|---|")
    from tenet.eval.registry import REGISTRY

    for name, entry in sorted(REGISTRY.items()):
        print("| " + " | ".join(map(cell, (name, entry.source, entry.licence or "UNKNOWN"))) + " |")
    # Parse definition metadata only. Never resolve or fetch any external dataset.
    import json

    missing = set()
    for path in (root / "tenet/concepts/data/concepts").glob("*.json"):
        definition = json.loads(path.read_text())
        for side in ("positive", "negative"):
            ref = definition.get(side, {}).get("ref", {})
            name = ref.get("set")
            if name and name not in REGISTRY and not (root / f"tenet/concepts/data/sets/{name}.json").exists():
                missing.add(name)
    print("\nUnregistered concept references without a verified source/licence: " + (", ".join(sorted(missing)) or "none") + ".")
    flagged = review_flags(found)
    proprietary = sorted(NVIDIA_WHEELS.keys() & found.keys() - set(flagged))
    print("Reviewed NVIDIA proprietary declarations in this resolution: " + (", ".join(proprietary) or "none") + ".")
    print("Runtime licence review flags (unreviewed licences or changed exceptions): " + (", ".join(flagged) or "none in this resolution") + ".")
    if flagged:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
