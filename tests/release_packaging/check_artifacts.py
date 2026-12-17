"""Check release archives without extracting them; no weights or run data may ship."""

import sys
import tarfile
import zipfile
from pathlib import Path, PurePosixPath

LIMIT = 3 * 1024 * 1024  # compressed/uncompressed; headroom over the 1.81 MB source archive
EXAMPLES = {"push.tenet.safetensors", "conditional-cap.tenet.safetensors"}
FORBIDDEN = {"results", "runs", "sealed", "node_modules", ".venv", ".git"}
MODEL_SUFFIXES = {".safetensors", ".bin", ".pt", ".pth", ".gguf", ".onnx", ".parquet"}


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def check_members(members):
    total = 0
    for name, size in members:
        path = PurePosixPath(name)
        require(not path.is_absolute() and ".." not in path.parts, name)
        require(not FORBIDDEN.intersection(path.parts), name)
        require(path.suffix != ".map", f"source map: {name}")
        if path.suffix in MODEL_SUFFIXES:
            require(path.name in EXAMPLES and size < 64 * 1024, name)
            require("/examples/" in name, name)
        total += size
    require(total <= LIMIT, f"uncompressed archive exceeds {LIMIT} bytes")


def check(path):
    require(path.stat().st_size <= LIMIT, f"{path.name} exceeds {LIMIT} bytes")
    if path.suffix == ".whl":
        with zipfile.ZipFile(path) as archive:
            members = [(i.filename, i.file_size) for i in archive.infolist()]
    else:
        with tarfile.open(path) as archive:
            require(all(i.isfile() or i.isdir() for i in archive.getmembers()), "archive links")
            members = [(i.name, i.size) for i in archive.getmembers()]
    check_members(members)
    names = [name for name, _ in members]
    for suffix in (
        "tenet/concepts/data/concepts/uppercase.json",
        "tenet/concepts/data/sets/harmless-en.json",
        "tenet/format/examples/push.tenet.safetensors",
        "tenet/format/examples/conditional-cap.tenet.safetensors",
        "tenet/format/examples/profile.json",
        "tenet/format/examples/binding.json",
        "tenet/app/dist/index.html",
        "tenet/app/dist/THIRD_PARTY_LICENSES.txt",
    ):
        require(any(name.endswith(suffix) for name in names), f"missing {suffix}")
    require(any("tenet/app/dist/assets/" in name and name.endswith(".js") for name in names),
            "missing frontend JavaScript")
    print(f"{path.name}: {path.stat().st_size} compressed bytes; "
          f"{sum(size for _, size in members)} uncompressed bytes; {len(members)} entries")


if __name__ == "__main__":
    target = Path(sys.argv[1] if len(sys.argv) > 1 else "dist")
    artifacts = [target] if target.is_file() else sorted(
        p for p in target.iterdir() if p.name.endswith((".whl", ".tar.gz"))
    )
    if target.is_dir():
        require(len(artifacts) == 2 and any(p.suffix == ".whl" for p in artifacts), "expected two release archives")
        require(any(p.name.endswith(".tar.gz") for p in artifacts), "missing sdist")
    for artifact in artifacts:
        check(artifact)
