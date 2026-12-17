"""Container adapter for the app and serve CLI contracts; never logs model data."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path


def prepare_storage(env):
    for key, default in (("TENET_RUNS_DIR", "/workspace/runs"), ("HF_HOME", "/workspace/cache")):
        path = Path(env.get(key, default))
        try:
            path.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryFile(dir=path):
                pass
        except OSError as exc:
            raise ValueError(f"{key} must be writable by uid/gid {os.getuid()}:{os.getgid()}; "
                             "initialize the volume ownership before launch") from exc


def require_app_auth(env):
    if env.get("TENET_TOKEN", "").strip():
        return
    raise ValueError("Set TENET_TOKEN; the container listens on 0.0.0.0 even when "
                     "the host publishes only on loopback")


def command(argv, env):
    if argv and argv[0] == "doctor":
        return ["tenet", *argv]
    if not argv or argv[0] not in {"app", "serve"}:
        raise ValueError("Expected app, serve or doctor, followed by CLI arguments")
    mode, *extra = argv
    if mode == "app":
        require_app_auth(env)
        if env.get("TENET_APP_INFERENCE", "0") not in {"0", "1"}:
            raise ValueError("TENET_APP_INFERENCE must be 0 or 1")
    ready = subprocess.run(["tenet", mode, "--help"], capture_output=True, check=False)
    if ready.returncode:
        raise ValueError(f"tenet {mode} is unavailable; build after its CLI module lands")
    prepare_storage(env)
    args = ["tenet", mode, "--host", "0.0.0.0", "--port", env.get("PORT", "8080")]
    if mode == "app":
        args += ["--runs-dir", env.get("TENET_RUNS_DIR", "/workspace/runs")]
    inference = mode == "serve" or env.get("TENET_APP_INFERENCE", "0") == "1"
    if inference:
        from tenet.engine.models import get_spec

        model = env.get("TENET_MODEL", "Qwen/Qwen3.5-4B")
        revision = env.get("TENET_MODEL_REVISION", "")
        if len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
            raise ValueError("Set TENET_MODEL_REVISION to the model's verified 40-character commit")
        try:
            spec = get_spec(model)
        except KeyError as exc:
            raise ValueError("TENET_MODEL must name a registered base") from exc
        if revision != spec.revision:
            raise ValueError("TENET_MODEL_REVISION must match the registered base revision")
        # Neither CLI accepts --revision; they load the model registry pin.
        args += ["--model", spec.name]
        if mode == "serve":
            files = Path(env.get("TENET_FILES_DIR", str(
                Path(env.get("TENET_RUNS_DIR", "/workspace/runs")) / "workspace/files")))
            files.mkdir(parents=True, exist_ok=True)
            args += ["--files", str(files)]
        # Binding resolves a complete local snapshot. Recent HF Hub versions
        # reject partial snapshots even when all inference files are present.
        from huggingface_hub import snapshot_download

        snapshot_download(repo_id=spec.hf_repo, revision=spec.revision,
                          cache_dir=str(Path(env.get("HF_HOME", "/workspace/cache")) / "hub"),
                          local_files_only=env.get("HF_HUB_OFFLINE") == "1")

    return [*args, *extra]


def main():
    try:
        args = command(sys.argv[1:], os.environ)
    except ValueError as exc:
        print(f"Container configuration error: {exc}", file=sys.stderr)
        return 2
    os.execvp(args[0], args)


if __name__ == "__main__":
    sys.exit(main())
