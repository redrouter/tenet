"""Run the pinned vLLM server with the plugin; args after ``--`` go to ``vllm serve``. Exit codes 0/2/3/5."""

import os
import secrets
import subprocess
import sys
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path

from tenet.cli import Result
from tenet.errors import TenetError


def register(subparsers):
    p = subparsers.add_parser("serve-vllm", help="Serve OpenAI-compatible chat on pinned vLLM")
    p.add_argument("--model", required=True)
    p.add_argument("--files", required=True)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--token")
    p.add_argument("--max-stacks", type=int, default=8, help="distinct stacks running at once")
    p.add_argument("--max-files", type=int, default=4, help="files per request")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("vllm_args", nargs="*", help="after --: passed to vllm serve")
    p.set_defaults(handler=run)


def run(args):
    from huggingface_hub import snapshot_download

    from tenet.engine.models import get_spec
    from tenet.engine.steer import StackItem, SteerError, compile_stack
    from tenet.format.build import Profile
    from tenet.format.io import read_file
    from tenet.serve.vllm import VLLM_VERSION
    from tenet.serve.vllm.tables import (
        ENV,
        SECRET,
        SITES,
        Capacity,
        Config,
        check_file,
        lower,
        shape_loaded,
    )

    if not 1 <= args.port <= 65535 or min(args.max_stacks, args.max_files) < 1:
        raise TenetError("need a port in 1-65535 and positive --max-stacks and --max-files", code="usage", exit_code=2)
    forwarded = args.vllm_args
    for i, arg in enumerate(forwarded):
        flag, _, value = arg.partition("=")
        value = value or (forwarded[i + 1] if i + 1 < len(forwarded) else "")
        if flag == "--max-num-seqs" and (not value.isdigit() or not 1 <= int(value) <= 2 * args.max_stacks):
            raise TenetError("--max-num-seqs must fit the table slots (2 * --max-stacks)",
                             code="usage", exit_code=2)
        if flag in ("--api-server-count", "-asc") and value != "1":
            raise TenetError("tenet requires --api-server-count 1", code="usage", exit_code=2)
    try:  # tables cover the residual locations the files in the directory use
        spec, files = get_spec(args.model), Path(args.files).resolve(strict=True)
        entries = [([StackItem(read_file(p))], "warn") for p in files.glob("*.tenet.safetensors")]
        for path in files.glob("*.json"):
            profile = Profile.load(path)
            items = []
            for item in profile.files:
                full = (path.parent / item.path).resolve(strict=True)
                if not full.is_relative_to(files):
                    raise ValueError("registry paths must stay inside the files directory")
                f = read_file(full)
                if f.digests.behavior_digest != item.behavior_digest:
                    raise ValueError("profile behavior digest mismatch")
                items.append(StackItem(f, item.strength))
            entries.append((items, profile.conflict_policy))
        locations = {(op.site, n) for items, _ in entries for item in items for op in item.file.manifest.ops
                     if op.site in SITES for n in op.layers}
        capacity = Capacity(tuple(locations), spec.d_model, slots=2 * args.max_stacks + 1)
        for items, conflict in entries:
            for item in items:
                check_file(item.file)
            # Shape-only preflight; startup independently verifies the real model binding.
            from tenet.format.binding import ActualBinding
            declared = items[0].file.manifest.binding
            actual = ActualBinding(**{k: getattr(declared, k) for k in (
                "weights_digest", "tokenizer_digest", "chat_template_digest", "dims", "source",
                "architecture", "model_family")})
            lower(compile_stack(shape_loaded(spec), items, actual=actual, max_files=args.max_files, conflict=conflict), capacity)
    except (KeyError, ValueError, OSError, SteerError) as exc:
        raise TenetError(str(exc), code="validation_failed", exit_code=3) from exc
    if not args.dry_run and (find_spec("vllm") is None or version("vllm").split("+")[0] != VLLM_VERSION):
        raise TenetError(f"install vllm=={VLLM_VERSION} here (docs/serve.md)", code="unavailable", exit_code=5)
    if not args.dry_run:
        from tenet.engine.catalog import announce_download

        announce_download(spec)
    snapshot = "<resolved at start>" if args.dry_run else snapshot_download(spec.hf_repo, revision=spec.revision)
    config = Config(spec.name, snapshot, str(files), capacity, max_files=args.max_files, hf_repo=spec.hf_repo,
                    revision=spec.revision or "", behavior_digests=tuple(sorted({
                        i.file.digests.behavior_digest for items, _ in entries for i in items})))
    env = {ENV: config.dumps(), "VLLM_USE_V2_MODEL_RUNNER": "1", "VLLM_DISABLE_COMPILE_CACHE": "1"}
    command = [sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", snapshot,
               "--served-model-name", spec.name, "--host", args.host, "--port", str(args.port),
               "--middleware", "tenet.serve.vllm.frontend.Middleware", "--max-num-seqs", str(2 * args.max_stacks),
               *args.vllm_args]
    info = {"command": command, "env": env, "locations": [f"{s}:{n}" for s, n in capacity.locations],
            "vllm": VLLM_VERSION, "authenticated": args.token is not None}
    if args.dry_run:
        return Result(info)
    private = {SECRET: secrets.token_hex(32), **({"VLLM_API_KEY": args.token} if args.token else {})}
    if code := subprocess.call(command, env={**os.environ, **env, **private}):
        raise TenetError(f"vllm exited with status {code}", code="unavailable", exit_code=5)
    return Result(info)
