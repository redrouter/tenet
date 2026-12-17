"""Experimental distillation. Exit 2 usage, 3 invalid, 4 binding, 5 unavailable."""

import json
import math
import sys

from tenet.cli import Result, add_device_argument
from tenet.errors import TenetError


def register(subparsers):
    parser = subparsers.add_parser("distill", help="Experimental: distill a steered base into a standalone LoRA")
    parser.add_argument("--model", required=True)
    parser.add_argument("--stack", action="append", required=True, help="Repeatable file@strength")
    parser.add_argument("--pool", required=True, help="JSONL prompt/kind rows; kinds benign and target")
    parser.add_argument("--out", required=True)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--steps", type=int, default=100, help="Total optimizer steps, including resumed steps")
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--kl-base-weight", type=float, default=1.0)
    parser.add_argument("--divergence", choices=("reverse", "forward", "jsd"), default="reverse")
    parser.add_argument("--jsd-beta", type=float, default=0.5)
    parser.add_argument("--kl-clip", type=lambda s: None if s.lower() == "none" else float(s), default=1.0)
    parser.add_argument("--batch-prompts", type=int, default=1)
    parser.add_argument("--samples-per-prompt", type=int, default=1)
    parser.add_argument("--warmup-steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--teacher-hint", help="Teacher-only system prefix; only its hash is recorded")
    parser.add_argument("--resume", action="store_true")
    add_device_argument(parser)
    parser.add_argument("--backend", choices=("trl", "tinker"), default="trl")
    parser.add_argument("--repair", action="store_true",
                        help="Train a companion LoRA for one file and write the file bound to it")
    parser.set_defaults(handler=run)


def run(args):
    from tenet.distill import DistillConfig, read_pool
    from tenet.distill.trainer import _dependencies, _repair_source, require_backend, train
    from tenet.engine.load import load_model
    from tenet.engine.steer import StackItem, SteerError

    require_backend(args.backend)
    try:
        config = DistillConfig(rank=args.rank, steps=args.steps, lr=args.lr,
                               kl_base_weight=args.kl_base_weight, seed=args.seed,
                               max_new_tokens=args.max_new_tokens, divergence=args.divergence,
                               jsd_beta=args.jsd_beta, kl_clip=args.kl_clip, batch_prompts=args.batch_prompts,
                               samples_per_prompt=args.samples_per_prompt, warmup_steps=args.warmup_steps)
        stack = []
        for entry in args.stack:
            path, separator, strength = entry.rpartition("@")
            stack.append(StackItem(path if separator else entry, float(strength) if separator else 1.0))
        if any(not math.isfinite(item.multiplier) for item in stack):
            raise ValueError("stack strengths must be finite")
        if args.repair and (len(stack) != 1 or args.teacher_hint is not None):
            raise ValueError("--repair takes exactly one --stack file and no --teacher-hint")
        if args.repair:
            _repair_source(stack, args.teacher_hint)
        pool = read_pool(args.pool)
    except (OSError, ValueError) as exc:
        raise TenetError(str(exc), code="usage", exit_code=2) from None
    _dependencies()  # Fail before loading weights if the extra is unavailable.
    try:
        loaded = load_model(args.model, device=args.device)
    except KeyError as exc:
        raise TenetError(str(exc), code="usage", exit_code=2) from None
    except (RuntimeError, OSError) as exc:
        raise TenetError(str(exc), code="unavailable", exit_code=5) from None
    try:
        summary = train(loaded, stack, pool, args.out, config=config, teacher_hint=args.teacher_hint,
                        resume=args.resume, repair=args.repair, progress=lambda event: print(json.dumps(event), file=sys.stderr))
    except SteerError as exc:
        raise TenetError(str(exc), code=exc.code,
                         exit_code=4 if exc.code == "binding_mismatch" else 3) from None
    except (ValueError, OSError) as exc:
        raise TenetError(str(exc), code="distill_invalid", exit_code=3) from None
    return Result(summary)
