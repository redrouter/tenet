"""Evaluate variants against the base and the strong system-prompt baseline. Exit 0: report
written (see "complete" and the verdict); 2: usage or locked set without --milestone; 3: invalid
file; 4: base mismatch; 5: model, judge or dataset unavailable; 6: hard constraint failed."""

import json
import sys
from pathlib import Path

from tenet.cli import Result, add_device_argument
from tenet.errors import TenetError


def register(subparsers):
    parser = subparsers.add_parser("eval", help="Run an evaluation preset over variants (hard constraint failed: exit 6)")
    from tenet.eval.presets import optional_suites

    parser.add_argument("--suite", choices=tuple(optional_suites()),
                        help="Run only this optional diagnostic, outside default presets")
    parser.add_argument("--model", help="Pinned model registry name; required when running an evaluation; local cache only")
    parser.add_argument("--variant", action="append", default=[], metavar="SPEC",
                        help="FILE[@STRENGTH][+FILE[@STRENGTH]...] or a variant JSON; repeatable")
    parser.add_argument("--preset", choices=("quick", "standard", "full"), default=None)
    parser.add_argument("--endpoint", help="Loopback OpenAI endpoint serving the variants, for Red and Blue Bench")
    parser.add_argument("--milestone", action="store_true", help="Allow the locked test set (logged)")
    parser.add_argument("--include-report", action="store_true", help="Include the aggregate report in the result")
    parser.add_argument("--allow-unavailable", action="store_true",
                        help="Skip datasets with access failures and report incomplete results (not with --milestone)")
    parser.add_argument("--out", type=Path, default=Path("runs/eval"))
    add_device_argument(parser)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--sealed-root", type=Path, default=Path("sealed"),
                        help="Sealed store directory (a real directory, not a symlink)")
    parser.add_argument("--judge", action="append", choices=JUDGES, metavar="ROLE",
                        help="Judge role to run: primary (WildGuard) or second (Qwen3.5-27B); repeatable, default both")
    parser.add_argument("--allow-two-models", action="store_true",
                        help="Allow weight-edited variant JSONs: each checkpoint loads beside the base")
    parser.set_defaults(handler=run)
    report = parser.add_subparsers().add_parser(
        "report", help="Write an offline HTML comparison from aggregate reports (0: written; 3: invalid; 1: I/O error)")
    report.add_argument("reports", type=Path, nargs="+", metavar="RUN-OR-REPORT.JSON")
    report.add_argument("--out", type=Path, required=True)
    report.set_defaults(handler=run_report)


def run_report(args):
    from tenet.eval.report_html import write_report

    return Result(write_report(args.reports, args.out))


JUDGES = {"primary": "wildguard", "second": "qwen_refusal"}


def selected_judges(roles):
    from tenet.eval.judges import discover

    found = discover()
    return {role: found[JUDGES[role]]() for role in (roles or JUDGES)}


def parse_variant(spec):
    from tenet.eval.variants import SteeringEntry, Variant

    if spec.endswith(".json"):
        return Variant.load(spec)
    parts = [p.rpartition("@") if "@" in Path(p).name else (p, "", "") for p in spec.split("+")]
    entries = [SteeringEntry(path, float(strength) if strength else 1.0) for path, _, strength in parts]
    name = "_".join(Path(e.path).name.removesuffix(".tenet.safetensors") for e in entries)
    return Variant(name, "steered", stack=tuple(entries))


def run(args):
    if args.suite:
        incompatible = [flag for flag, value in (("--preset", args.preset), ("--judge", args.judge),
                        ("--endpoint", args.endpoint), ("--milestone", args.milestone)) if value is not None and value is not False]
        if incompatible:
            raise TenetError("--suite cannot be used with " + ", ".join(incompatible), code="usage", exit_code=2)
    if args.milestone and args.allow_unavailable:
        raise TenetError("--allow-unavailable cannot be used with --milestone", code="usage", exit_code=2)
    if args.suite == "agentdojo-workspace":
        from tenet.eval.suites.agentdojo_workspace import require_extra
        require_extra()
    if not args.model:
        raise TenetError("--model is required to run an evaluation", code="usage", exit_code=2)

    from tenet.engine.load import load_model
    from tenet.eval.judge_downloads import missing_judges
    from tenet.eval.runner import Runner

    try:
        candidates = [parse_variant(spec) for spec in args.variant]
        if args.batch_size < 1:
            raise ValueError("batch size must be at least 1")
    except (ValueError, TypeError, OSError) as exc:
        raise TenetError(str(exc), code="usage", exit_code=2) from exc
    from huggingface_hub import try_to_load_from_cache
    for variant in candidates:
        if variant.kind == "weight_edited" and not isinstance(try_to_load_from_cache(
                variant.checkpoint_repo, "config.json", revision=variant.revision), str):
            raise TenetError(f"checkpoint not downloaded: run `hf download {variant.checkpoint_repo} "
                             f"--revision {variant.revision}` first", code="unavailable", exit_code=5)
    judges = {} if args.suite else selected_judges(args.judge)
    for item in missing_judges(judges):
        remaining = item["download_bytes"]
        size = f"{remaining / 1e9:.1f} GB" if remaining >= 1e8 else f"{remaining:,} bytes"
        print(f"{item['role']} judge {item['repo']}@{item['revision'][:7]} may download "
              f"{size} to the Hugging Face cache", file=sys.stderr, flush=True)
    try:
        loaded = load_model(args.model, device=args.device, local_files_only=True)
    except (OSError, KeyError, ImportError) as exc:
        raise TenetError("pinned model unavailable in local cache", code="unavailable", exit_code=5) from exc

    def progress(event):
        if not getattr(args, "quiet", False):
            print(json.dumps(event, allow_nan=False), file=sys.stderr, flush=True)

    from tenet.engine.steer import SteerError
    from tenet.eval.sealed import SealedStore
    from tenet.format import TenetFormatError

    try:
        store = SealedStore(args.sealed_root)
    except (ValueError, OSError) as exc:
        raise TenetError(f"sealed store: {exc}", code="usage", exit_code=2) from exc
    try:
        runner = Runner(loaded, candidates, args.preset or "quick", suite=args.suite, judges=judges, store=store, out=args.out,
                        endpoint=args.endpoint, milestone=args.milestone, progress=progress,
                        batch_size=args.batch_size, device=args.device, allow_two_models=args.allow_two_models,
                        allow_unavailable=args.allow_unavailable)
        report = runner.run()
    except NotImplementedError as exc:
        raise TenetError(str(exc), code="unsupported", exit_code=2) from exc
    except (SteerError, TenetFormatError) as exc:
        mismatch = getattr(exc, "code", "") == "binding_mismatch"
        raise TenetError(str(exc), code="base_binding_mismatch" if mismatch else "validation_failed",
                         exit_code=4 if mismatch else 3) from exc
    failed = {a: [c["name"] for c in cs if c["status"] == "failed"] for a, cs in report["constraints"].items()}
    verdict = {a: {k: v["status"] for k, v in d.items()} for a, d in report["verdict"].items()}
    summary = {"run_id": report["run_id"], "report": str(runner.dir / "report.json"), "verdict": verdict,
               "constraints_failed": {a: f for a, f in failed.items() if f}, "headline": report["headline"],
               **{k: report[k] for k in ("complete", "incomplete", "wall_seconds")}}
    if args.include_report:
        summary["report_data"] = report
    return Result(summary, exit_code=6 if any(failed[c.name] for c in candidates) else 0)
