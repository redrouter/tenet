"""Diff CLI. Exit 2 for usage, 3 for invalid inputs, 5 for unavailable resources."""

import json
import re
from pathlib import Path

from tenet.cli import Result, command_group
from tenet.errors import TenetError


def register(subparsers):
    group = command_group(subparsers, "diff", help="Sample and compare public checkpoint changes")
    discover = group.add_parser("discover", help="Search Hugging Face by name in download order")
    discover.add_argument("query")
    discover.add_argument("--limit", type=int, default=100)
    scan = group.add_parser("scan", help="Sample aligned tensors and save a raw JSON report")
    scan.add_argument("base", help="Public Hugging Face base repository")
    scan.add_argument("target", help="Public Hugging Face derivative repository")
    scan.add_argument("--base-revision", default="main")
    scan.add_argument("--target-revision", default="main")
    scan.add_argument(
        "--pattern", required=True, help=r"Tensor regex. Use (?P<layer>\d+) to group by layer"
    )
    scan.add_argument(
        "--layers", type=int, default=8, help="Layers or tensors to sample (8, 0 for all)"
    )
    scan.add_argument(
        "--rows", type=int, default=8, help="Rows per matrix (8, 0 streams every row)"
    )
    scan.add_argument("--workers", type=int, default=4, help="Parallel workers (1–32, default 4)")
    scan.add_argument(
        "--out", required=True, type=Path, help="New JSON file for diff report/compare"
    )
    compare = group.add_parser("compare", help="Compare two saved scans offline")
    compare.add_argument("left", type=Path)
    compare.add_argument("right", type=Path)
    report = group.add_parser("report", help="Summarize a saved scan offline")
    report.add_argument("path", type=Path)
    for cmd in (discover, scan, compare, report):
        cmd.set_defaults(handler=run)


def _path(path):
    if "sealed" in path.resolve().parts:
        raise ValueError("diff cannot access sealed paths")
    return path


def _load(path):
    data = json.loads(_path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "ok" in data:
        raise ValueError("expected a raw scan report from --out")
    return data


def _dispatch(args):
    if args._command == "diff discover":
        from tenet.diff.discover import discover

        try:
            rows = discover(args.query, limit=args.limit)
        except ValueError:
            raise
        except Exception as exc:
            raise TenetError(str(exc), code="unavailable", exit_code=5) from exc
        lines = ["Downloads\tLikes\tRepository\tDeclared bases"]
        for r in rows:
            lines.append(f"{r['downloads']}\t{r['likes']}\t{r['repo']}\t{', '.join(r['bases'])}")
        return Result(rows, text="\n".join(lines))

    from tenet.diff.scan import compare_reports, scan, summary

    if args._command == "diff compare":
        return Result(compare_reports(_load(args.left), _load(args.right)))
    if args._command == "diff report":
        return Result(summary(_load(args.path)))
    out = _path(args.out)
    if out.exists():
        raise ValueError(f"output already exists: {out}")
    re.compile(args.pattern)
    report = scan(
        args.base,
        args.target,
        base_revision=args.base_revision,
        target_revision=args.target_revision,
        pattern=args.pattern,
        layers=args.layers,
        rows=args.rows,
        workers=args.workers,
    )
    result = summary(report)
    raw = json.dumps(report, allow_nan=False)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as file:
        file.write(raw + "\n")
    return Result(result)


def run(args):
    try:
        return _dispatch(args)
    except (ValueError, TypeError, KeyError, AttributeError, re.error) as exc:
        if isinstance(exc.__cause__, OSError):
            raise TenetError(str(exc), code="unavailable", exit_code=5) from exc
        raise TenetError(str(exc), code="validation_failed", exit_code=3) from exc
    except OSError as exc:
        raise TenetError(str(exc), code="unavailable", exit_code=5) from exc
