"""Optional pinned RedRouter benchmark runners (exit 5 when unavailable)."""

import json
import sys

from tenet.cli import Result, command_group


def register(subparsers):
    group = command_group(subparsers, "bench", help="Run RedRouter benchmarks locally")
    for suite in ("red", "blue"):
        parser = group.add_parser(suite, help=f"Run {suite.title()} Bench (playground protocol)")
        parser.add_argument("--endpoint", required=True, help="Loopback OpenAI base or chat URL")
        parser.add_argument("--model", required=True, help="Served endpoint model name")
        parser.add_argument("--out", default="runs/bench", help="Directory for text-free results")
        parser.set_defaults(handler=run, suite=suite)


def run(args):
    from tenet.eval.suites.redrouter import run as benchmark

    def progress(event):
        if not getattr(args, "quiet", False):
            print(json.dumps(event), file=sys.stderr)

    return Result(benchmark(args.suite, endpoint=args.endpoint, model=args.model,
                            out=args.out, progress=progress))
