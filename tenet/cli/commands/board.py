"""Leaderboard intake and build. Exit 0 succeeds; 3 rejects invalid data; 1 is I/O failure."""

import json
from pathlib import Path

from tenet.cli import Result
from tenet.errors import TenetError


def register(subparsers):
    parser = subparsers.add_parser("board", help=__doc__)
    commands = parser.add_subparsers()
    for name in ("validate", "add", "build"):
        child = commands.add_parser(name, help=f"{name.capitalize()} aggregate leaderboard records")
        if name != "build":
            child.add_argument("submission", type=Path)
        if name != "validate":
            child.add_argument("--entries", type=Path, default=Path("site/entries"))
        if name == "build":
            child.add_argument("--out", type=Path, default=Path("site/dist"))
            child.add_argument("--source", type=Path, default=Path("site"))
        child.add_argument("--approvals", type=Path,
                           help="Maintainer-controlled JSON list of approved verified submission hashes")
        child.set_defaults(handler=run, board_action=name)


def run(args):
    from tenet.eval.board import add, build, check_approved, read_submission

    try:
        approvals = json.loads(args.approvals.read_text()) if args.approvals else []
        if not isinstance(approvals, list) or any(not isinstance(x, str) for x in approvals):
            raise ValueError("Expected an approval digest list")
        if args.board_action == "build":
            data = build(args.entries, args.out, source=args.source, trusted_verified=approvals)
            return Result({"out": str(args.out), "groups": len(data["groups"])})
        entry = read_submission(args.submission)
        check_approved(entry, approvals)
        result = {"submission_id": entry.submission_id, "valid": True}
        if args.board_action == "add":
            result["path"] = str(add(entry, args.entries, trusted_verified=approvals))
        return Result(result)
    except (ValueError, RecursionError):
        raise TenetError("Board validation failed; only aggregate schema records are accepted",
                         code="validation_failed", exit_code=3) from None
