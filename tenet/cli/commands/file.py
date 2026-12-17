"""Steering-file and profile commands. Exit 0: valid; 3: validation failure.

Usage errors use exit 2; unexpected execution failures use exit 1, following
CLI-wide documented exit codes. All reads use the data-only format reader.
"""

import json
from pathlib import Path

from tenet.cli import Result, command_group


def register(subparsers):
    group = command_group(subparsers, "file", help="File tools")
    for name in ("validate", "audit", "digest"):
        parser = group.add_parser(name, help=f"{name.capitalize()} a data-only steering file (invalid: exit 3)")
        parser.add_argument("path", type=Path)
        parser.set_defaults(handler=run, file_action=name)
    group = command_group(subparsers, "profile", help="Profile tools")
    parser = group.add_parser("validate", help="Validate profile references and strengths (invalid: exit 3)")
    parser.add_argument("path", type=Path)
    parser.set_defaults(handler=validate_profile)


def run(args):
    from tenet.format.errors import TenetFormatError

    try:
        return _run(args)
    except OSError as exc:
        raise TenetFormatError("file_unreadable", str(exc)) from exc


def _run(args):
    from tenet.format.audit import audit_file
    from tenet.format.io import read_file
    from tenet.format.validate import validate_file

    if args.file_action == "validate":
        report = validate_file(args.path)
        data = json.loads(report.to_json())
        text = "Valid steering file" if report.ok else "\n".join(
            f"{f.severity}: {f.path}: {f.code}: {f.message}" for f in report.findings)
        return Result(data, 0 if report.ok else 3, text)
    file = read_file(args.path)
    if args.file_action == "audit":
        report = audit_file(file)
        return Result(report.data, text=report.to_text())
    data = file.digests.model_dump()
    return Result(data, text=json.dumps(data, indent=2, sort_keys=True))


def validate_profile(args):
    from tenet.format.build import Profile

    profile = Profile.load(args.path)
    return Result({"valid": True, "profile": profile.model_dump()}, text="Valid profile")
