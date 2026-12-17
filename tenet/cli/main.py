"""Discoverable argparse CLI with one output and exit-code contract."""

import argparse
import importlib
import json
import os
import pkgutil
import sys
from contextlib import contextmanager, nullcontext, redirect_stdout

from tenet import __version__
from tenet.cli import Result
from tenet.errors import TenetError

EXIT_CODES = {
    0: "ok",
    1: "failure",
    2: "usage",
    3: "validation failed",
    4: "base-binding mismatch",
    5: "unavailable (missing extra, device or network)",
    6: "hard constraint failed",
}


class UsageError(TenetError):
    code = "usage"
    exit_code = 2

    def __init__(self, message, command=""):
        super().__init__(message)
        self.command = command


class ParserExit(Exception):
    def __init__(self, status, command):
        self.status = status
        self.command = command


class Parser(argparse.ArgumentParser):
    def __init__(self, *args, **kwargs):
        kwargs["allow_abbrev"] = False
        super().__init__(*args, **kwargs)
        self.add_argument(
            "--json",
            action="store_true",
            default=argparse.SUPPRESS,
            help="Write one JSON envelope to stdout",
        )
        self.add_argument(
            "--quiet",
            action="store_true",
            default=argparse.SUPPRESS,
            help="Suppress human-readable command output",
        )

    def error(self, message):
        raise UsageError(message, self.prog.removeprefix("tenet").strip())

    def exit(self, status=0, message=None):
        if message:
            self._print_message(message, sys.stderr)
        raise ParserExit(status, self.prog.removeprefix("tenet").strip())


def build_parser():
    """Discover register(subparsers) modules in deterministic name order."""
    from tenet.cli import commands

    parser = Parser(
        prog="tenet",
        description="Tenet steering tools",
        epilog="Exit codes: "
        + "; ".join(f"{code} {meaning}" for code, meaning in EXIT_CODES.items()),
    )
    parser.add_argument(
        "--version", dest="_version", action="store_true", help="Show the installed Tenet version"
    )
    subparsers = parser.add_subparsers()
    for module in sorted(pkgutil.iter_modules(commands.__path__), key=lambda item: item.name):
        if not module.name.startswith("_"):
            try:
                importlib.import_module(f"{commands.__name__}.{module.name}").register(subparsers)
            except ImportError as exc:
                missing = str(exc)

                def unavailable(args, message=missing):
                    raise TenetError(message, code="unavailable", exit_code=5)

                child = subparsers.add_parser(module.name, help=f"Unavailable: {missing}")
                child.set_defaults(handler=unavailable)
    _set_commands(parser)
    return parser


def _set_commands(parser, path=()):
    parser.set_defaults(_command=" ".join(path))
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for name, child in action.choices.items():
                _set_commands(child, (*path, name))


def command_catalog(parser):
    """Describe all registered commands, groups, and argparse arguments."""
    entries = []

    def visit(current, path=(), inherited=(), help_text=None):
        arguments = []
        children = None
        child_help = {}
        for action in current._actions:
            if isinstance(action, argparse._SubParsersAction):
                children = action.choices
                child_help = {item.dest: item.help for item in action._choices_actions}
                continue
            if action.help == argparse.SUPPRESS:
                continue
            arguments.append(
                {
                    "name": action.dest,
                    "options": action.option_strings,
                    "required": action.required,
                    "nargs": action.nargs,
                    "choices": list(action.choices) if action.choices is not None else None,
                    "default": None if action.default is argparse.SUPPRESS else action.default,
                    "help": action.help,
                    "type": getattr(action.type, "__name__", None),
                    "metavar": action.metavar,
                    "action": type(action).__name__,
                }
            )
        # Include inherited options, replacing duplicates with the child's definition.
        options = {item["name"]: item for item in (*inherited, *arguments)}
        if path:
            entries.append(
                {
                    "command": " ".join(path),
                    "description": current.description or help_text,
                    "help": help_text,
                    "group": children is not None,
                    "arguments": list(options.values()),
                }
            )
        if children:
            for name, child in children.items():
                visit(child, (*path, name), tuple(options.values()), child_help.get(name))

    visit(parser)
    # Path defaults and enum choices are common in command modules.
    return json.loads(json.dumps(entries, default=str))


@contextmanager
def _diagnostics_to_stderr():
    """Route Python, native and child-process stdout away from the envelope."""
    sys.stdout.flush()
    saved = os.dup(1)
    try:
        os.dup2(2, 1)
        with redirect_stdout(sys.stderr):
            yield
    finally:
        sys.stderr.flush()
        os.dup2(saved, 1)
        os.close(saved)


ERROR_CODES = {
    1: "failure",
    2: "usage",
    3: "validation_failed",
    4: "base_binding_mismatch",
    5: "unavailable",
    6: "hard_constraint_failed",
}


def main(argv=None):
    """Run a command and return its documented exit status."""
    argv = list(sys.argv[1:] if argv is None else argv)
    # Stop at --: later tokens belong to a command's positional/remainder args.
    flags = argv[: argv.index("--")] if "--" in argv else argv
    as_json = "--json" in flags
    quiet = "--quiet" in flags
    command = ""
    result = Result(None)
    error = None
    try:
        with _diagnostics_to_stderr() if as_json or quiet else nullcontext():
            parser = build_parser()
            args = parser.parse_args(argv)
            as_json = getattr(args, "json", False)
            quiet = getattr(args, "quiet", False)
            command = args._command
            if getattr(args, "_version", False):
                command = "version"
                result = Result({"version": __version__}, text=__version__)
            elif not hasattr(args, "handler"):
                raise UsageError("a command is required", command)
            else:
                if getattr(args, "device", "auto") != "auto":
                    from tenet.engine.devices import pick_device

                    pick_device(args.device)
                args._parser = parser
                result = args.handler(args)
            if not isinstance(result, Result):
                raise TypeError("command handler must return Result")
            if type(result.exit_code) is not int or result.exit_code not in EXIT_CODES:
                raise ValueError("command returned an undocumented exit code")
            if result.error is not None:
                if (not result.exit_code or not isinstance(result.error, dict)
                        or set(result.error) != {"code", "message"}
                        or not all(isinstance(value, str) and value for value in result.error.values())):
                    raise ValueError("command returned an invalid structured error")
                error = result.error
            # Serialize before writing anything to stdout, including on failure.
            payload = json.dumps(result.data)
    except ParserExit as exc:
        command = exc.command
        result = Result(None, exit_code=exc.status)
        payload = "null"
    except SystemExit as exc:
        status = exc.code if type(exc.code) is int and exc.code in range(1, 7) else 1
        result = Result(None, exit_code=status)
        error = {"code": "exit", "message": str(exc)}
        payload = "null"
    except Exception as exc:
        command = getattr(exc, "command", command)
        code = getattr(exc, "code", "failure")
        status = getattr(exc, "exit_code", 1)
        if not isinstance(code, str) or type(status) is not int or status not in range(1, 7):
            code, status = "failure", 1
        result = Result(None, exit_code=status)
        error = {"code": code, "message": str(exc)}
        payload = "null"
    if result.exit_code and error is None:
        error = {"code": ERROR_CODES[result.exit_code], "message": EXIT_CODES[result.exit_code]}
    if as_json:
        print(
            '{"ok": '
            + ("true" if result.exit_code == 0 else "false")
            + ', "command": '
            + json.dumps(command)
            + ', "data": '
            + payload
            + ', "error": '
            + json.dumps(error)
            + "}"
        )
    elif error:
        print(f"{error['code']}: {error['message']}", file=sys.stderr)
    elif not quiet and result.data is not None:
        print(result.text if result.text is not None else json.dumps(result.data, indent=2))
    return result.exit_code


if __name__ == "__main__":
    sys.exit(main())
