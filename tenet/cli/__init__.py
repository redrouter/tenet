"""Public command registration contract and shell rendering."""

import argparse
import shlex
from dataclasses import dataclass
from typing import Any


def add_device_argument(parser):
    from tenet.engine.devices import parse_device

    parser.add_argument("--device", type=parse_device, default="auto",
                        metavar="{auto,cpu,mps,cuda,cuda:N}", help="Compute device (default: auto)")


@dataclass
class Result:
    """Handler output. Data must be JSON serializable; text is optional human output.

    Nonzero statuses preserve data and synthesize an error using the stable code
    in main.ERROR_CODES and the documented exit-code meaning as its message, unless
    error supplies a specific code and message. Errors require a nonzero status.
    """

    data: Any
    exit_code: int = 0
    text: str | None = None
    error: dict[str, str] | None = None


def render_command(argv: list[str]) -> str:
    """Render a complete argv (including the executable) for a POSIX shell."""
    return shlex.join(argv)


def command_group(subparsers, name: str, **kwargs):
    """Get or create a group's subparsers so multiple modules can contribute.

    A module's register(subparsers) adds a leaf with add_parser(), adds arguments,
    and calls set_defaults(handler=callable). Handlers accept the parsed Namespace
    and return Result. For a group use command_group(subparsers, 'file') and add
    leaves to the returned action. Groups may be nested in the same way.
    Keep optional imports inside handlers. Discovery isolates ImportError while
    importing a module with an unavailable (exit 5) command named for the module;
    register() must use only core dependencies and must not partially register.
    """
    parser = subparsers.choices.get(name)
    if parser is None:
        parser = subparsers.add_parser(name, **kwargs)
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            return action
    return parser.add_subparsers(required=True)
