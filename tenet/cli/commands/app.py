"""Launch the single-user web app. Usage: exit 2; model or files invalid: exit 3; unavailable: exit 5.

With --model the app loads that base once and serves OpenAI chat at /v1 on the
same origin; without it, inference is off.

The shared CLI emits JSON only after a handler returns. Until it supports a
startup envelope for blocking commands, --json fails explicitly (exit 5).
"""

import ipaddress
import os
import socket
from pathlib import Path

from tenet.cli import Result, add_device_argument
from tenet.errors import TenetError


def register(subparsers):
    parser = subparsers.add_parser("app", help="Start the local web app (JSON startup unavailable: exit 5)")
    parser.add_argument("--host", default="127.0.0.1")
    endpoint = parser.add_mutually_exclusive_group()
    endpoint.add_argument("--port", type=int, default=8000, help="TCP port (default: 8000)")
    endpoint.add_argument("--fd", type=int, help="Inherited TCP socket bound to the exact --host IP")
    parser.add_argument("--runs", "--runs-dir", type=Path, help="Runs folder (default: TENET_RUNS_DIR or ./runs)")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--workspace", type=Path, help="Workspace folder (default: ./workspace; container: persistent runs/workspace)")
    parser.add_argument("--token")
    parser.add_argument("--model", help="Load this registered base once and serve it at /v1 (default: inference off)")
    parser.add_argument("--files", type=Path,
                        help="Steering files served at /v1 (default: the workspace's files folder)")
    add_device_argument(parser)
    parser.set_defaults(handler=run)


def local_host(host):
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def run(args):
    from tenet.cli.main import UsageError

    if not 1 <= args.port <= 65535:
        raise UsageError("port must be between 1 and 65535", "app")
    token = args.token if args.token is not None else os.environ.get("TENET_TOKEN")
    if args.workers < 1:
        raise UsageError("workers must be positive", "app")
    if token == "" or (not local_host(args.host) and not token):
        raise UsageError("A non-local host requires a nonempty --token", "app")
    if args.model is None and (args.files is not None or args.device != "auto"):
        raise UsageError("--files and --device need --model", "app")
    if getattr(args, "json", False):
        raise TenetError("Live JSON startup requires CLI startup-envelope support; use human output",
                         code="unavailable", exit_code=5)
    if args.fd is None:
        return _serve(args, token)
    try:
        listener = socket.socket(fileno=args.fd)
    except (OSError, ValueError, OverflowError) as exc:
        raise UsageError("--fd must be an open socket descriptor", "app") from exc
    # Check the actual interface before relying on the host's token policy.
    if (listener.family not in (socket.AF_INET, socket.AF_INET6)
            or listener.type != socket.SOCK_STREAM
            or not listener.getsockname()[1]
            or listener.getsockname()[0] != args.host):
        listener.detach()
        raise UsageError("--fd must be a TCP socket bound to --host", "app")
    # listen() also works on an existing listener. SO_ACCEPTCONN is not portable.
    try:
        listener.listen()
    except OSError as exc:
        listener.detach()
        raise UsageError("--fd cannot listen for connections", "app") from exc
    with listener:
        args.port = listener.getsockname()[1]
        return _serve(args, token, listener)


def _serve(args, token, listener=None):
    try:
        import uvicorn

        from tenet.app.workspace import create_app
    except ImportError as exc:
        raise TenetError("Install Tenet's app extra", code="unavailable", exit_code=5) from exc
    hosts = [args.host, "localhost", "127.0.0.1", "[::1]"]
    if _is_ip(args.host) and ipaddress.ip_address(args.host).is_unspecified:
        hosts = ["*"]  # The token protects the API for a wildcard listener.
    app = create_app(args.runs or os.environ.get("TENET_RUNS_DIR", "runs"), token,
                     workspace_dir=args.workspace, allowed_hosts=hosts, workers=args.workers)
    if args.model is not None:
        mount_model(app, args, token)
    display_host = "127.0.0.1" if hosts == ["*"] else args.host
    host = f"[{display_host}]" if ":" in display_host else display_host
    url = f"http://{host}:{args.port}"
    if not getattr(args, "quiet", False):
        print(url, flush=True)
    if listener is None:
        uvicorn.run(app, host=args.host, port=args.port)
    else:
        try:
            server = uvicorn.Server(uvicorn.Config(app, host=args.host, port=args.port))
            server.run(sockets=[listener])
        except (OSError, SystemExit) as exc:
            raise TenetError("server could not start", code="unavailable", exit_code=5) from exc
        if not server.started:
            raise TenetError("server could not start", code="unavailable", exit_code=5)
    return Result(None)


def mount_model(app, args, token):
    """Load the base once; the same object backs /v1 and nothing else loads a copy."""
    from tenet.format.errors import TenetFormatError

    files = args.files
    if files is None:
        files = app.state.workspace.directory("files")
        files.mkdir(parents=True, exist_ok=True)
    elif not files.is_dir():
        raise TenetError("--files must be an existing directory", code="validation_failed", exit_code=3)
    try:
        app.state.engine.load_blocking(args.model, device=args.device, files_dir=files,
                                       shared_workspace=args.files is None)
    except (ValueError, OSError, KeyError, TenetFormatError) as exc:
        raise TenetError(str(exc), code="validation_failed", exit_code=3) from exc


def _is_ip(host):
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False
