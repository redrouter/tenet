"""Run the Transformers chat server. Exit codes follow the CLI contract (0/2/3/5)."""

import json
import sys

from tenet.cli import Result, add_device_argument
from tenet.errors import TenetError


def register(subparsers):
    parser = subparsers.add_parser(
        "serve", help="Serve OpenAI-compatible chat on Transformers",
        epilog="Startup information goes to stderr (JSON with --json); the final CLI envelope goes to stdout.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--files", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--token")
    add_device_argument(parser)
    parser.add_argument("--max-files", type=int, default=4)
    parser.add_argument("--max-registered", type=int)
    parser.set_defaults(handler=run)


def run(args):
    try:
        import uvicorn

        from tenet.engine.load import load_model
        from tenet.serve.app import create_app
    except ImportError as exc:
        raise TenetError("install tenet-steer[app] to serve", code="unavailable", exit_code=5) from exc
    if not 1 <= args.port <= 65535:
        raise TenetError("port must be between 1 and 65535", code="usage", exit_code=2)
    try:
        loaded = load_model(args.model, device=args.device)
        app = create_app(loaded, args.files, token=args.token, max_files=args.max_files,
                         max_registered=args.max_registered)
    except (ValueError, OSError, KeyError) as exc:
        raise TenetError(str(exc), code="validation_failed", exit_code=3) from exc
    info = {"model": loaded.spec.name, "host": args.host, "port": args.port,
            "device": str(loaded.device), "authenticated": args.token is not None,
            "models": app.state.registry.models()}
    class Server(uvicorn.Server):
        async def startup(self, sockets=None):
            await super().startup(sockets=sockets)
            if self.started:
                print(json.dumps({"event": "startup", **info}) if getattr(args, "json", False)
                      else f"Serving {info['model']} on {args.host}:{args.port}", file=sys.stderr, flush=True)

    try:
        server = Server(uvicorn.Config(app, host=args.host, port=args.port))
        server.run()
    except (OSError, SystemExit) as exc:
        raise TenetError("server could not start", code="unavailable", exit_code=5) from exc
    if not server.started:
        raise TenetError("server could not start", code="unavailable", exit_code=5)
    return Result(info)
