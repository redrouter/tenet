"""Extract a steering file from a concept.

Exit codes: 0 written; 2 usage error or invalid concept (fewer than 8 examples a side);
3 extraction refused (output exists, degenerate direction, unresolvable data);
5 model unavailable (missing weights, device or network).
"""

import shlex
from dataclasses import asdict

from tenet.cli import Result, add_device_argument
from tenet.errors import TenetError


def register(subparsers):
    parser = subparsers.add_parser("extract", help="Extract a steering file from a concept")
    parser.add_argument("--concept", help="Bundled concept name or path to a concept JSON file")
    parser.add_argument("--method", help="Extraction method (see --list)")
    parser.add_argument("--model", help="Registered model name, for example qwen3-1.7b")
    parser.add_argument("--workspace", help="Workspace folder (same defaults as tenet concept)")
    parser.add_argument("--out", help="Destination .tenet.safetensors file; a bare filename goes in <workspace>/files")
    parser.add_argument("--layers", help="Comma-separated zero-based blocks; default is the method's")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--param", action="append", default=[], metavar="NAME=VALUE",
                        help="Method parameter; repeatable")
    parser.add_argument("--positions", help="Token positions: last (default) or response_mean")
    parser.add_argument("--sealed-root", default="sealed", help="Sealed store for evaluation sets")
    add_device_argument(parser)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--list", action="store_true", help="List methods and their parameter spaces")
    parser.set_defaults(handler=run)


def _usage(message):
    return TenetError(message, code="usage", exit_code=2)


def _value(parameter, text):
    try:
        if parameter.kind != "categorical":
            return (int if parameter.kind == "int" else float)(text)
        return next(c for c in parameter.choices if str(c) == text)
    except (ValueError, StopIteration):
        raise _usage(f"{text!r} is not a valid {parameter.kind} value") from None


def _catalog(methods):
    return [{"name": m.name, "operation": m.operation, "source": m.source, "intents": list(m.intents),
             "positions": list(m.positions), "defaults": dict(m.defaults), "needs_rows": m.needs_rows,
             "parameters": {k: {**asdict(p), "choices": list(p.choices)} for k, p in m.parameters.items()}}
            for m in methods.values()]


def run(args):
    from tenet.extract.pipeline import extract, methods

    registry = methods()
    if args.list:
        data = _catalog(registry)
        return Result(data, text="\n".join(f"{m['name']}: {m['operation']} ({m['source']})" for m in data))
    missing = [f"--{k}" for k in ("concept", "method", "model", "out") if not getattr(args, k)]
    if missing:
        raise _usage(f"extract requires {', '.join(missing)}")
    if args.method not in registry:
        raise _usage(f"unknown method {args.method!r}; known: {sorted(registry)}")
    params = {}
    for item in args.param:
        name, sep, text = item.partition("=")
        if not sep or name not in registry[args.method].parameters:
            raise _usage(f"bad --param {item!r}; {args.method} takes {sorted(registry[args.method].parameters)}")
        params[name] = _value(registry[args.method].parameters[name], text)
    try:
        layers = None if args.layers is None else [int(x) for x in args.layers.split(",")]
    except ValueError:
        raise _usage("--layers must be comma-separated integers") from None
    from tenet.concepts.workspace import extraction_paths, workspace_arguments

    try:
        concept, output = extraction_paths(args.concept, args.out, args.workspace)
    except (OSError, ValueError) as exc:
        raise _usage(str(exc)) from exc
    loaded = _load(args.model, args.device)
    command = ["tenet", "extract", "--concept", args.concept, "--method", args.method, "--model", args.model,
               "--out", args.out, "--seed", str(args.seed)] + (["--layers", args.layers] if args.layers else []) \
        + [f"--param={p}" for p in args.param] + (["--positions", args.positions] if args.positions else [])
    command += (["--sealed-root", args.sealed_root] if args.sealed_root != "sealed" else [])
    command += (["--device", args.device] if args.device != "auto" else [])
    command += workspace_arguments(args.workspace, concept=args.concept, output=args.out)
    try:
        result = extract(concept, args.method, loaded, output, layers=layers, seed=args.seed,
                         params=params, positions=args.positions, sealed_root=args.sealed_root,
                         command=shlex.join(command), overwrite=args.overwrite)
    except ValueError as exc:
        raise TenetError(str(exc), code="extract_failed", exit_code=3) from exc
    return Result(result, text=f"Wrote {result['path']} ({result['behavior_digest']})\n"
                  + "".join(f"warning: {w['message']}\n" for w in result["warnings"]).rstrip())


def _load(name, device):
    from tenet.engine.load import load_model

    try:
        return load_model(name, device=device)
    except KeyError as exc:
        raise _usage(str(exc).strip("'\"")) from None
    except (OSError, RuntimeError, ValueError) as exc:
        raise TenetError(f"cannot load {name}: {exc}", code="unavailable", exit_code=5) from exc


