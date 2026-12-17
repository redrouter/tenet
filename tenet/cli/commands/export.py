"""Foreign steering conversion. Exit 2: usage; 3: refused/invalid or destination exists; 5: model or extra unavailable."""

import json
from dataclasses import asdict
from pathlib import Path

from tenet.cli import Result, add_device_argument
from tenet.errors import TenetError


def register(subparsers):
    parser = subparsers.add_parser('export', help='Export a checked Tenet file to a foreign target')
    parser.add_argument('file', nargs='?')
    parser.add_argument('--to', dest='target')
    parser.add_argument('--model', metavar='NAME', help='Registered base model for lora and merged')
    add_device_argument(parser)
    parser.add_argument('--list', action='store_true', help='List discovered targets')
    parser.add_argument('--allow-approx', action='store_true')
    parser.add_argument('--out', default='.', help='Output directory')
    parser.set_defaults(handler=run_export)
    parser = subparsers.add_parser('import', help='Import foreign steering; parity remains not_measured')
    parser.add_argument('path')
    parser.add_argument('--from', dest='target', required=True)
    parser.add_argument('--binding', required=True, help='JSON file containing the verified base binding')
    parser.add_argument('--layers', help='Comma-separated zero-based block indices; must match the file')
    parser.add_argument('--site')
    parser.add_argument('--layer-convention', default='zero_based_block_applier',
                        help='llama.cpp: zero_based_block_applier (default) or generator')
    parser.add_argument('--out', required=True, help='Destination .tenet.safetensors file')
    parser.set_defaults(handler=run_import)


def _target(name):
    from tenet.export.base import targets
    if name not in targets():
        raise TenetError(f'Unknown export target: {name}', code='usage', exit_code=2)
    return targets()[name]


def run_export(args):
    from tenet.export.base import ExportError, targets
    if args.list:
        if args.file or args.target:
            raise TenetError('--list cannot be combined with file or --to', code='usage', exit_code=2)
        return Result({'targets': sorted(targets())})
    if not args.file or not args.target:
        raise TenetError('export requires file and --to', code='usage', exit_code=2)
    target = _target(args.target)
    options = {}
    if args.target in ('lora', 'merged'):
        if not args.model:
            raise TenetError(f'--to {args.target} requires --model', code='usage', exit_code=2)
        from tenet.cli.commands.extract import _load
        options['loaded'] = _load(args.model, args.device)
    try:
        report = target.export(args.file, args.out, allow_approx=args.allow_approx, **options)
    except ExportError as exc:
        return Result(asdict(exc.report), exit_code=3)
    return Result(asdict(report))


def run_import(args):
    from tenet.format import write_file
    if not args.out.endswith('.tenet.safetensors'):
        raise TenetError('--out must end in .tenet.safetensors', code='usage', exit_code=2)
    target = _target(args.target)
    options = {'binding': json.loads(Path(args.binding).read_text()),
               'layers': None if args.layers is None else [int(x) for x in args.layers.split(',')],
               'site': args.site}
    if args.target == 'llamacpp':
        options['convention'] = args.layer_convention
    try:
        manifest, tensors = target.import_file(args.path, **options)
        if Path(args.out).exists():
            raise ValueError('import output already exists')
        digests = write_file(args.out, manifest, tensors)
    except ValueError as exc:
        raise TenetError(str(exc), code='import_refused', exit_code=3) from exc
    return Result({'output': args.out, 'behavior_digest': digests.behavior_digest,
                   'parity': 'not_measured'})
