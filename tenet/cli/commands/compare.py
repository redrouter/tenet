"""Direction comparison. Exit 0: compared; 3: invalid file; 4: different bases."""
from pathlib import Path

from tenet.cli import Result, command_group


def register(subparsers):
    group = command_group(subparsers, "compare", help="Compare variants")
    parser = group.add_parser("files", help="Compare layerwise direction spans (different base: exit 4)")
    parser.add_argument("a", type=Path)
    parser.add_argument("b", type=Path)
    parser.set_defaults(handler=run)


def run(args):
    from tenet.extract.similarity import compare_files

    return Result(compare_files(args.a, args.b))
