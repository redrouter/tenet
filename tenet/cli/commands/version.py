from tenet import __version__
from tenet.cli import Result


def register(subparsers):
    parser = subparsers.add_parser("version", help="Show the installed Tenet version")
    parser.set_defaults(handler=run)


def run(args):
    return Result({"version": __version__}, text=__version__)
