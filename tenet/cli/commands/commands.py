from tenet.cli import Result


def register(subparsers):
    parser = subparsers.add_parser("commands", help="Describe registered commands and arguments")
    parser.set_defaults(handler=run)


def run(args):
    from tenet.cli.main import command_catalog

    return Result(command_catalog(args._parser))
