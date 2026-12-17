import pytest

from tenet.cli.main import UsageError, build_parser


@pytest.fixture(scope="module")
def parser():
    return build_parser()


@pytest.mark.parametrize("command", [
    "app", "serve --model model --files files", "extract", "eval",
    "concept generate style --writer local --out output",
    "distill --model model --stack file --pool pool --out output",
    "tune sweep file --output out --model model --prompts prompts --doses 0 1 --default-target 1 "
    "--conservative-target 1 --kl-budget 1 --length-budget 1 --degenerate-budget 1",
    "quant-parity prepare file --out out --rel 1 --sign-agree 1",
    "quant-parity reference file --work work",
    "quant-parity measure file --work work --name variant --checkpoint checkpoint",
    "quant-parity ingest file --work work --name variant --external external",
])
def test_command_device_syntax(parser, command):
    argv = command.split()
    assert parser.parse_args(argv).device == "auto"
    for value in ("auto", "cpu", "mps", "cuda", "cuda:0", "cuda:12"):
        assert parser.parse_args([*argv, "--device", value]).device == value
    for value in ("gpu", "cuda:-1", "cuda:", "mps:0", "cpu:1", "cuda:1.0"):
        with pytest.raises(UsageError, match="cuda:N"):
            parser.parse_args([*argv, "--device", value])
