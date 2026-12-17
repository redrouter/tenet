import importlib
import json
import shlex
import subprocess
import sys

import pytest

from tenet import __version__
from tenet.cli import Result, render_command
from tenet.cli import main as cli
from tenet.errors import TenetError


def envelope(capsys, argv, status=0):
    assert cli.main(argv) == status
    captured = capsys.readouterr()
    value = json.loads(captured.out)
    assert set(value) == {"ok", "command", "data", "error"}
    assert value["ok"] is (status == 0)
    return value, captured.err


@pytest.fixture
def extensions(tmp_path, monkeypatch):
    from tenet.cli import commands

    monkeypatch.setattr(commands, "__path__", [*commands.__path__, str(tmp_path)])
    modules = {
        "_fixture_a": """
from pathlib import Path
from tenet.cli import command_group, Result

def register(subparsers):
    group = command_group(subparsers, 'file', help='File tools')
    parser = group.add_parser('inspect')
    parser.add_argument('path', type=Path)
    parser.add_argument('--mode', choices=['brief', 'full'], default='brief')
    parser.add_argument('--version')
    parser.add_argument('--output', type=Path, default=Path('report.json'))
    parser.set_defaults(handler=lambda args: Result({'path': str(args.path)}))
""",
        "_fixture_b": """
from tenet.cli import command_group, Result

def register(subparsers):
    group = command_group(subparsers, 'file')
    parser = group.add_parser('check')
    parser.set_defaults(handler=lambda args: Result({'checked': True}))
""",
    }
    # Public module names exercise the real pkgutil + importlib discovery path.
    names = []
    for index, source in enumerate(modules.values()):
        name = f"fixture_{index}"
        (tmp_path / f"{name}.py").write_text(source)
        names.append(f"tenet.cli.commands.{name}")
    importlib.invalidate_caches()
    yield
    for name in names:
        sys.modules.pop(name, None)


def test_discovery_shared_group_and_catalog(extensions, capsys):
    data, _ = envelope(capsys, ["--json", "file", "inspect", "notes.txt"])
    assert data["command"] == "file inspect"
    assert data["data"] == {"path": "notes.txt"}
    data, _ = envelope(capsys, ["file", "--json", "check"])
    assert data["data"] == {"checked": True}
    data, _ = envelope(capsys, ["commands", "--json"])
    catalog = {item["command"]: item for item in data["data"]}
    assert {
        "version",
        "commands",
        "doctor",
        "file inspect",
        "file check",
    } <= catalog.keys()
    assert catalog["file"]["group"]
    assert catalog["file"]["description"] == "File tools"
    assert all(catalog[name]["help"] for name in ("version", "doctor", "commands"))
    arguments = {arg["name"]: arg for arg in catalog["file inspect"]["arguments"]}
    assert arguments["path"]["required"]
    assert arguments["path"]["type"] == "Path"
    assert arguments["output"]["default"] == "report.json"
    assert arguments["mode"]["choices"] == ["brief", "full"]
    assert arguments["mode"]["default"] == "brief"
    assert arguments["json"]["options"] == ["--json"]


@pytest.mark.parametrize(
    "argv",
    [
        ["--json", "version"],
        ["version", "--json"],
        ["--json", "--version"],
        ["--quiet", "version", "--json"],
    ],
)
def test_version(capsys, argv):
    data, _ = envelope(capsys, argv)
    assert data == {
        "ok": True,
        "command": "version",
        "data": {"version": __version__},
        "error": None,
    }


@pytest.mark.parametrize("argv", [[], ["unknown"], ["version", "--bad"]])
def test_usage(capsys, argv):
    data, _ = envelope(capsys, ["--json", *argv], 2)
    assert data["data"] is None
    assert data["error"]["code"] == "usage"
    assert data["error"]["message"]


def test_exit_codes_documented(capsys):
    assert set(cli.EXIT_CODES) == set(range(7))
    assert cli.main(["--help"]) == 0
    help_text = capsys.readouterr().out
    for code, meaning in cli.EXIT_CODES.items():
        assert f"{code} {meaning}" in " ".join(help_text.split())


def custom_handler(monkeypatch, handler):
    parser = cli.build_parser()
    for action in parser._actions:
        if hasattr(action, "choices") and isinstance(action.choices, dict):
            action.choices["version"].set_defaults(handler=handler)
    monkeypatch.setattr(cli, "build_parser", lambda: parser)


@pytest.mark.parametrize("status", range(1, 7))
@pytest.mark.parametrize("duck", [False, True])
def test_error_mapping_every_exit_code(monkeypatch, capsys, status, duck):
    class PackageError(Exception):
        code = "package.failed"
        exit_code = status

    def fail(args):
        print("progress belongs on stderr")
        if duck:
            raise PackageError("benign failure")
        raise TenetError("benign failure", code="package.failed", exit_code=status)

    custom_handler(monkeypatch, fail)
    data, stderr = envelope(capsys, ["--json", "version"], status)
    assert data["error"] == {"code": "package.failed", "message": "benign failure"}
    assert data["command"] == "version"
    assert "progress belongs on stderr" in stderr


@pytest.mark.parametrize("status", range(7))
def test_result_status(monkeypatch, capsys, status):
    custom_handler(monkeypatch, lambda args: Result({"done": True}, status))
    data, _ = envelope(capsys, ["--json", "version"], status)
    assert data["data"] == {"done": True}
    assert data["error"] == (
        {"code": cli.ERROR_CODES[status], "message": cli.EXIT_CODES[status]} if status else None
    )


@pytest.mark.parametrize(
    "failure", [RuntimeError("unexpected"), TenetError("bad contract", exit_code=88)]
)
def test_unexpected_error(monkeypatch, capsys, failure):
    def fail(args):
        raise failure

    custom_handler(monkeypatch, fail)
    data, _ = envelope(capsys, ["version", "--json"], 1)
    assert data["error"]["code"] == "failure"


def test_json_stdout_purity_and_text(monkeypatch, capsys):
    def noisy(args):
        print("a library diagnostic")
        print("a progress message", file=sys.stderr)
        return Result({"value": "hello"}, text="human text")

    custom_handler(monkeypatch, noisy)
    data, stderr = envelope(capsys, ["version", "--json"])
    assert data["data"] == {"value": "hello"}
    assert "a library diagnostic" in stderr
    assert "a progress message" in stderr
    assert cli.main(["version"]) == 0
    assert capsys.readouterr().out.endswith("human text\n")


def test_serialization_failure_is_one_envelope(monkeypatch, capsys):
    custom_handler(monkeypatch, lambda args: Result(object()))
    data, _ = envelope(capsys, ["--json", "version"], 1)
    assert data["error"]["code"] == "failure"


def test_json_help(capsys):
    data, stderr = envelope(capsys, ["--json", "--help"])
    assert data["error"] is None
    assert "usage: tenet" in stderr


def test_quiet(capsys):
    assert cli.main(["version", "--quiet"]) == 0
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(
    "argv",
    [
        ["tenet", "file", "inspect", "a file.tenet.safetensors"],
        ["tenet", "serve", "--model", "quotes'\" $HOME `id` $(id);\nnext"],
        ["tenet", "", "*", "--name=a b", "\\", "é"],
    ],
)
def test_render_command(argv):
    assert shlex.split(render_command(argv)) == argv
    assert render_command(["tenet", "version"]) == "tenet version"
    assert render_command(["tenet", "file", "inspect", "a b"]) == "tenet file inspect 'a b'"


def test_doctor_offline(monkeypatch, capsys):
    import socket

    def no_network(*args, **kwargs):
        raise AssertionError("doctor attempted network access")

    monkeypatch.setattr(socket, "create_connection", no_network)
    monkeypatch.setattr(socket.socket, "connect", no_network)
    data, _ = envelope(capsys, ["doctor", "--json"])
    report = data["data"]
    assert report["python"]["version"]
    assert report["torch"]["version"]
    assert report["devices"]["cpu"] is True
    assert set(report["devices"]) == {"cpu", "cuda", "mps"}
    assert {"dev", "gguf", "provider", "app", "search", "eval"} <= report["extras"].keys()
    assert report["disk"]["free_bytes"] >= 0
    assert report["hugging_face_cache"]


def test_module_process_exit_and_stdout():
    result = subprocess.run(
        [sys.executable, "-m", "tenet.cli.main", "--json", "unknown"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert json.loads(result.stdout)["error"]["code"] == "usage"


def test_nested_json_help(capsys):
    data, stderr = envelope(capsys, ["version", "--json", "--help"])
    assert data["command"] == "version"
    assert "usage: tenet version" in stderr


def test_quiet_routes_handler_output(monkeypatch, capsys):
    def noisy(args):
        print("library output")
        return Result({"done": True})

    custom_handler(monkeypatch, noisy)
    assert cli.main(["--quiet", "version"]) == 0
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "library output" in captured.err


@pytest.mark.parametrize("status", [*range(7), None, "failed", 99, True])
def test_handler_system_exit(monkeypatch, capsys, status):
    def stop(args):
        raise SystemExit(status)

    custom_handler(monkeypatch, stop)
    expected = status if type(status) is int and status in range(1, 7) else 1
    data, _ = envelope(capsys, ["--json", "version"], expected)
    assert data["command"] == "version"
    assert data["error"] == {"code": "exit", "message": str(SystemExit(status))}


@pytest.mark.parametrize("during_register", [False, True])
def test_optional_import_failure_isolated(tmp_path, monkeypatch, capsys, during_register):
    from tenet.cli import commands

    monkeypatch.setattr(commands, "__path__", [*commands.__path__, str(tmp_path)])
    source = "import tenet_missing_optional_dependency\n"
    if during_register:
        source = "def register(subparsers):\n    " + source
    (tmp_path / "optional_tool.py").write_text(source)
    monkeypatch.delitem(sys.modules, "tenet.cli.commands.optional_tool", raising=False)
    importlib.invalidate_caches()
    envelope(capsys, ["--json", "doctor"])
    data, _ = envelope(capsys, ["--json", "optional_tool"], 5)
    assert data["command"] == "optional_tool"
    assert data["error"]["code"] == "unavailable"
    assert "tenet_missing_optional_dependency" in data["error"]["message"]
    sys.modules.pop("tenet.cli.commands.optional_tool", None)


@pytest.mark.parametrize("flag", ["--js", "--qu"])
def test_no_abbreviated_flags(capsys, flag):
    envelope(capsys, ["--json", flag, "version"], 2)


def test_version_option_is_root_only(extensions, capsys):
    envelope(capsys, ["--json", "doctor", "--version"], 2)
    data, _ = envelope(
        capsys, ["--json", "file", "inspect", "notes.txt", "--version", "format-v1"]
    )
    assert data["command"] == "file inspect"
    assert data["data"] == {"path": "notes.txt"}


def test_native_and_child_stdout(monkeypatch, capfd):
    import os

    def noisy(args):
        os.write(1, b"native diagnostic\n")
        subprocess.run([sys.executable, "-c", "print('child diagnostic')"], check=True)
        return Result({"done": True})

    custom_handler(monkeypatch, noisy)
    data, stderr = envelope(capfd, ["--json", "version"])
    assert data["data"] == {"done": True}
    assert "native diagnostic" in stderr and "child diagnostic" in stderr
    # The fd must also be restored after the command.
    os.write(1, b"restored\n")
    assert capfd.readouterr().out == "restored\n"


def test_doctor_cache_disk_ancestor(tmp_path, monkeypatch, capsys):
    from huggingface_hub import constants

    from tenet.cli.commands import doctor

    cache = tmp_path / "missing" / "hub"
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(cache))
    paths = []
    original = doctor.shutil.disk_usage

    def usage(path):
        paths.append(path)
        return original(path)

    monkeypatch.setattr(doctor.shutil, "disk_usage", usage)
    data, _ = envelope(capsys, ["--json", "doctor"])
    assert data["data"]["cache_disk"]["path"] == str(tmp_path)
    assert tmp_path in paths
    assert data["data"]["cache_disk"]["free_bytes"] >= 0


def test_doctor_packaging_is_a_direct_runtime_dependency():
    from importlib.metadata import requires

    from packaging.requirements import Requirement

    dependencies = [Requirement(value) for value in requires('tenet-steer')]
    assert any(req.name == 'packaging' and req.marker is None for req in dependencies)


@pytest.mark.parametrize("status", range(1, 7))
def test_result_specific_error_preserves_data(monkeypatch, capsys, status):
    error = {"code": "partial_result", "message": "Saved the available report"}
    custom_handler(monkeypatch, lambda args: Result({"saved": True}, status, error=error))
    data, _ = envelope(capsys, ["version", "--json"], status)
    assert data["data"] == {"saved": True} and data["error"] == error
    assert cli.main(["version", "--quiet"]) == status
    captured = capsys.readouterr()
    assert not captured.out and "partial_result: Saved the available report" in captured.err


@pytest.mark.parametrize("status,error", [
    (0, {"code": "failure", "message": "bad"}),
    (1, {"code": "failure"}),
    (1, {"code": "failure", "message": 1}),
    (1, {"code": "", "message": "bad"}),
    (1, "failure"),
])
def test_result_invalid_error_is_one_failure_envelope(monkeypatch, capsys, status, error):
    custom_handler(monkeypatch, lambda args: Result({"saved": True}, status, error=error))
    data, _ = envelope(capsys, ["version", "--json"], 1)
    assert data["data"] is None
    assert data["error"] == {"code": "failure", "message": "command returned an invalid structured error"}
