"""Guard the archive gate against accidental inclusion of run data or weights."""

import pytest

from .check_artifacts import LIMIT, check_members


@pytest.mark.parametrize("name", [
    "tenet/results/report.json", "tenet/web/node_modules/a.js", "tenet/sealed/data.json",
    "tenet/model.safetensors", "tenet/model.gguf", "../outside.py", "/outside.py",
    "tenet/app/dist/assets/index.js.map",
])
def test_rejects_forbidden_members(name):
    with pytest.raises(SystemExit):
        check_members([(name, 1)])


def test_rejects_large_archives_and_examples():
    for members in [[("tenet/code.py", LIMIT + 1)],
                    [("tenet/examples/push.tenet.safetensors", 64 * 1024)]]:
        with pytest.raises(SystemExit):
            check_members(members)


def test_accepts_small_synthetic_example():
    check_members([("tenet/examples/push.tenet.safetensors", 4096)])


@pytest.mark.parametrize("declaration", [
    "Other/Proprietary License", "Proprietary", "CC-BY-SA-4.0", "EUPL-1.2",
    "SSPL-1.0", "BUSL-1.1", "UNKNOWN", "MIT OR Proprietary", "MIT; GPL-3.0",
])
def test_unreviewed_licences_fail_closed(declaration):
    from types import SimpleNamespace

    from tools.dependency_licences import review_flags

    dist = SimpleNamespace(metadata={"License-Expression": declaration})
    assert review_flags({"example": (dist, set())}) == ["example"]


@pytest.mark.parametrize("declaration", [
    "MIT", "BSD-2-Clause", "Apache Software License", "ISC License (ISCL)",
    "Python Software Foundation License", "MIT License; BSD License",
    "Boost Software License 1.0 (BSL-1.0)", "CNRI Python License (CNRI-Python)",
    "Apache-2.0 OR BSD-2-Clause", "Apache-2.0 WITH LLVM-exception AND MIT",
    "BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0",
])
def test_permissive_declarations(declaration):
    from tools.dependency_licences import permissive

    assert permissive(declaration)


def test_reviewed_exceptions_are_scoped_to_declaration():
    from types import SimpleNamespace

    from tools.dependency_licences import review_flags

    def found(name, declaration):
        return {name: (SimpleNamespace(metadata={"License-Expression": declaration}), set())}

    assert not review_flags(found("certifi", "MPL-2.0"))
    assert not review_flags(found("tqdm", "MPL-2.0 AND MIT"))
    assert review_flags(found("certifi", "Proprietary"))
    assert review_flags(found("other", "MPL-2.0"))


def test_notice_covers_core_and_non_dev_extras():
    from tools.dependency_licences import check_notice

    project = {"dependencies": ["one_pkg>=1"], "optional-dependencies": {
        "app": ["two-pkg; sys_platform == 'linux'"], "dev": ["pytest"],
    }}
    with pytest.raises(SystemExit, match="two-pkg"):
        check_notice(project, "| one-pkg | 1 | core | MIT |")
    check_notice(project, "| one-pkg | 1 | core | MIT |\n| two_pkg | 1 | app | MIT |")


def test_inventory_exits_nonzero_for_unreviewed_licence(monkeypatch, capsys):
    from types import SimpleNamespace

    from tools import dependency_licences as inventory

    dist = SimpleNamespace(version="1", metadata={"License-Expression": "Proprietary"})
    monkeypatch.setattr(inventory, "runtime_distributions", lambda _: ([], {"example": (dist, set())}))
    monkeypatch.setattr("sys.argv", ["dependency_licences.py"])
    monkeypatch.setitem(__import__("sys").modules, "tenet.eval.registry", SimpleNamespace(REGISTRY={}))
    with pytest.raises(SystemExit) as result:
        inventory.main()
    assert result.value.code == 1
    assert "example" in capsys.readouterr().out.split("Runtime licence review flags")[1]


def test_archive_gate_runs_under_optimization(tmp_path):
    import subprocess
    import sys
    import zipfile
    from pathlib import Path

    archive = tmp_path / "bad.whl"
    with zipfile.ZipFile(archive, "w") as wheel:
        wheel.writestr("results/report.json", "{}")
    script = Path(__file__).with_name("check_artifacts.py")
    result = subprocess.run([sys.executable, "-O", str(script), str(archive)], capture_output=True)
    assert result.returncode != 0
    assert b"results/report.json" in result.stderr


@pytest.mark.parametrize("fields", [
    {"Classifier": ["License :: Other/Proprietary License"]},
    {"License": "Proprietary"},
    {"License-Expression": "SSPL-1.0", "Classifier": ["License :: OSI Approved :: MIT License"]},
])
def test_metadata_sources_cannot_hide_non_permissive_licences(fields):
    from types import SimpleNamespace

    from tools.dependency_licences import review_flags

    class Metadata(dict):
        def get_all(self, key, default):
            return self.get(key, default)

    dist = SimpleNamespace(metadata=Metadata(fields))
    assert review_flags({"example": (dist, set())}) == ["example"]


def test_packaged_examples_match_checkout():
    from importlib.resources import files
    from pathlib import Path

    originals = Path(__file__).resolve().parents[2] / "examples/files"
    if not originals.is_dir():
        pytest.skip("checkout-only comparison; source examples are not distributed")
    packaged = files("tenet.format").joinpath("examples")
    for name in ("push.tenet.safetensors", "conditional-cap.tenet.safetensors",
                 "profile.json", "binding.json"):
        assert packaged.joinpath(name).read_bytes() == (originals / name).read_bytes()


def test_wheel_requires_examples_inside_package(tmp_path):
    import zipfile

    from .check_artifacts import check

    wheel = tmp_path / "synthetic.whl"
    required = ["tenet/concepts/data/concepts/uppercase.json",
                "tenet/concepts/data/sets/harmless-en.json",
                "tenet/app/dist/index.html", "tenet/app/dist/THIRD_PARTY_LICENSES.txt",
                "tenet/app/dist/assets/index-test.js"]
    examples = ["push.tenet.safetensors", "conditional-cap.tenet.safetensors",
                "profile.json", "binding.json"]
    for prefix in ("tenet_steer.data/data/share/tenet/examples/", "tenet/format/examples/"):
        with zipfile.ZipFile(wheel, "w") as archive:
            for name in required + [prefix + name for name in examples]:
                archive.writestr(name, b"synthetic")
        if prefix.startswith("tenet_steer.data"):
            with pytest.raises(SystemExit, match="missing tenet/format/examples"):
                check(wheel)
        else:
            check(wheel)


def test_build_collects_nested_production_licences(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    from tools.build_release import write_licences

    web = tmp_path / "web"
    staged = tmp_path / "dist"
    staged.mkdir()
    dependencies = {}
    for name in ("direct", "direct/node_modules/@scope/nested"):
        directory = web / "node_modules" / name
        directory.mkdir(parents=True)
        (directory / "LICENSE.md").write_text(f"Copyright {name}\nPermission notice")
        dependencies[name] = {"version": "1.2.3", "path": str(directory)}
    nested = dependencies.pop("direct/node_modules/@scope/nested")
    dependencies["direct"]["dependencies"] = {"@scope/nested": nested}

    def npm(command, **kwargs):
        assert command == ["npm", "ls", "--omit=dev", "--all", "--json", "--long"]
        assert kwargs["cwd"] == web and kwargs["check"]
        return SimpleNamespace(stdout=json.dumps({"dependencies": dependencies}))

    monkeypatch.setattr("tools.build_release.subprocess.run", npm)
    write_licences(web, staged)
    notice = (staged / "THIRD_PARTY_LICENSES.txt").read_text()
    assert "direct@1.2.3" in notice and "@scope/nested@1.2.3" in notice
    assert "Copyright direct\nPermission notice" in notice
    assert "Copyright direct/node_modules/@scope/nested\nPermission notice" in notice
    (web / "node_modules/direct/LICENSE.md").unlink()
    with pytest.raises(SystemExit, match="Missing licence text for direct"):
        write_licences(web, staged)


@pytest.mark.parametrize("kind", ["wheel", "sdist"])
def test_archives_require_bundled_licences(tmp_path, kind):
    import io
    import tarfile
    import zipfile

    from .check_artifacts import check

    members = ["tenet/concepts/data/concepts/uppercase.json",
               "tenet/concepts/data/sets/harmless-en.json", "tenet/app/dist/index.html",
               "tenet/app/dist/assets/index-test.js"] + [
                   "tenet/format/examples/" + name for name in (
                       "push.tenet.safetensors", "conditional-cap.tenet.safetensors",
                       "profile.json", "binding.json")]
    archive = tmp_path / ("synthetic.whl" if kind == "wheel" else "synthetic.tar.gz")
    for include_notice in (False, True):
        contents = members + (["tenet/app/dist/THIRD_PARTY_LICENSES.txt"] if include_notice else [])
        if kind == "wheel":
            with zipfile.ZipFile(archive, "w") as output:
                for name in contents:
                    output.writestr(name, b"synthetic")
        else:
            with tarfile.open(archive, "w:gz") as output:
                for name in contents:
                    member = tarfile.TarInfo("synthetic/" + name)
                    member.size = len(b"synthetic")
                    output.addfile(member, io.BytesIO(b"synthetic"))
        if include_notice:
            check(archive)
        else:
            with pytest.raises(SystemExit, match="missing tenet/app/dist/THIRD_PARTY_LICENSES.txt"):
                check(archive)


@pytest.mark.parametrize("error", ["url", "disconnect", "reset", "timeout"])
def test_app_smoke_retries_startup_connections(monkeypatch, error):
    import http.client
    from unittest.mock import MagicMock
    from urllib.error import URLError

    from . import installed_smoke

    exception = {"url": URLError("starting"), "disconnect": http.client.RemoteDisconnected(),
                 "reset": ConnectionResetError(), "timeout": TimeoutError()}[error]
    html = MagicMock(status=200)
    html.headers.get_content_type.return_value = "text/html"
    html.read.return_value = b'<script src="/assets/index-abc123.js"></script>'
    js = MagicMock(status=200)
    js.headers.get_content_type.return_value = "text/javascript"
    js.read.return_value = b"// benign asset"
    responses = []
    for response in (html, js):
        context = MagicMock()
        context.__enter__.return_value = response
        responses.append(context)
    monkeypatch.setattr(installed_smoke, "urlopen", MagicMock(side_effect=[exception, *responses]))
    process = MagicMock()
    process.poll.return_value = None
    monkeypatch.setattr(installed_smoke.subprocess, "Popen", MagicMock(return_value=process))
    monkeypatch.setattr(installed_smoke.time, "sleep", lambda _: None)
    installed_smoke.smoke_app("tenet", {})
    process.terminate.assert_called_once()
    process.wait.assert_called_once()


def test_smoke_passes_live_listener_to_installed_cli(monkeypatch):
    import socket

    from . import installed_smoke

    class SpawnObserved(Exception):
        pass

    def inspect_spawn(command, *, pass_fds, **kwargs):
        fd, = pass_fds
        assert command == ["/installed/bin/tenet", "app", "--fd", str(fd)]
        with socket.fromfd(fd, socket.AF_INET, socket.SOCK_STREAM) as listener:
            host, port = listener.getsockname()
            assert host == "127.0.0.1" and port > 0
            with socket.create_connection((host, port), timeout=2):
                pass
        raise SpawnObserved

    monkeypatch.setattr(installed_smoke.subprocess, "Popen", inspect_spawn)
    with pytest.raises(SpawnObserved):
        installed_smoke.smoke_app("/installed/bin/tenet", {})


def test_agentdojo_transitive_dependencies_are_inventoried(monkeypatch):
    from email.message import Message
    from types import SimpleNamespace

    from tools import dependency_licences as inventory

    agentdojo = Message()
    agentdojo["Classifier"] = "License :: OSI Approved :: MIT License"
    packages = {
        'agentdojo': SimpleNamespace(version='1', requires=['synthetic-child'], metadata=agentdojo),
        'synthetic-child': SimpleNamespace(version='1', requires=[], metadata={'License-Expression': 'GPL-3.0'}),
    }
    monkeypatch.setattr(inventory.metadata, 'distribution', packages.__getitem__)
    extras, found = inventory.runtime_distributions({
        'dependencies': [], 'optional-dependencies': {'agentdojo': ['agentdojo==1'], 'dev': ['pytest']}})
    assert extras == ['agentdojo'] and set(found) == set(packages)
    assert inventory.review_flags(found) == ['synthetic-child']
