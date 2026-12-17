import json
from pathlib import Path

import pytest

from tenet.cli.main import main

EXAMPLES = Path(__file__).resolve().parents[2] / "examples" / "files"


@pytest.mark.parametrize("command", ["validate", "audit", "digest"])
def test_file_commands(command, capsys):
    assert main(["file", command, str(EXAMPLES / "conditional-cap.tenet.safetensors"), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["ok"] and data["error"] is None
    assert data["command"] == f"file {command}"
    if command == "audit":
        assert data["data"]["gates"][0]["firing_rate"] == "not measured"
    assert main(["file", command, str(EXAMPLES / "push.tenet.safetensors")]) == 0
    assert capsys.readouterr().out.strip()


@pytest.mark.parametrize("command", ["validate", "audit", "digest"])
def test_invalid_file(command, tmp_path, capsys):
    path = tmp_path / "bad.tenet.safetensors"
    path.write_bytes(b"benign invalid container")
    assert main(["file", command, str(path), "--json"]) == 3
    data = json.loads(capsys.readouterr().out)
    assert not data["ok"] and data["error"]
    assert main(["file", command, str(tmp_path / "missing"), "--json"]) == 3
    assert not json.loads(capsys.readouterr().out)["ok"]


def test_profile_commands(tmp_path, capsys):
    assert main(["profile", "validate", str(EXAMPLES / "profile.json"), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["data"]["valid"]
    path = tmp_path / "profile.json"
    path.write_text('{"name":"bad","files":[{"path":"missing"}]}')
    assert main(["profile", "validate", str(path), "--json"]) == 3
    assert json.loads(capsys.readouterr().out)["error"]["code"] == "invalid_profile"


def test_profile_swapped_file(tmp_path, capsys):
    import shutil

    from tenet.format.build import Profile

    target = tmp_path / "a.tenet.safetensors"
    shutil.copyfile(EXAMPLES / "push.tenet.safetensors", target)
    path = tmp_path / "profile.json"
    Profile.from_files(name="pinned", base_dir=tmp_path, files=[{"path": target.name}]).save(path)
    shutil.copyfile(EXAMPLES / "conditional-cap.tenet.safetensors", target)
    assert main(["profile", "validate", str(path), "--json"]) == 3
    assert json.loads(capsys.readouterr().out)["error"]["code"] == "profile_digest_mismatch"
