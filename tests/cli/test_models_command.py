"""`tenet models list|pull`, offline: the Hub API and downloads are stubbed."""

import json

import huggingface_hub
import huggingface_hub.constants
import huggingface_hub.errors
import pytest

from tenet.cli.main import main
from tenet.engine import catalog
from tenet.engine.models import MODELS


@pytest.fixture
def offline(tmp_path, monkeypatch):
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")

    class Api:
        def model_info(self, *a, **k):
            pytest.fail("offline listing must not call the Hub")

    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    monkeypatch.delenv("TENET_JOB_ID", raising=False)


def envelope(capsys):
    return json.loads(capsys.readouterr().out)


def test_list_json(offline, capsys):
    assert main(["models", "list", "--json"]) == 0
    document = envelope(capsys)
    assert document["ok"] and document["command"] == "models list"
    models = document["data"]["models"]
    assert [m["name"] for m in models] == list(MODELS)
    assert sum(m["recommended"] for m in models) == 1
    assert all(m["download_bytes"] > 0 for m in models)
    assert set(models[0]) == {"name", "repo", "revision", "reference", "validated", "download_bytes", "cached",
                              "weights_bytes", "memory_estimate_bytes", "fits", "recommended"}


def test_list_text(offline, capsys):
    assert main(["models", "list"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("Auto device: ") and "recommended" in out


def test_pull_exit_codes(offline, monkeypatch, capsys):
    assert main(["models", "pull", "not-a-model", "--json"]) == 3
    assert envelope(capsys)["error"]["code"] == "validation_failed"

    def unreachable(*a, **k):
        raise huggingface_hub.errors.LocalEntryNotFoundError("not cached")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", unreachable)
    assert main(["models", "pull", "qwen3-0.6b", "--json"]) == 5
    captured = capsys.readouterr()
    document = json.loads(captured.out)
    assert document["error"]["code"] == "unavailable" and "HF_HUB_OFFLINE" in document["error"]["message"]


@pytest.mark.parametrize("job", [False, True])
def test_pull_progress_on_stderr_only(offline, monkeypatch, capsys, job):
    spec = MODELS["qwen3-0.6b"]
    if job:
        monkeypatch.setenv("TENET_JOB_ID", "test")

    def pull(name, *, progress):
        total = catalog.download_status(name)["download_bytes"]
        progress(500_000_000, total)
        progress(total, total)
        return {"name": name, "repo": spec.hf_repo, "revision": spec.revision,
                "download_bytes": total, "downloaded": True, "cached": True}

    monkeypatch.setattr(catalog, "pull", pull)
    assert main(["models", "pull", spec.name, "--json"]) == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out)["data"]["downloaded"]
    assert f"Downloading {spec.name} ({spec.hf_repo}@{spec.revision[:7]}) 1.5 GB" in captured.err
    lines = captured.err.splitlines()
    if job:
        assert lines[-2].startswith("tenet-progress:")
        assert json.loads(lines[-2].removeprefix("tenet-progress:"))["step"] == 500_000_000
    else:
        assert lines[-2:] == ["Downloaded 0.50 GB of 1.51 GB", "Downloaded 1.51 GB of 1.51 GB"]
