"""Offline adapter checks; no models, provider credentials or network access."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

from tenet.engine.models import get_spec

spec = importlib.util.spec_from_file_location("container_entrypoint", Path(__file__).with_name("entrypoint.py"))
entrypoint = importlib.util.module_from_spec(spec)
spec.loader.exec_module(entrypoint)


@pytest.fixture
def available(monkeypatch):
    monkeypatch.setattr(entrypoint.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=0))
    monkeypatch.setattr(entrypoint, "prepare_storage", lambda env: None)
    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda **kwargs: "snapshot")


def test_missing_cli_fails_before_download(monkeypatch):
    monkeypatch.setattr(entrypoint.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=2))
    with pytest.raises(ValueError, match="CLI module lands"):
        entrypoint.command(["serve"], {})


def test_app_token_stays_in_environment(available):
    args = entrypoint.command(["app", "--workers", "1"], {"TENET_TOKEN": "benign-test-token"})
    assert args == [
        "tenet", "app", "--host", "0.0.0.0", "--port", "8080", "--runs-dir",
        "/workspace/runs", "--workers", "1",
    ]


@pytest.mark.parametrize("env", [
    {}, {"TENET_ALLOW_NO_TOKEN": "0"},
    {"TENET_ALLOW_NO_TOKEN": "1", "TENET_BIND": "0.0.0.0"},
    {"TENET_ALLOW_NO_TOKEN": "1", "TENET_BIND": "::"},
    {"TENET_ALLOW_NO_TOKEN": "1", "TENET_BIND": "public.example"},
])
def test_app_rejects_missing_auth_before_cli_or_download(monkeypatch, env):
    monkeypatch.setattr(entrypoint.subprocess, "run", lambda *a, **kw: pytest.fail("CLI started"))
    with pytest.raises(ValueError, match="Set TENET_TOKEN"):
        entrypoint.command(["app"], env)


def test_loopback_opt_out_cannot_bypass_cli_auth(available):
    with pytest.raises(ValueError, match="Set TENET_TOKEN"):
        entrypoint.command(["app"], {"TENET_ALLOW_NO_TOKEN": "1", "TENET_BIND": "127.0.0.1"})


def test_public_app_with_token(available):
    assert entrypoint.command(["app"], {
        "TENET_BIND": "0.0.0.0", "TENET_TOKEN": "benign-test-token",
    })[:2] == ["tenet", "app"]


@pytest.mark.parametrize("revision", ["", "main", "../cache", "not-a-model-revision"])
def test_revision_required_before_network(available, monkeypatch, revision):
    def no_download(**kwargs):
        pytest.fail("Invalid configuration must not download")

    monkeypatch.setattr("huggingface_hub.snapshot_download", no_download)
    with pytest.raises(ValueError, match="verified 40-character commit"):
        entrypoint.command(["serve"], {"TENET_MODEL_REVISION": revision})


@pytest.mark.parametrize("mode", ["serve", "app"])
def test_model_arguments_match_real_cli(available, monkeypatch, tmp_path, mode):
    from tenet.cli import Result
    from tenet.cli.commands import app, serve
    from tenet.cli.main import main

    calls = []
    def run(args):
        calls.append(args)
        return Result(None)
    monkeypatch.setattr(app if mode == "app" else serve, "run", run)
    base = get_spec("qwen3.5-4b")
    env = {"TENET_MODEL": base.hf_repo, "TENET_MODEL_REVISION": base.revision,
           "TENET_TOKEN": "benign-test-token", "TENET_APP_INFERENCE": "1",
           "TENET_RUNS_DIR": str(tmp_path)}
    args = entrypoint.command([mode], env)
    assert "--revision" not in args
    assert main(args[1:]) == 0
    assert calls[0].model == base.name
    if mode == "serve":
        assert Path(calls[0].files) == tmp_path / "workspace/files"
    else:
        assert "--files" not in args
        assert calls[0].files is None
    assert "benign-test-token" not in args


def test_wrong_pinned_revision_fails_before_download(available):
    base = get_spec("qwen3.5-4b")
    with pytest.raises(ValueError, match="match the registered"):
        entrypoint.command(["serve"], {"TENET_MODEL": base.name, "TENET_MODEL_REVISION": "0" * 40})


def test_doctor_can_run_without_app_auth():
    assert entrypoint.command(["doctor", "--json"], {}) == ["tenet", "doctor", "--json"]


def test_storage_creates_missing_directories(tmp_path):
    env = {"TENET_RUNS_DIR": str(tmp_path / "runs"), "HF_HOME": str(tmp_path / "cache")}
    entrypoint.prepare_storage(env)
    assert all(Path(value).is_dir() for value in env.values())


@pytest.mark.parametrize("key", ["TENET_RUNS_DIR", "HF_HOME"])
def test_unwritable_storage_exits_before_download(monkeypatch, tmp_path, capsys, key):
    monkeypatch.setattr(entrypoint.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=0))
    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda **kw: pytest.fail("download"))
    for name in ("TENET_RUNS_DIR", "HF_HOME"):
        monkeypatch.setenv(name, str(tmp_path / name))
    def denied(*args, **kwargs):
        raise PermissionError("read-only volume")
    monkeypatch.setattr(entrypoint.tempfile, "TemporaryFile", denied)
    # Test each directory independently, including failure after the first passes.
    if key == "HF_HOME":
        calls = iter([False, True])
        def second_denied(*args, **kwargs):
            if next(calls):
                return denied()
            from contextlib import nullcontext
            return nullcontext()
        monkeypatch.setattr(entrypoint.tempfile, "TemporaryFile", second_denied)
    monkeypatch.setattr(entrypoint.sys, "argv", ["entrypoint.py", "serve"])
    assert entrypoint.main() == 2
    assert f"{key} must be writable" in capsys.readouterr().err


def test_prefetch_is_pinned_and_respects_offline_mode(available, monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda **kwargs: calls.append(kwargs))
    base = get_spec("qwen3.5-4b")
    entrypoint.command(["serve"], {"TENET_MODEL_REVISION": base.revision,
                                   "TENET_RUNS_DIR": str(tmp_path / "runs"),
                                   "HF_HOME": str(tmp_path / "cache"), "HF_HUB_OFFLINE": "1"})
    assert calls == [{"repo_id": base.hf_repo, "revision": base.revision,
                      "cache_dir": str(tmp_path / "cache/hub"), "local_files_only": True}]


@pytest.mark.parametrize("value", ["true", "yes", "1 ", "", "2"])
def test_invalid_app_inference_exits_with_configuration_error(monkeypatch, capsys, value):
    monkeypatch.setenv("TENET_TOKEN", "test-token")
    monkeypatch.setenv("TENET_APP_INFERENCE", value)
    monkeypatch.setattr(entrypoint.sys, "argv", ["entrypoint.py", "app"])
    assert entrypoint.main() == 2
    assert "TENET_APP_INFERENCE must be 0 or 1" in capsys.readouterr().err


def test_app_adapter_skips_incompatible_workspace_file(available, monkeypatch, tmp_path):
    import torch
    import uvicorn
    from fastapi.testclient import TestClient

    from tenet.cli.main import main
    from tenet.engine import load
    from tenet.format.binding import actual_binding
    from tenet.format.build import FileBuilder, additive
    from tenet.testing import tiny_loaded

    loaded = tiny_loaded("qwen3")
    root = tmp_path / "base"
    loaded.model.save_pretrained(root)
    loaded.tokenizer.save_pretrained(root)
    loaded.model.config._name_or_path = str(root)
    actual = actual_binding(loaded)
    binding = {k: getattr(actual, k) for k in (
        "weights_digest", "tokenizer_digest", "chat_template_digest", "dims", "source",
        "architecture", "model_family")}
    binding["weights_digest"] = "sha256:" + "0" * 64
    workspace = tmp_path / "custom-workspace"
    files = workspace / "files"
    files.mkdir(parents=True)
    FileBuilder("other", binding).add(additive(
        "push", [1], torch.ones((1, 64)), unit="abs")).save(files / "other.tenet.safetensors")
    monkeypatch.setenv("TENET_WORKSPACE_DIR", str(workspace))
    monkeypatch.setenv("TENET_TOKEN", "test-token")
    monkeypatch.setattr(load, "load_model", lambda *a, **k: loaded)
    apps = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **k: apps.append(app))
    args = entrypoint.command(["app", "--quiet"], {
        "TENET_TOKEN": "test-token", "TENET_APP_INFERENCE": "1",
        "TENET_MODEL_REVISION": get_spec("qwen3.5-4b").revision,
        "TENET_RUNS_DIR": str(tmp_path / "runs"),
        "TENET_FILES_DIR": str(tmp_path / "ignored"),
    })
    assert main(args[1:]) == 0
    with TestClient(apps[0], base_url="http://localhost") as client:
        info = client.get("/api/inference", headers={"Authorization": "Bearer test-token"}).json()
        assert info["enabled"] and info["files_dir"] == str(files)
        assert info["skipped"] == [{"source": "other.tenet.safetensors", "reason": "binding_mismatch"}]
        assert client.get("/v1/models", headers={"Authorization": "Bearer test-token"}).status_code == 200
