"""POST /api/jobs refuses a job that would download a pinned base unless confirmed. Offline."""

from unittest.mock import AsyncMock, Mock

import huggingface_hub.constants
import pytest
from fastapi.testclient import TestClient

from tenet.app import jobs
from tenet.app.server import create_app
from tenet.engine import catalog
from tenet.engine.models import MODELS
from tenet.engine.runtime_files import RUNTIME_FILES, RuntimeFiles

SMALL = "qwen3-0.6b"


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(jobs.JobManager, "known_commands", AsyncMock(return_value={"extract", "eval"}))
    monkeypatch.setattr(jobs.JobManager, "submit", AsyncMock(return_value={"id": "job"}))
    key = MODELS[SMALL].hf_repo, MODELS[SMALL].revision
    monkeypatch.setitem(RUNTIME_FILES, key, RuntimeFiles(4, {"config.json": 2, "model.safetensors": 1}))
    app = create_app(tmp_path / "runs")
    with TestClient(app, base_url="http://localhost") as client:
        client.submit = app.state.jobs.submit
        yield client


def test_requeue_checks_saved_command_again(client):
    manager = client.app.state.jobs
    job = manager.jobs["j"] = {"state": "failed", "argv": ["extract", "--model", SMALL, "--json"]}
    manager.requeue = Mock(return_value=job)
    url = "/api/jobs/j/requeue"
    assert client.post(url).json()["detail"]["code"] == "download_required"
    assert client.post(url, json={"confirm_download": "yes"}).status_code == 422
    manager.requeue.assert_not_called()
    assert client.post(url, json={"confirm_download": True}).status_code == 200
    manager.requeue.assert_called_once_with(job)


def test_endpoint_identifiers_need_no_local_download(client):
    for cmd in (["bench", "blue"], ["concept", "generate", "--writer=local", "--writer", "openai"]):
        assert client.post("/api/jobs", json={"argv": [*cmd, "--model", SMALL]}).status_code == 200


@pytest.mark.parametrize("flag", [["--model", SMALL], [f"--model={SMALL}"], ["--model", MODELS[SMALL].hf_repo],
                                  ["--model=qwen3-1.7b", "--model", SMALL, "--", "--model=qwen3-1.7b"]])
def test_uncached_model_needs_confirmation(client, flag):
    spec = MODELS[SMALL]
    argv = ["extract", "concept", *flag]
    refused = client.post("/api/jobs", json={"argv": argv})
    assert refused.status_code == 409
    assert refused.json() == {"detail": {"code": "download_required", "model": SMALL, "repo": spec.hf_repo,
                                         "revision": spec.revision, "download_bytes": 3}}
    client.submit.assert_not_awaited()
    accepted = client.post("/api/jobs", json={"argv": argv, "confirm_download": True})
    assert accepted.status_code == 200
    client.submit.assert_awaited_once_with(argv, None)


def test_cached_unknown_and_modelless_jobs_pass(client):
    snapshot = catalog.snapshot_dir(MODELS[SMALL])
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text("{}")
    (snapshot / "model.safetensors").write_bytes(b"w")
    for argv in (["extract", "--model", SMALL], ["extract", "--model", "local-unregistered"], ["eval"]):
        assert client.post("/api/jobs", json={"argv": argv}).status_code == 200
    assert client.post("/api/jobs", json={"argv": ["eval"], "confirm_download": "yes"}).status_code == 422


def test_cache_only_command_is_refused_even_when_confirmed(client):
    """Evaluation, tuning and inspection require an already cached base."""
    spec = MODELS[SMALL]
    argv = ["eval", "--model", SMALL]
    for body in ({"argv": argv}, {"argv": argv, "confirm_download": True}):
        refused = client.post("/api/jobs", json=body)
        assert refused.status_code == 409
        assert refused.json() == {"detail": {"code": "model_not_downloaded", "model": SMALL, "repo": spec.hf_repo,
                                             "revision": spec.revision, "download_bytes": 3}}
    client.submit.assert_not_awaited()


@pytest.mark.parametrize("action", ["prepare", "reference"])
def test_parity_default_and_override(client, action):
    from tenet.engine.models import REFERENCE

    argv = ["quant-parity", "--json", action, "garden.tenet.safetensors"]
    argv.extend(["--work", "runs"] if action == "reference" else
                ["--out", "output.tenet.safetensors", "--rel", "1", "--sign-agree", "1"])
    refused = client.post("/api/jobs", json={"argv": argv})
    assert refused.status_code == 409
    assert refused.json()["detail"] == catalog.download_required(REFERENCE)
    override = client.post("/api/jobs", json={"argv": [*argv, "--model=" + SMALL]})
    assert override.json()["detail"] == catalog.download_required(SMALL)
    client.submit.assert_not_awaited()
    assert client.post("/api/jobs", json={"argv": argv, "confirm_download": True}).status_code == 200


def test_parity_checks_only_actual_inputs(client, monkeypatch):
    from tenet.engine.models import REFERENCE

    for action in ("skip", "report"):
        assert client.post("/api/jobs", json={"argv": ["quant-parity", action]}).status_code == 200
    argv = ["quant-parity", "measure", "--checkpoint", "fixture/checkpoint@" + MODELS[SMALL].revision]
    detail = client.post("/api/jobs", json={"argv": argv}).json()["detail"]
    assert detail["repo"] == "fixture/checkpoint" and detail["download_bytes"] is None
    spec = MODELS[REFERENCE]
    sizes = {"tokenizer.json": 2, "model.safetensors": 3}
    monkeypatch.setitem(RUNTIME_FILES, (spec.hf_repo, spec.revision), RuntimeFiles(1, sizes))
    argv = ["quant-parity", "ingest", "garden.tenet.safetensors", "--name", "sample",
            "--external", "example", "--work", "runs"]
    detail = client.post("/api/jobs", json={"argv": argv}).json()["detail"]
    assert detail["download_bytes"] == 2
    snapshot = catalog.snapshot_dir(spec)
    snapshot.mkdir(parents=True)
    (snapshot / "tokenizer.json").write_text("{}")
    assert client.post("/api/jobs", json={"argv": argv}).status_code == 200
    reference = ["quant-parity", "reference", "garden.tenet.safetensors", "--work", "runs"]
    assert client.post("/api/jobs", json={"argv": reference}).status_code == 409
    partial = ["quant-parity", "measure", "--checkpoint", f"{spec.hf_repo}@{spec.revision}"]
    assert client.post("/api/jobs", json={"argv": partial}).json()["detail"]["download_bytes"] == 3
    (snapshot / "model.safetensors").write_bytes(b"xyz")
    assert client.post("/api/jobs", json={"argv": reference}).status_code == 200


@pytest.fixture
def cached_base(client):
    snapshot = catalog.snapshot_dir(MODELS[SMALL])
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text("{}")
    (snapshot / "model.safetensors").write_bytes(b"w")
    return ["eval", "--model", SMALL]


def test_eval_lists_both_judges_before_submit(client, cached_base):
    from tenet.cli.commands.eval import selected_judges
    from tenet.eval.judge_downloads import JUDGE_FILES

    response = client.post("/api/jobs", json={"argv": cached_base})
    assert response.status_code == 409
    detail = response.json()["detail"]
    assert detail["code"] == "download_required"
    expected = []
    for role, judge in selected_judges(None).items():
        pin = judge.pin
        files = JUDGE_FILES[pin.repo, pin.revision]
        assert files.weights_bytes > 0
        expected.append(dict(role=role, model=judge.name, repo=pin.repo, revision=pin.revision,
                             download_bytes=files.download_bytes))
    assert len(expected) == 2 and detail["judges"] == expected
    assert detail["download_bytes"] == sum(j["download_bytes"] for j in expected)
    client.submit.assert_not_awaited()
    assert client.post("/api/jobs", json={"argv": cached_base, "confirm_download": True}).status_code == 200
    client.submit.assert_awaited_once_with(cached_base, None)


def test_eval_roles_partial_cache_and_retry(client, cached_base, monkeypatch):
    from pathlib import Path

    from huggingface_hub.file_download import repo_folder_name

    from tenet.eval.judge_downloads import JUDGE_FILES
    from tenet.eval.judges.wildguard import WildGuard

    pin = WildGuard.pin
    snapshot = (Path(huggingface_hub.constants.HF_HUB_CACHE) / repo_folder_name(repo_id=pin.repo, repo_type="model")
                / "snapshots" / pin.revision)
    snapshot.mkdir(parents=True)
    monkeypatch.setitem(JUDGE_FILES, (pin.repo, pin.revision), RuntimeFiles(1, {"config.json": 2, "weights": 3}))
    (snapshot / "config.json").write_text("{}")
    (snapshot / "weights").write_bytes(b"x")
    argv = [*cached_base, "--judge=primary", "--judge", "primary", "--json"]
    manager = client.app.state.jobs
    job = manager.jobs["j"] = {"state": "failed", "argv": argv}
    manager.requeue = Mock(return_value=job)
    url = "/api/jobs/j/requeue"
    detail = client.post(url).json()["detail"]
    assert [(j["role"], j["download_bytes"]) for j in detail["judges"]] == [("primary", 3)]
    manager.requeue.assert_not_called()
    assert client.post(url, json={"confirm_download": True}).status_code == 200
    (snapshot / "weights").write_bytes(b"xyz")
    assert client.post("/api/jobs", json={"argv": argv}).status_code == 200
    detail = client.post("/api/jobs", json={"argv": cached_base}).json()["detail"]
    assert [j["role"] for j in detail["judges"]] == ["second"]


def test_diagnostic_and_report_skip_judges(client, cached_base):
    from tenet.eval.presets import optional_suites

    for args in (["--suite", next(iter(optional_suites()))], ["report", "garden", "--out", "page.html"]):
        assert client.post("/api/jobs", json={"argv": [*cached_base, *args]}).status_code == 200
