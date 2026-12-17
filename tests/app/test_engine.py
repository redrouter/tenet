"""Run-time model loading: GET/POST /api/engine with stubbed downloads and a tiny model."""

import asyncio
import gc
import threading
import time
import weakref
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import huggingface_hub
import huggingface_hub.constants
import pytest
from fastapi.testclient import TestClient
from starlette.requests import Request

from tenet.app.workspace import create_app
from tenet.engine import catalog, load
from tenet.engine.models import MODELS, REFERENCE
from tenet.engine.runtime_files import RUNTIME_FILES, RuntimeFiles
from tenet.testing import tiny_loaded

TOKEN = "test-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
SMALL, OTHER = "qwen3-0.6b", "qwen3-1.7b"
TINY = RuntimeFiles(parameters=4, sizes={"config.json": 2, "model.safetensors": 10})


def cache(name):
    """Write a complete stand-in snapshot for a pinned model."""
    snapshot = catalog.snapshot_dir(MODELS[name])
    snapshot.mkdir(parents=True, exist_ok=True)
    for file, size in TINY.sizes.items():
        (snapshot / file).write_bytes(b"w" * size)
    return str(snapshot)


@pytest.fixture
def hub(tmp_path, monkeypatch):
    """Offline cache in tmp; snapshot_download writes a complete revision, gated by `release`."""
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))

    monkeypatch.setattr(huggingface_hub.HfApi, "model_info", lambda *a, **kw: pytest.fail("unexpected Hub lookup"))
    state = SimpleNamespace(release=threading.Event(), pulls=[])
    state.release.set()

    for spec in MODELS.values():
        monkeypatch.setitem(RUNTIME_FILES, (spec.hf_repo, spec.revision), TINY)

    def snapshot_download(repo, *, revision, allow_patterns):
        state.pulls.append(repo)
        assert state.release.wait(10)
        assert allow_patterns == list(TINY.sizes)
        return cache(next(s.name for s in MODELS.values() if s.hf_repo == repo))

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    return state


@pytest.fixture
def loader(monkeypatch):
    """load_model returns a fresh tiny model per call and remembers weak references."""
    calls, models = [], []

    def load_model(name, device):
        calls.append((name, device))
        if name == "broken":
            raise OSError("weights missing at /home/user/private/model.bin")
        loaded = tiny_loaded("qwen3")
        models.append(weakref.ref(loaded.model))
        return loaded

    monkeypatch.setattr(load, "load_model", load_model)
    return calls, models


@pytest.fixture
def client(tmp_path, hub, loader):
    app = create_app(tmp_path / "runs", TOKEN, workspace_dir=tmp_path / "workspace")
    with TestClient(app, base_url="http://localhost", headers=AUTH) as client:
        yield client


def wait_state(client, *states):
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        body = client.get("/api/engine").json()
        if body["state"] in states:
            return body
        time.sleep(0.02)
    pytest.fail(f"engine did not reach {states}: {body}")


def load_model(client, name=SMALL, **extra):
    return client.post("/api/engine/load", json={"model": name, "device": "cpu", **extra})


def test_off_payload(client):
    body = client.get("/api/engine").json()
    assert {k: body[k] for k in ("state", "model", "device", "revision", "error", "progress", "started")} == {
        "state": "off", "model": None, "device": None, "revision": None, "error": None,
        "progress": None, "started": None}
    assert [m["name"] for m in body["models"]] == list(MODELS)
    assert [m["name"] for m in body["models"] if m["recommended"]] == [REFERENCE]
    assert set(body["devices"]) == {"auto", "devices"}
    assert client.get("/api/devices").json()["auto"] == body["devices"]["auto"]
    off = client.post("/v1/chat/completions", json={})
    assert off.status_code == 503 and off.json()["error"] == {
        "message": "No model is loaded", "type": "model_not_loaded", "state": "off"}
    assert client.get("/v1/models", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.post("/v1/chat/completions", json={}, headers={"Origin": "http://evil.test"}).status_code == 403
    assert client.post("/api/engine/load", json={"model": SMALL},
                       headers={"Origin": "http://evil.test"}).status_code == 403


def test_engine_routes_work_through_a_tunnel(client, hub, loader):
    """`ssh -L 8001:127.0.0.1:8000`: the app listens on 8000, the browser says 8001."""
    tunnel = {"Host": "127.0.0.1:8001", "Origin": "http://127.0.0.1:8001", "Sec-Fetch-Site": "same-origin"}

    def send(method, path, body=None, **headers):
        return client.request(method, f"http://127.0.0.1:8000{path}", json=body, headers={**tunnel, **headers})

    load = {"model": SMALL, "device": "cpu", "confirm_download": True}
    writes = [("/api/engine/load", load), ("/api/engine/reload-files", None), ("/api/engine/unload", None),
              ("/v1/chat/completions", {})]
    # A page on another site or another local port is refused before anything starts.
    for origin in ("http://evil.test", "http://127.0.0.1:8000", "http://localhost:8001"):
        assert [send("POST", path, body, Origin=origin).status_code for path, body in writes] == [403] * 4
    assert hub.pulls == [] and loader[0] == []

    assert send("GET", "/api/engine").json()["state"] == "off"
    assert send("POST", "/api/engine/load", load).status_code == 202
    assert wait_state(client, "ready", "error")["state"] == "ready"
    assert send("POST", "/api/engine/reload-files").status_code == 200
    chat = send("POST", "/v1/chat/completions", {"model": "tiny-qwen3", "max_tokens": 2, "messages": [
        {"role": "user", "content": "Name a fruit."}]})
    assert chat.status_code == 200, chat.text
    assert send("POST", "/api/engine/unload").json()["state"] == "off"


def test_validation(client):
    assert load_model(client, "not-a-model").status_code == 422
    assert load_model(client, device="tpu").status_code == 422
    assert load_model(client, device="cuda:99").status_code == 422
    assert client.post("/api/engine/load", json={"model": SMALL, "extra": 1}).status_code == 422
    assert client.post("/api/engine/reload-files").status_code == 409


def test_download_confirmation_load_and_unload(client, hub, loader):
    spec = MODELS[SMALL]
    refused = load_model(client)
    assert refused.status_code == 409 and refused.json() == {"detail": {
        "code": "download_required", "model": SMALL, "repo": spec.hf_repo,
        "revision": spec.revision, "download_bytes": TINY.download_bytes}}
    hub.release.clear()
    started = load_model(client, confirm_download=True)
    assert started.status_code == 202, started.text
    body = started.json()
    assert body["state"] == "downloading" and body["model"] == SMALL and body["device"] == "cpu"
    assert body["progress"]["phase"] == "download" and body["started"]
    # One load at a time; unload waits too.
    assert load_model(client, OTHER, confirm_download=True).status_code == 409
    assert client.post("/api/engine/unload").status_code == 409
    loading = client.post("/v1/chat/completions", json={})
    assert loading.status_code == 503 and loading.json()["error"]["message"] == "A model is loading"
    hub.release.set()
    ready = wait_state(client, "ready", "error")
    assert ready["state"] == "ready", ready
    assert ready["model"] == "tiny-qwen3" and ready["device"] == "cpu" and ready["progress"] is None
    assert loader[0] == [(SMALL, "cpu")] and hub.pulls == [spec.hf_repo]
    assert next(m for m in ready["models"] if m["name"] == SMALL)["cached"]
    info = client.get("/api/inference").json()
    assert info["enabled"] and info["model"] == "tiny-qwen3" and info["files"] == []
    assert [m["id"] for m in client.get("/v1/models").json()["data"]] == ["tiny-qwen3"]
    chat = client.post("/v1/chat/completions", json={
        "model": "tiny-qwen3", "max_tokens": 3, "seed": 1,
        "messages": [{"role": "user", "content": "Name a fruit."}]})
    assert chat.status_code == 200 and chat.json()["choices"][0]["message"]["role"] == "assistant"
    # Cached now: no confirmation and no second download.
    assert load_model(client).status_code == 202
    wait_state(client, "ready")
    assert hub.pulls == [spec.hf_repo]
    off = client.post("/api/engine/unload")
    assert off.status_code == 200 and off.json()["state"] == "off" and off.json()["model"] is None
    assert client.get("/api/inference").json()["enabled"] is False
    assert client.post("/v1/chat/completions", json={}).status_code == 503
    gc.collect()
    assert all(ref() is None for ref in loader[1])


def test_switch_releases_previous_model(client, hub, loader):
    for name in (SMALL, OTHER):
        cache(name)
    assert load_model(client).status_code == 202
    wait_state(client, "ready")
    first = client.app.state.inference
    first_worker = client.app.state.engine.current.child.state.worker
    assert load_model(client, OTHER).status_code == 202
    wait_state(client, "ready")
    assert loader[0] == [(SMALL, "cpu"), (OTHER, "cpu")] and hub.pulls == []
    assert client.app.state.inference is not first and first_worker._shutdown
    del first
    gc.collect()
    assert [ref() is not None for ref in loader[1]] == [False, True]


def test_load_error_is_short(client, monkeypatch):
    monkeypatch.setitem(MODELS, "broken", MODELS[SMALL].__class__(**{
        **MODELS[SMALL].__dict__, "name": "broken", "hf_repo": "example/broken"}))
    monkeypatch.setitem(RUNTIME_FILES, ("example/broken", MODELS[SMALL].revision), TINY)
    cache("broken")
    assert load_model(client, "broken").status_code == 202
    body = wait_state(client, "error")
    assert body["error"].startswith("OSError: weights missing at <path>") and "/home" not in body["error"]
    assert body["progress"] is None and client.get("/api/inference").json()["enabled"] is False
    assert client.post("/v1/chat/completions", json={}).status_code == 503


def test_unload_drains_admitted_requests_before_closing_worker(client, monkeypatch):
    cache(SMALL)
    assert load_model(client).status_code == 202
    wait_state(client, "ready")
    reading, resume = threading.Event(), threading.Event()
    body = Request.body

    async def delayed(request):
        if request.url.path == "/v1/chat/completions":
            reading.set()
            assert await asyncio.to_thread(resume.wait, 10)
        return await body(request)

    monkeypatch.setattr(Request, "body", delayed)
    with ThreadPoolExecutor(2) as pool:
        chat = pool.submit(client.post, "/v1/chat/completions", json={
            "model": "tiny-qwen3", "max_tokens": 1, "messages": [{"role": "user", "content": "Hello"}]})
        assert reading.wait(10)
        unload = pool.submit(client.post, "/api/engine/unload")
        try:
            assert wait_state(client, "unloading", "off")["state"] == "unloading"
            assert client.get("/v1/models").status_code == 503
            assert load_model(client).status_code == client.post("/api/engine/unload").status_code == 409
        finally:
            resume.set()
        assert chat.result().status_code == 200
        assert unload.result().json()["state"] == "off"
