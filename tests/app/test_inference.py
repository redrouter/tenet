"""The model server mounted in the app, with a tiny random-weight model and benign prompts."""

import json

import pytest
import torch
from fastapi.testclient import TestClient

from tenet.app.inference import mount
from tenet.app.workspace import create_app
from tenet.cli.main import main
from tenet.engine.generate import generate
from tenet.engine.steer import StackItem, compile_stack
from tenet.format.binding import actual_binding
from tenet.format.build import FileBuilder, Profile, additive
from tenet.testing import tiny_loaded

TOKEN = "test-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


@pytest.fixture
def model(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    loaded = tiny_loaded("qwen3")
    root = tmp_path / "base"
    loaded.model.save_pretrained(root)
    loaded.tokenizer.save_pretrained(root)
    loaded.model.config._name_or_path = str(root)
    actual = actual_binding(loaded)
    binding = {k: getattr(actual, k) for k in ("weights_digest", "tokenizer_digest",
               "chat_template_digest", "dims", "source", "architecture", "model_family")}
    files = tmp_path / "workspace" / "files"
    files.mkdir(parents=True)
    FileBuilder("style", binding).add(additive(
        "push", [1], torch.full((1, 64), 3.0), unit="abs",
        strength={"default": 1.0, "min": 0.0, "max": 2.0})).save(files / "style.tenet.safetensors")
    return loaded, files, actual


def chat(loaded, suffix="", **extra):
    return {"model": loaded.spec.name + suffix, "max_tokens": 6, "seed": 7,
            "messages": [{"role": "user", "content": "Name a fruit."}], **extra}


def test_inference_off(tmp_path):
    app = create_app(tmp_path / "runs", workspace_dir=tmp_path / "workspace")
    with TestClient(app, base_url="http://localhost") as client:
        assert client.get("/api/inference").json() == {"enabled": False, "model": None, "revision": None,
                                                        "device": None, "files_dir": None, "files": [], "skipped": []}
        off = client.post("/v1/chat/completions", json={})
        assert off.status_code == 503 and off.json()["error"]["type"] == "model_not_loaded"


def test_mounted_stock_and_steered(model, tmp_path):
    loaded, files, actual = model
    app = create_app(tmp_path / "runs", TOKEN, workspace_dir=tmp_path / "workspace")
    mount(app, loaded, files, token=TOKEN)
    compiled = compile_stack(loaded, [StackItem(files / "style.tenet.safetensors")], actual=actual)
    messages = [[{"role": "user", "content": "Name a fruit."}]]
    stock = generate(loaded, messages, max_new_tokens=6)
    steered = generate(loaded, messages, max_new_tokens=6, steering=compiled)
    assert stock.text != steered.text
    with TestClient(app, base_url="http://localhost") as client:
        assert client.get("/api/inference").status_code == 401
        assert client.post("/v1/chat/completions", json=chat(loaded)).status_code == 401
        info = client.get("/api/inference", headers=AUTH).json()
        assert info["enabled"] and info["model"] == loaded.spec.name and info["revision"] is None
        assert info["files"] == [{"name": "style", "kind": "file", "source": "style.tenet.safetensors",
                                  "files": [{"label": "style", "multiplier": 1.0, "behavior_digest":
                                             compiled.report["files"][0]["behavior_digest"]}]}]
        names = [m["id"] for m in client.get("/v1/models", headers=AUTH).json()["data"]]
        assert names == [loaded.spec.name, loaded.spec.name + "+style"]
        plain = client.post("/v1/chat/completions", json=chat(loaded), headers=AUTH).json()
        assert plain["choices"][0]["message"]["content"] == stock.text[0]
        assert plain["tenet"]["files"] == [] and plain["tenet"]["seed"] == 7
        result = client.post("/v1/chat/completions", json=chat(loaded, "+style"), headers=AUTH).json()
        assert result["choices"][0]["message"]["content"] == steered.text[0]
        assert result["tenet"]["files"][0]["file"] == "style"
        stream = client.post("/v1/chat/completions", json=chat(loaded, "+style@0.5", stream=True),
                             headers=AUTH)
        assert stream.status_code == 200 and stream.text.endswith("data: [DONE]\n\n")
        first = json.loads(stream.text.split("\n\n")[0].removeprefix("data: "))
        assert first["tenet"]["files"][0]["ops"][0]["effective_strength"] == 0.5
        foreign = client.post("/v1/chat/completions", json=chat(loaded),
                              headers={**AUTH, "Origin": "http://evil.test"})
        assert foreign.status_code == 403
        assert client.delete("/tenet/registry/style", headers=AUTH).status_code in {404, 405}
        assert [m["id"] for m in client.get("/v1/models", headers=AUTH).json()["data"]] == names


def test_cli_loads_model_once(model, tmp_path, monkeypatch, capsys):
    import uvicorn

    from tenet.engine import load

    loaded, files, _ = model
    loads, apps = [], []
    monkeypatch.setattr(load, "load_model", lambda name, device: loads.append((name, device)) or loaded)
    monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: apps.append(app))
    assert main(["app", "--workspace", str(tmp_path / "workspace"), "--runs", str(tmp_path / "runs"),
                 "--model", "tiny-qwen3", "--device", "cpu", "--quiet"]) == 0
    assert loads == [("tiny-qwen3", "cpu")]
    assert apps[0].state.inference.files_dir == files.resolve()
    assert [f["name"] for f in apps[0].state.inference.describe()["files"]] == ["style"]
    assert main(["app", "--files", str(files), "--json"]) == 2
    assert main(["app", "--model", "tiny-qwen3", "--files", str(tmp_path / "missing"), "--quiet"]) == 3
    capsys.readouterr()


def test_shared_workspace_skips_incompatible_files(model, tmp_path, monkeypatch):
    import uvicorn

    from tenet.engine import load
    from tenet.format.io import read_file

    loaded, files, _ = model
    binding = read_file(files / "style.tenet.safetensors").manifest.binding.model_dump(mode="json")
    binding["weights_digest"] = "sha256:" + "0" * 64
    FileBuilder("other", binding).add(additive(
        "push", [1], torch.ones((1, 64)), unit="abs")).save(files / "other.tenet.safetensors")
    (files / "invalid.json").write_text("{}")
    monkeypatch.setattr(load, "load_model", lambda *a, **k: loaded)
    apps = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **k: apps.append(app))
    args = ["app", "--model", "tiny-qwen3", "--workspace", str(files.parent), "--runs", str(tmp_path / "runs"), "--quiet"]
    assert main(args) == 0
    with TestClient(apps[0], base_url="http://localhost") as client:
        info = client.get("/api/inference").json()
        assert [f["name"] for f in info["files"]] == ["style"]
        assert info["skipped"] == [{"source": "other.tenet.safetensors", "reason": "binding_mismatch"},
                                   {"source": "invalid.json", "reason": "invalid_registry_file"}]
        assert client.post("/v1/chat/completions", json=chat(loaded, "+other")).status_code == 400
        assert client.post("/v1/chat/completions", json=chat(loaded)).status_code == 200
    assert main([*args, "--files", str(files)]) == 3


def test_reload_replaces_behavior_and_rechecks_profiles(model, tmp_path):
    loaded, files, actual = model
    path = files / "style.tenet.safetensors"
    path.rename(files / "pending")
    app = create_app(tmp_path / "runs", workspace_dir=files.parent)
    info = mount(app, loaded, files, shared_workspace=True)
    with TestClient(app, base_url="http://localhost") as client:
        def reload():
            return client.post("/api/engine/reload-files").json()

        (files / "pending").rename(path)
        Profile.from_files(name="pair", files=[{"path": path.name}], base_dir=files).save(files / "pair.json")
        assert [f["name"] for f in reload()["files"]] == ["pair", "style"]
        assert client.post("/v1/chat/completions", json=chat(loaded, "+pair")).status_code == 200
        assert info.registry.cache
        binding = {k: getattr(actual, k) for k in ("weights_digest", "tokenizer_digest",
                   "chat_template_digest", "dims", "source", "architecture", "model_family")}
        new = FileBuilder("style", binding).add(additive("push", [1], torch.ones(1, 64), unit="abs")).save(path)
        result = reload()
        assert not info.registry.cache
        assert [f["name"] for f in result["files"]] == ["style"]
        assert result["files"][0]["files"][0]["behavior_digest"] == new.behavior_digest
        assert result["skipped"] == [{"source": "pair.json", "reason": "profile_digest_mismatch"}]
        path.unlink()
        assert reload()["files"] == []
