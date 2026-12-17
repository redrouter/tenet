"""The vLLM middleware in front of a recording ASGI app, and the CLI's dry run (CPU)."""

import json

import pytest
from fastapi.testclient import TestClient
from test_vllm_tables import LOCATIONS, OPS, make_files, rand

from tenet.cli.main import main
from tenet.engine import models
from tenet.engine.steer import SteerError
from tenet.format import build as B
from tenet.serve.vllm import tables
from tenet.serve.vllm.frontend import Middleware
from tenet.serve.vllm.tables import verify
from tenet.testing import tiny_loaded


class Recorder(list):
    async def __call__(self, scope, receive, send):
        self.append(json.loads((await receive())["body"]))
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"{}"})


@pytest.fixture
def served(tmp_path, monkeypatch):
    loaded = tiny_loaded()
    actual, binding, files = make_files(loaded, tmp_path, monkeypatch, names=("push", "pin", "set"))
    monkeypatch.setitem(models.MODELS, loaded.spec.name, loaded.spec)
    B.Profile.from_files(files=[{"path": "pin.tenet.safetensors", "strength": 0.5},
                              {"path": "set.tenet.safetensors"}], base_dir=files, name="calm") \
        .save(files / "calm.json")
    config = tables.Config(loaded.spec.name, str(tmp_path / "base"), str(files),
                           tables.Capacity(LOCATIONS[1:], 64, slots=5))
    monkeypatch.setenv("TENET_VLLM_SECRET", "s3cret")
    middleware = Middleware(app := Recorder(), config, actual)
    return TestClient(middleware), app, middleware, binding, files, loaded.spec.name


def chat(model, **extra):
    return {"model": model, "messages": [{"role": "user", "content": "Name a fruit."}], **extra}


def test_names_rewrite_salt_and_disclose(served):
    client, app, middleware, _, _, base = served
    r = client.post("/v1/chat/completions", json=chat(f"{base}+push@1.5+calm",
                                                      chat_template_kwargs={"enable_thinking": True}))
    assert r.status_code == 200
    body = app[-1]
    assert body["model"] == base and body["chat_template_kwargs"] == {"enable_thinking": True}
    stack = json.loads(body["vllm_xargs"]["tenet"])
    assert [(f, m) for f, _, m in stack["files"]] == [
        ("push.tenet.safetensors", 1.5), ("pin.tenet.safetensors", 0.5), ("set.tenet.safetensors", 1.0)]
    verify(body["vllm_xargs"], "s3cret")
    worker = (middleware.config, models.MODELS[base], middleware.registry.actual)  # the worker's compile
    assert set(tables.compile_payload(text := body["vllm_xargs"]["tenet"], *worker).stages) == set(LOCATIONS[2:])
    with pytest.raises(SteerError, match="changed since"):
        tables.compile_payload(text.replace("sha256:", "sha256:0", 1), *worker)
    header = json.loads(r.headers["x-tenet-stack"])
    assert [f["file"] for f in header["files"]] == ["push", "pin", "set"]
    assert header["files"][0]["effective_strengths"] == [1.5]
    assert all(f["behavior_digest"].startswith("sha256:") for f in header["files"])
    salt = body["cache_salt"]
    client.post("/v1/completions", json={"model": f"{base}+push@1.5+calm", "prompt": "hi"})
    assert app[-1]["cache_salt"] == salt
    for other in (chat(f"{base}+push@0.5+calm"), chat(f"{base}+push@1.5+calm", cache_salt="mine")):
        client.post("/v1/chat/completions", json=other)
        assert app[-1]["cache_salt"] not in (salt, "mine")
    same = chat(base, tenet={"stack": [{"file": "push", "strength": 1.5}, {"file": "calm"}]})
    client.post("/v1/chat/completions", json=same)
    assert app[-1]["cache_salt"] == salt and "tenet" not in app[-1]
    r = client.post("/v1/chat/completions", json=chat(base, cache_salt="mine"))
    assert app[-1] == chat(base, cache_salt="mine")
    assert json.loads(r.headers["x-tenet-stack"])["files"] == []
    other = {"model": "someone-else", "messages": []}
    r = client.post("/v1/chat/completions", json=other)
    assert app[-1] == other and "x-tenet-stack" not in r.headers


def test_refusals_limits_and_auth(served):
    client, app, middleware, binding, files, base = served
    count = len(app)
    for bad in (chat(f"{base}+nope"), chat(f"{base}+push+push"), chat(f"{base}+a+b+c+d+e"),
                chat(f"{base}+push", tenet={"stack": [{"file": "pin"}]}), chat("other+push"),
                chat(base, tenet={"stack": [{"file": "push"}], "extra": 1})):
        assert client.post("/v1/chat/completions", json=bad).status_code == 400
    assert len(app) == count
    for forged in ({"tenet": "{}"}, {"tenet": "{}", "tenet_sig": "00"}, {"tenet_sig": "x"}):
        with pytest.raises(ValueError, match="reserved"):
            verify(forged, "s3cret")
    verify({"other": 1}, None)
    for name, op, message in (("inside", B.additive("inside", [1], rand(1, 64), unit="abs", site="mlp_out"),
                               "site mlp_out"), ("early", OPS["front"](), "resid_pre:0 is not a steerable")):
        B.FileBuilder(name, binding).add(op).save(files / f"{name}.tenet.safetensors")
        with pytest.raises(SteerError, match=message):
            middleware.registry.load(f"{name}.tenet.safetensors")
    middleware.running.update({"a": 1, "b": 2})  # at the limit of 2 distinct stacks
    assert client.post("/v1/chat/completions", json=chat(f"{base}+push")).status_code == 429
    del middleware.running["a"]
    assert client.post("/v1/chat/completions", json=chat(f"{base}+push")).status_code == 200
    assert client.post("/v1/chat/completions", json=chat(base)).status_code == 200 and middleware.running == {"b": 2}
    middleware.token = "tok"
    assert client.post("/v1/chat/completions", json=chat(base)).status_code == 401
    assert client.post("/v1/chat/completions", json=chat(base), headers={"Authorization": "Bearer tok"}).status_code == 200


def test_cli_dry_run_and_usage_errors(tmp_path, capsys, monkeypatch):
    loaded = tiny_loaded()
    _, _, files = make_files(loaded, tmp_path, monkeypatch, names=("push", "front"))
    monkeypatch.setitem(models.MODELS, loaded.spec.name, loaded.spec)
    code = main(["serve-vllm", "--model", "tiny-qwen3", "--files", str(files), "--dry-run",
                 "--json", "--", "--max-model-len", "2048"])
    data = json.loads(capsys.readouterr().out)["data"]
    assert code == 0 and data["locations"] == ["resid_pre:0", "resid_post:1"]
    assert data["command"][-2:] == ["--max-model-len", "2048"]
    assert "tenet.serve.vllm.frontend.Middleware" in data["command"]
    config = tables.Config.loads(data["env"][tables.ENV])
    assert config.capacity.slots == 17 and data["env"]["VLLM_DISABLE_COMPILE_CACHE"] == "1"
    for bad in (["--max-files", "0"], ["--max-stacks", "0"], ["--port", "0"]):
        assert main(["serve-vllm", "--model", "tiny-qwen3", "--files", str(files), "--dry-run", *bad]) == 2
    assert main(["serve-vllm", "--model", "nope", "--files", str(files), "--dry-run"]) == 3


@pytest.mark.parametrize("path", ["/invocations", "/v1/responses", "/v1/messages", "/other"])
@pytest.mark.parametrize("selection", ["field", "model", "xargs"])
def test_other_endpoints_fail_closed(served, path, selection):
    client, app, _, _, _, base = served
    body = chat(base)
    body.update({"field": {"tenet": {}}, "model": {"model": base + "+push"},
                 "xargs": {"vllm_xargs": {"tenet": "{}"}}}[selection])
    assert client.post(path, json=body).status_code == 400
    assert not app
    assert client.post(path, json=chat(base)).status_code == 200


def test_worker_snapshot_survives_file_replacement_and_frontend_refuses(served):
    client, _, middleware, binding, files, base = served
    body, text, _ = middleware.admit(chat(base + "+push"))
    snapshots = {i.file.digests.behavior_digest: i.file
                 for e in middleware.registry.entries.values() for i in e.items}
    args = middleware.config, models.MODELS[base], middleware.registry.actual
    expected = tables.compile_payload(text, *args, snapshots)
    B.FileBuilder("push", binding).add(B.additive("push", [1], rand(1, 64, seed=90), unit="abs")).save(
        files / "push.tenet.safetensors")
    assert tables.compile_payload(body["vllm_xargs"]["tenet"], *args, snapshots).stages.keys() == expected.stages.keys()
    assert client.post("/v1/chat/completions", json=chat(base + "+push")).status_code == 400
    from dataclasses import replace

    from tenet.serve.vllm.frontend import VllmRegistry
    pinned = replace(middleware.config, behavior_digests=tuple(snapshots))
    with pytest.raises(SteerError, match="preflight and startup"):
        VllmRegistry(pinned, models.MODELS[base], middleware.registry.actual)
    (files / "push.tenet.safetensors").unlink()
    assert client.post("/v1/chat/completions", json=chat(base + "+push")).status_code == 400


def test_cli_rejects_multiple_api_servers(tmp_path, capsys):
    for args in (["--api-server-count", "2"], ["--api-server-count=2"], ["-asc", "2"], ["-asc=2"], ["--max-num-seqs", "17"]):
        assert main(["serve-vllm", "--model", "tiny-qwen3", "--files", str(tmp_path),
                     "--dry-run", "--", *args]) == 2
    capsys.readouterr()


def test_cli_preflights_profile_only_files_and_unsupported_ops(tmp_path, monkeypatch, capsys):
    loaded = tiny_loaded()
    _, binding, files = make_files(loaded, tmp_path, monkeypatch, names=())
    monkeypatch.setitem(models.MODELS, loaded.spec.name, loaded.spec)
    (sub := files / "sub").mkdir()
    path = sub / "front.tenet.safetensors"
    B.FileBuilder("front", binding).add(OPS["front"]()).save(path)
    B.Profile.from_files(files=[{"path": "sub/front.tenet.safetensors"}], base_dir=files, name="profile").save(
        files / "profile.json")
    args = ["serve-vllm", "--model", loaded.spec.name, "--files", str(files), "--dry-run", "--json"]
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["data"]["locations"] == ["resid_pre:0"]
    B.FileBuilder("bad", binding).add(B.additive("bad", [1], rand(1, 64), unit="abs", site="mlp_out")).save(
        files / "bad.tenet.safetensors")
    assert main(args) == 3
