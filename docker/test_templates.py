"""Offline regression checks for deployment boundaries, without provider SDKs."""

import json
import re
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_compose_security_and_inference_profile():
    compose = yaml.safe_load((ROOT / "docker/compose.yaml").read_text())
    app = compose["services"]["app"]
    inference = compose["services"]["inference"]
    assert "TENET_ALLOW_NO_TOKEN" not in app["environment"]
    assert app["environment"]["TENET_TOKEN"] == "${TENET_TOKEN:?Set an app bearer token}"
    assert app["environment"]["TENET_APP_INFERENCE"] == "${TENET_APP_INFERENCE:-0}"
    assert app["environment"]["TENET_BIND"] == "${TENET_BIND:-127.0.0.1}"
    assert app["ports"] == ["${TENET_BIND:-127.0.0.1}:${TENET_PORT:-8080}:8080"]
    assert "TENET_ALLOW_NO_TOKEN" not in inference["environment"]
    assert "TENET_TOKEN" not in inference["environment"]
    assert "TENET_TOKEN" not in compose["x-runtime"]["environment"]
    assert inference["profiles"] == ["inference"]
    assert app["restart"] == "on-failure:3"
    assert app["image"] == "${TENET_IMAGE:-tenet:0.1.0-cu${CUDA_FLAVOR:-13}}"


def test_runpod_requires_operator_token():
    template = json.loads((ROOT / "deploy/runpod/template.json").read_text())
    assert template["env"]["TENET_TOKEN"] == ""
    assert "TENET_ALLOW_NO_TOKEN" not in template["env"]


@pytest.mark.parametrize("local", [False, True])
def test_modal_import_only_needs_image_locally(monkeypatch, local):
    calls = []
    def image(reference):
        calls.append(reference)
        return "image"
    def decorator(*args, **kwargs):
        return lambda fn: fn
    monkeypatch.delenv("TENET_IMAGE", raising=False)
    if local:
        monkeypatch.setenv("TENET_IMAGE", "private.example/tenet:qualified")
    monkeypatch.setitem(sys.modules, "modal", SimpleNamespace(
        is_local=lambda: local, Image=SimpleNamespace(from_registry=image),
        App=lambda *a, **kw: SimpleNamespace(function=decorator),
        Volume=SimpleNamespace(from_name=lambda *a, **kw: object()),
        Secret=SimpleNamespace(from_name=lambda *a, **kw: object()), web_server=decorator,
    ))
    runpy.run_path(str(ROOT / "deploy/modal/app.py"))
    assert calls == (["private.example/tenet:qualified"] if local else [])


def test_all_template_syntax_and_clean_notebook():
    import ast

    visited = set()
    for path in (ROOT / "deploy").rglob("*"):
        if path.suffix in {".yaml", ".yml"}:
            visited.add(path.relative_to(ROOT).as_posix())
            assert isinstance(yaml.safe_load(path.read_text()), dict)
        elif path.suffix in {".json", ".ipynb"}:
            visited.add(path.relative_to(ROOT).as_posix())
            value = json.loads(path.read_text())
            if path.suffix == ".ipynb":
                for cell in value["cells"]:
                    if cell["cell_type"] == "code":
                        assert cell["execution_count"] is None and cell["outputs"] == []
                        ast.parse("".join(cell["source"]))
        elif path.suffix == ".py":
            visited.add(path.relative_to(ROOT).as_posix())
            ast.parse(path.read_text())
    assert visited == {
        "deploy/skypilot/tenet.yaml", "deploy/dstack/tenet.dstack.yml",
        "deploy/runpod/template.json", "deploy/colab/quickstart.ipynb", "deploy/modal/app.py",
    }


def test_single_process_templates_reference_current_image_and_entrypoint():
    tag = "tenet:0.1.0-cu13"
    runpod = json.loads((ROOT / "deploy/runpod/template.json").read_text())
    dstack = yaml.safe_load((ROOT / "deploy/dstack/tenet.dstack.yml").read_text())
    assert runpod["imageName"] == dstack["image"] == tag
    assert f"FROM {tag}" in (ROOT / "deploy/hf/Dockerfile").read_text()
    assert runpod["dockerStartCmd"] == dstack["commands"][0]
    assert runpod["ports"] == "8080/http" and dstack["ports"] == [8080]
    assert "app_port: 8080" in (ROOT / "deploy/hf/README.md").read_text()


@pytest.mark.parametrize("failure", [None, "frontend", "api_missing", "api_wrong", "api_enabled",
                                     "models_missing", "models_wrong", "chat_missing", "models", "alias", "chat",
                                     "tokens", "applied", "file", "stream"])
@pytest.mark.parametrize("app,authenticated", [(True, False), (False, True)])
def test_smoke_checks_survive_optimization(monkeypatch, capsys, failure, app, authenticated):
    import httpx

    if not app and failure in {"frontend", "api_missing", "api_wrong", "api_enabled"}:
        pytest.skip("App-only check")

    # Compile exactly as python -O would, so assertion-based checks cannot pass.
    namespace = {"__name__": "optimized_smoke"}
    path = ROOT / "docker/gpu_smoke.py"
    exec(compile(path.read_text(), str(path), "exec", optimize=2), namespace)
    calls = []

    def respond(request):
        route = request.url.path
        auth = request.headers.get("Authorization")
        calls.append((request.method, route, auth))
        if route == "/":
            return httpx.Response(200, text="bad" if failure == "frontend" else '<div id="root">')
        if route == "/api/inference":
            stage = "api_missing" if not auth else "api_wrong" if auth == "Bearer wrong" else "api_enabled"
            if stage == "api_enabled":
                return httpx.Response(200, json={"enabled": failure != stage})
            return httpx.Response(200 if failure == stage else 401)
        if not auth or auth == "Bearer wrong":
            stage = ("models_wrong" if auth else
                     "chat_missing" if request.method == "POST" else "models_missing")
            return httpx.Response(200 if failure == stage else 401)
        if route == "/v1/models":
            return httpx.Response(500 if failure == "models" else 200, json={
                "data": [] if failure == "alias" else [{"id": "qwen3.5-4b+smoke"}]})
        body = json.loads(request.content)
        if body.get("stream"):
            return httpx.Response(200, text="" if failure == "stream" else "data: [DONE]\n\n")
        applied = body["model"].endswith("+smoke")
        return httpx.Response(500 if failure == "chat" else 200, json={
            "choices": [{}], "usage": {"completion_tokens": 0 if failure == "tokens" else 1},
            "tenet": {"files": [{"file": "other" if failure == "file" else "smoke",
                                  "behavior_digest": "stand-in"}]
                      if applied or failure == "applied" else []},
        })

    client = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **kw: client(**kw, transport=httpx.MockTransport(respond)))
    if failure:
        with pytest.raises(SystemExit):
            namespace["check"]("http://localhost", app, "test-token", authenticated=authenticated)
        assert capsys.readouterr().out == ""
    else:
        namespace["check"]("http://localhost", app, "test-token", authenticated=authenticated)
        assert json.loads(capsys.readouterr().out)["qwen3.5-4b+smoke"] == "chat and stream pass"
        assert ("POST", "/v1/chat/completions", None) in calls
        assert ("POST", "/v1/chat/completions", "Bearer test-token") in calls


def test_authenticated_serve_smoke_rejects_an_open_server(monkeypatch):
    import httpx

    namespace = runpy.run_path(str(ROOT / "docker/gpu_smoke.py"))
    client = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **kw: client(
        **kw, transport=httpx.MockTransport(lambda request: httpx.Response(200))))
    with pytest.raises(SystemExit, match="Missing model-list token"):
        namespace["check"]("http://localhost", False, "test-token", authenticated=True)


def test_transformers_runtime_contract():
    source = (ROOT / "docker/Dockerfile.transformers").read_text()
    bases = [line.split()[1] for line in source.splitlines() if line.startswith("FROM ")]
    assert len(bases) == 2
    assert all(re.fullmatch(r"[^@]+@sha256:[0-9a-f]{64}", base) for base in bases)
    assert "USER 1000:1000" in source
    for setting in ("HOME=/home/tenet", "HF_HOME=/workspace/cache",
                    "TENET_RUNS_DIR=/workspace/runs", "PYTHONUNBUFFERED=1",
                    "HF_HUB_DISABLE_TELEMETRY=1", "DO_NOT_TRACK=1",
                    "VLLM_NO_USAGE_STATS=1", "SCARF_NO_ANALYTICS=true"):
        assert setting in source
    assert "torch==2.13.0 --index-url https://download.pytorch.org/whl/cu130" in source
    assert "torch==2.13.0+cu130" in source
    assert "-c /tmp/constraints.txt" in source


def test_docs_distinguish_authenticated_app_from_shipped_serve():
    for name in ("docs/compute.md", "docker/README.md"):
        source = (ROOT / name).read_text()
        assert "TENET_APP_INFERENCE=1" in source
        assert "use the app endpoint" in source
        assert "service runs without a token" in source
        assert "authenticated app/serve" not in source
