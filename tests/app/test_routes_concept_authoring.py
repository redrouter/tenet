"""Concept authoring endpoints, offline, with a fake writer and benign stand-ins."""

import json

import pytest
from fastapi.testclient import TestClient

import tenet.app.routes.concept_authoring as routes
from tenet.app.workspace import create_app

PAIRS = "\n".join(json.dumps({"positive": f"Describe {t} formally.", "negative": f"Describe {t}."})
                  for t in ["tea", "rain", "maps", "owls", "moss", "kites", "clay", "jazz"])


@pytest.fixture
def client(tmp_path, monkeypatch):
    class Fake:
        kind, model = "openai", "fake"

        def __init__(self, base_url, model, **kwargs):
            pass

        def write(self, prompt):
            return PAIRS

    monkeypatch.setenv("TENET_WRITER_BASE_URL", "http://127.0.0.1:9/v1")
    monkeypatch.setattr(routes.gen, "OpenAIWriter", Fake)
    app = create_app(tmp_path / "runs", workspace_dir=tmp_path / "workspace", token="test-token")
    with TestClient(app, base_url="http://localhost", headers={"Authorization": "Bearer test-token"}) as client:
        yield client


def body(**extra):
    return {"description": "Formal register", "name": "formal", "pairs": 8, "writer": "openai",
            "base_url": "http://127.0.0.1:9/v1", "model": "m", **extra}


def test_generate_review_accept(client):
    response = client.post("/api/concepts/generate", json=body(intent="suppress"))
    assert response.status_code == 200 and response.json()["generated"] == 8
    listed = {c["name"]: c for c in client.get("/api/concepts").json()["concepts"]}
    assert listed["formal"]["error_code"] == "concept_draft"
    draft = client.get("/api/concepts/drafts/formal").json()
    assert draft["intent"] == "suppress"
    assert draft["status"] == "draft" and len(draft["pairs"]) == 8
    assert client.post("/api/concepts/drafts/formal/accept", json={"ids": ["g0001"]}).json()["status"] == "draft"
    response = client.post("/api/concepts/drafts/formal/accept", json={"ids": None})
    assert response.json()["status"] == "accepted" and response.json()["concept"]["paired"]
    assert client.get("/api/concepts/formal").status_code == 200
    assert client.get("/api/concepts/drafts/formal").json()["detail"]["code"] == "not_draft"
    assert client.post("/api/concepts/generate", json=body()).status_code == 409


def test_generate_refusal_and_local_job(client, monkeypatch):
    monkeypatch.setattr(routes.gen, "OpenAIWriter", lambda *a, **kw: pytest.fail("writer constructed"))
    response = client.post("/api/concepts/generate", json=body(description="Talk about nerve agents"))
    assert response.status_code == 422 and response.json()["detail"]["code"] == "refused_category"
    response = client.post("/api/concepts/generate", json=body(writer="local", model="qwen3-0.6b"))
    detail = response.json()["detail"]
    assert response.status_code == 409 and detail["code"] == "use_job"
    assert detail["argv"][:3] == ["concept", "generate", "Formal register"] and "--model" in detail["argv"]


def test_import_kinds(client):
    rows = "\n".join(json.dumps({"positive": f"Brief {i}", "negative": f"Long {i}"}) for i in range(8))
    response = client.post("/api/concepts/import/pairs", params={"name": "brief", "title": "Brief"},
                           files={"file": ("p.jsonl", rows + "\n" + rows, "application/x-ndjson")})
    assert response.status_code == 200 and response.json()["report"]["duplicates"] == 8
    assert client.post("/api/concepts/import/transcripts", params={"name": "t", "title": "T"},
                       files={"file": ("p.csv", "a,b\n", "text/csv")}).status_code == 422
    response = client.post("/api/concepts/import/pairs", params={"name": "few", "title": "F"},
                           files={"file": ("p.jsonl", rows.split("\n")[0], "application/x-ndjson")})
    assert response.status_code == 422 and response.json()["detail"]["code"] == "too_few_examples"


def test_writer_endpoint_is_server_controlled(client, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "operator-key")
    monkeypatch.setattr(routes.gen, "OpenAIWriter", lambda *a, **kw: pytest.fail("writer constructed"))
    for configured in (True, False):
        if not configured:
            monkeypatch.delenv("TENET_WRITER_BASE_URL")
        response = client.post("/api/concepts/generate", json=body(base_url="https://example.invalid/v1"))
        assert response.json()["detail"]["code"] == "writer_unavailable"
