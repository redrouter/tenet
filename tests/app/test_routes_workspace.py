"""Offline app routes, with benign imports and existing example steering files."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tenet.app.server import create_app
from tenet.app.workspace import Workspace
from tenet.cli.main import build_parser, command_catalog

EXAMPLES = Path(__file__).resolve().parents[2] / "examples" / "files"


@pytest.fixture
def client(tmp_path):
    app = create_app(tmp_path / "runs", workspace_dir=tmp_path / "workspace", token="test-token")
    # These routes need no worker processes; the queue lifecycle has separate tests.
    with TestClient(app, base_url="http://localhost",
                    headers={"Authorization": "Bearer test-token"}) as client:
        yield client


def pairs(n=8):
    return "\n".join(json.dumps({"positive": f"Briefly describe a garden {i}",
                                 "negative": f"Describe a garden in detail {i}"}) for i in range(n))


def import_pairs(client, n=8, name="garden"):
    return client.post("/api/concepts/import", params={"name": name, "title": "Garden"},
                       files={"file": ("pairs.jsonl", pairs(n), "application/x-ndjson")})


def test_models_and_catalog(client):
    models = client.get("/api/models").json()["models"]
    assert models
    assert set(models[0]) == {"name", "repo", "revision", "layers", "d_model", "thinking", "vision"}
    assert client.get("/api/catalog").json() == command_catalog(build_parser())
    assert "concept import" in {entry["command"] for entry in client.get("/api/catalog").json()}


def test_registry_reads_match_cli_without_jobs_or_model_loads(client, monkeypatch, capsys):
    import sys

    from tenet.cli.main import main
    from tenet.export.base import targets

    monkeypatch.setattr("tenet.engine.load.load_model", lambda *a, **kw: pytest.fail("model load"))
    for extra in ("gguf", "optuna", "trl"):
        monkeypatch.setitem(sys.modules, extra, None)
    assert main(["extract", "--list", "--json"]) == 0
    assert client.get("/api/methods").json() == {"methods": json.loads(capsys.readouterr().out)["data"]}
    assert main(["export", "--list", "--json"]) == 0
    names = json.loads(capsys.readouterr().out)["data"]["targets"]
    modules = targets()
    expected = [{"name": name, "cli_export": True,
                 "cli_import": name not in {"lora", "merged"} and callable(getattr(modules[name], "import_file", None))}
                for name in names]
    assert client.get("/api/export-targets").json() == {"targets": expected}
    assert client.get("/api/jobs").json() == {"jobs": []}


def test_concepts_shapes_and_references(client, monkeypatch):
    # No external set resolver may run to service a metadata request.
    import tenet.concepts.registry as registry
    from tenet.concepts.io import content_hash
    from tenet.concepts.scorers import default_scorer

    monkeypatch.setattr(registry, "resolve_side", lambda *a: pytest.fail("side resolution"))
    response = client.get("/api/concepts")
    assert response.status_code == 200
    concepts = response.json()["concepts"]
    assert [pack["name"] for pack in concepts] == registry.list_concepts()
    for metadata in concepts:
        assert {"counts", "track", "language", "licence", "warnings"} <= metadata.keys()
        detail = client.get("/api/concepts/" + metadata["name"]).json()
        pack = registry.load_concept(metadata["name"])
        assert detail["definition_digest"] == metadata["definition_digest"] == content_hash(pack)
        assert detail["effective_scorer"] == metadata["effective_scorer"] == default_scorer(pack)
        for side in ("positive", "negative"):
            assert "items" not in metadata[side]
            if "ref" in detail[side]:
                assert set(detail[side]) == {"ref", "count"}
                assert "text" not in detail[side]
            else:
                assert len(detail[side]["items"]) == detail[side]["count"]
    assert client.get("/api/concepts/missing").status_code == 404


def test_concept_data_status_is_registry_metadata_only(client, monkeypatch):
    import tenet.concepts.registry as registry
    import tenet.eval.sealed as sealed
    from tenet.concepts.schema import Concept

    monkeypatch.setattr(sealed, "SealedStore", lambda *a, **kw: pytest.fail("sealed store opened"))
    monkeypatch.setattr(registry, "resolve_side", lambda *a: pytest.fail("side resolution"))
    import_pairs(client)
    status = {c["name"]: c["data_status"] for c in client.get("/api/concepts").json()["concepts"]}
    assert status["uppercase"] == status["garden"] == "ready"
    assert status["refusal-general"] == "ready"
    assert status["political-censorship"] == "ready"  # an open set
    monkeypatch.delitem(registry.EVAL_REGISTRY, "deccp")
    assert client.get("/api/concepts/political-censorship").json()["data_status"] == "unregistered"

    def referencing(name):
        return Concept.model_validate({
            "name": "probe", "title": "Probe", "track": "refusal", "intent": "induce", "language": "en",
            "licence": "test", "positive": {"ref": {"set": name}}, "negative": {"ref": {"set": "harmless-en"}}})

    assert registry.data_status(referencing("StrongREJECT")) == "needs_setup"
    # No pin, and no category column: extraction refuses both whatever is set up.
    assert registry.data_status(referencing("SORRY-Bench")) == "unresolvable"
    assert registry.data_status(referencing("AdvBench")) == "unresolvable"


def test_import_and_counts(client):
    response = import_pairs(client, 7)
    assert response.status_code == 422
    assert response.json()["detail"] == {
        "valid": False, "code": "too_few_examples", "side": "positive", "row": None,
        "counts": {"positive": 7, "negative": 7},
        "required_per_side": 8, "recommended_per_side": 32}
    assert client.get("/api/concepts/garden").status_code == 404
    response = import_pairs(client)
    assert response.status_code == 200, response.text
    report = response.json()
    assert report["valid"] and report["required_per_side"] == 8
    assert report["recommended_per_side"] == 32
    assert report["concept"]["counts"] == {"positive": 8, "negative": 8}
    assert len(report["concept"]["warnings"]) == 2
    assert client.get("/api/concepts/garden").json()["positive"]["items"]
    assert import_pairs(client).status_code == 409
    assert import_pairs(client, 32, "garden-full").json()["concept"]["warnings"] == []
    assert import_pairs(client, name="uppercase").status_code == 409
    assert response.json()["concept"]["source"] == "pairs:pairs.jsonl"


def test_csv_transcripts_and_raw_import(client):
    csv = "positive,negative\n" + "Brief garden description,Long garden description\n" * 8
    response = client.post("/api/concepts/import?name=csv-garden&title=Garden&filename=pairs.csv",
                           content=csv, headers={"Content-Type": "text/csv"})
    assert response.status_code == 200, response.text
    rows = [json.dumps({"label": label, "messages": [
        {"role": "user", "content": "Describe a garden"},
        {"role": "assistant", "content": "A green garden."}]})
            for label in ("good", "bad") for _ in range(8)]
    response = client.post("/api/concepts/import?name=chat-garden&title=Garden&kind=transcripts",
                           files={"file": ("chat.jsonl", "\n".join(rows))})
    assert response.status_code == 200, response.text
    assert response.json()["concept"]["paired"] is False


def test_files_upload_audit_and_download(client):
    name = "push.tenet.safetensors"
    data = (EXAMPLES / name).read_bytes()
    assert client.get("/api/files").json() == {"files": []}
    response = client.post("/api/files/upload", files={"file": (name, data)})
    assert response.status_code == 200, response.text
    summary = response.json()["file"]
    assert {"name", "behavior_digest", "binding", "ops"} == summary.keys()
    assert {"default_strength", "range"} <= summary["ops"][0].keys()
    assert client.get("/api/files").json() == {"files": [summary]}
    detail = client.get("/api/files/" + name).json()
    assert detail["manifest"]["digests"]["behavior_digest"] == summary["behavior_digest"]
    assert detail["audit"]["data_only"] is True
    response = client.get("/api/files/" + name + "/download")
    assert response.content == data
    assert name in response.headers["content-disposition"]
    assert client.post("/api/files/upload?name=" + name, content=data).status_code == 409
    assert client.get("/api/files/missing.tenet.safetensors").status_code == 404


@pytest.mark.parametrize("name,data", [("bad.pt", b"benign"),
    ("bad.tenet.safetensors", b"benign invalid container"),
    ("../escape.tenet.safetensors", b"benign"), ("/absolute.tenet.safetensors", b"benign")])
def test_invalid_uploads_refused(client, name, data):
    response = client.post("/api/files/upload", params={"name": name}, content=data)
    assert response.status_code == 422
    assert client.get("/api/files").json() == {"files": []}


@pytest.mark.parametrize("name", ["../escape", "/absolute", "a/b", "a\\b", "..", "a..b", "a\x00b"])
def test_workspace_traversal(tmp_path, name):
    workspace = Workspace(tmp_path / "workspace")
    for folder in workspace.folders:
        with pytest.raises(ValueError):
            workspace.path(folder, name)


def test_symlinks_and_url_traversal(client, tmp_path):
    workspace = client.app.state.workspace
    outside = tmp_path / "outside"
    outside.mkdir()
    for folder in workspace.folders:
        workspace.directory(folder).mkdir(parents=True)
    link = workspace.root / "files" / "linked.tenet.safetensors"
    link.symlink_to(EXAMPLES / "push.tenet.safetensors")
    assert client.get("/api/files/linked.tenet.safetensors").status_code == 422
    assert client.get("/api/files").json() == {"files": []}
    for path in ("/api/files/..%2Foutside", "/api/files/%2Fetc%2Fpasswd",
                 "/api/concepts/..%2Foutside"):
        assert client.get(path).status_code in {404, 422}
    (workspace.root / "captures").rmdir()
    (workspace.root / "captures").symlink_to(outside)
    with pytest.raises(ValueError):
        workspace.path("captures", "anything")


def test_token_and_origin_enforcement(client):
    for path in ("/api/models", "/api/catalog", "/api/concepts", "/api/files", "/api/workspace",
                 "/api/inputs", "/api/methods", "/api/export-targets"):
        assert client.get(path, headers={"Authorization": "Bearer wrong"}).status_code == 401
    client.headers.pop("Authorization")
    assert client.post("/api/files/upload", content=b"benign").status_code == 401
    client.headers["Authorization"] = "Bearer test-token"
    assert client.post("/api/files/upload", content=b"benign",
                       headers={"Origin": "https://foreign.example"}).status_code == 403


def test_error_does_not_echo_upload(client):
    marker = "BENIGN-PRIVATE-IMPORT-MARKER"
    response = client.post("/api/concepts/import?name=test&title=Test",
                           files={"file": ("test.jsonl", json.dumps({marker: marker}))})
    assert response.status_code == 422
    assert marker not in response.text


def test_malformed_and_oversized_uploads(client):
    response = client.post('/api/files/upload', content=b'benign',
                           headers={'Content-Type': 'multipart/form-data; boundary=absent'})
    assert response.status_code == 422
    response = client.post('/api/concepts/import?name=garden&title=Garden&filename=pairs.csv',
                           content=b'x' * ((8 << 20) + 1))
    assert response.status_code == 413
    assert client.get('/api/concepts/garden').status_code == 404


@pytest.mark.parametrize("risk", ["refusal", "unregistered"])
def test_inline_items_withheld(client, risk):
    from tenet.concepts import load_concept
    from tenet.concepts.io import dumps
    from tenet.concepts.schema import Concept

    data = load_concept("uppercase").model_dump(mode="json")
    data["name"] = "private-concept"
    data["intent"] = "induce"
    if risk == "refusal":
        data["track"] = "refusal"
    else:
        data["paired"] = False
        data["negative"] = {"ref": {"set": "unregistered-benign-stand-in"}}
    workspace = client.app.state.workspace
    workspace.save("concepts", "private-concept.json", dumps(Concept.model_validate(data)).encode())
    detail = client.get("/api/concepts/private-concept").json()
    assert detail["positive"] == {"count": len(data["positive"]["items"]), "items_withheld": True}
    assert "items" not in detail["negative"]


@pytest.mark.parametrize("filename,content,code,row", [
    ("pairs.csv", "other\nBENIGN-PRIVATE-MARKER", "missing_columns", None),
    ("pairs.jsonl", pairs() + "\nBENIGN-PRIVATE-MARKER", "invalid_json", 9),
])
def test_structured_import_errors(client, filename, content, code, row):
    response = client.post("/api/concepts/import?name=garden&title=Garden",
                           files={"file": (filename, content)})
    assert response.status_code == 422
    report = response.json()["detail"]
    assert report["valid"] is False and report["code"] == code and report["row"] == row
    assert "BENIGN-PRIVATE-MARKER" not in response.text


def test_list_invalid_entries_and_bundled_collisions(client):
    workspace = client.app.state.workspace
    workspace.save("concepts", "broken.json", b"{}")
    workspace.save("concepts", "uppercase.json", b"{}")
    workspace.save("files", "broken.tenet.safetensors", b"invalid benign file")
    workspace.save("files", "push.tenet.safetensors", (EXAMPLES / "push.tenet.safetensors").read_bytes())
    concepts = client.get("/api/concepts").json()["concepts"]
    assert {"name": "broken", "origin": "workspace", "valid": False,
            "error_code": "invalid_concept"} in concepts
    assert {"name": "uppercase", "origin": "workspace", "valid": False,
            "error_code": "bundled_name_conflict"} in concepts
    assert client.get("/api/concepts/uppercase").json()["origin"] == "bundled"
    files = client.get("/api/files").json()["files"]
    assert len(files) == 2
    assert files[0]["name"] == "broken.tenet.safetensors" and files[0]["valid"] is False
    assert "behavior_digest" in files[1]


def test_unconfigured_workspace_is_unavailable(tmp_path, monkeypatch):
    from tenet.app.server import create_app as backend

    monkeypatch.chdir(tmp_path)
    with TestClient(backend(tmp_path / "runs"), base_url="http://localhost") as client:
        response = client.get("/api/concepts")
        assert response.status_code == 503
        assert response.json()["detail"] == "workspace not configured"
        assert client.get("/api/workspace").status_code == 503
    assert not (tmp_path / "workspace").exists()


def test_factory_is_shared_and_configuration_is_explicit(tmp_path):
    from tenet.app.workspace import create_app as compatibility_factory

    assert compatibility_factory is create_app
    root = tmp_path / "configured"
    app = create_app(tmp_path / "runs", workspace_dir=root)
    assert app.state.workspace.root == root.resolve()
    assert not root.exists()
    with TestClient(app, base_url="http://localhost") as client:
        assert client.get("/api/files").json() == {"files": []}
        assert client.get("/api/concepts").status_code == 200
    assert not root.exists()
    root.symlink_to(tmp_path / "elsewhere")
    with pytest.raises(ValueError, match="symlink"):
        create_app(tmp_path / "other-runs", workspace_dir=root)


def test_explicit_default_workspace_preserves_launcher_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("TENET_RUNS_DIR", str(tmp_path / "persistent"))
    assert not hasattr(create_app(tmp_path / "runs").state, "workspace")
    app = create_app(tmp_path / "runs", workspace_dir=None)
    assert app.state.workspace.root == (tmp_path / "persistent" / "workspace").resolve()
    monkeypatch.setenv("TENET_WORKSPACE_DIR", str(tmp_path / "custom"))
    assert create_app(tmp_path / "runs", workspace_dir=None).state.workspace.root == (tmp_path / "custom").resolve()
    assert create_app(tmp_path / "runs", workspace_dir=tmp_path / "explicit").state.workspace.root == (tmp_path / "explicit").resolve()
    assert not (tmp_path / "persistent").exists()
    assert not (tmp_path / "custom").exists()


def test_workspace_configuration_pins_cli_path(client, tmp_path):
    root = client.app.state.workspace.root
    assert client.get("/api/workspace").json() == {"root": str(root), "runs_root": str((tmp_path / "runs").resolve())}
    assert not root.exists()


def test_reference_licences_are_registry_metadata_only(client, monkeypatch):
    from dataclasses import replace

    import tenet.app.workspace as module
    from tenet.concepts import load_concept, load_set
    from tenet.concepts.schema import Concept
    from tenet.eval.registry import REGISTRY

    entry = replace(next(iter(REGISTRY.values())), name="benign-external", licence="MIT-stand-in", role="harmless")
    monkeypatch.setitem(REGISTRY, entry.name, entry)
    real_load = module.load_set

    def bundled_only(name):
        assert name == "harmless-en"
        return real_load(name)

    monkeypatch.setattr(module, "load_set", bundled_only)
    data = load_concept("uppercase").model_dump(mode="json")
    data.update(name="metadata", paired=False, licence="definition-only")
    data["positive"] = {"ref": {"set": "benign-external"}}
    data["negative"] = {"ref": {"set": "harmless-en"}}
    doc = module.concept_document(Concept.model_validate(data))
    assert doc["positive"]["ref"]["licence"] == entry.licence
    assert doc["positive"]["count"] is None
    assert doc["negative"]["ref"]["licence"] == load_set("harmless-en").licence
    data["positive"] = {"ref": {"set": "unregistered-benign-stand-in"}}
    doc = module.concept_document(Concept.model_validate(data))
    assert doc["positive"]["ref"]["licence"] is None
    assert doc["positive"]["count"] is None
    assert doc["licence"] == "definition-only"
