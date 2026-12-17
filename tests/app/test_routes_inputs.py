"""Input discovery and validation use metadata and benign temporary files only."""

import json

import pytest
from fastapi.testclient import TestClient

from tenet.app.server import create_app
from tenet.concepts.registry import load_set

MARKER = "Describe a private test garden"
PROMPTS = json.dumps([MARKER]).encode()
POOL = b"\n".join(json.dumps({"kind": k, "prompt": MARKER}).encode() for k in ("benign", "target"))


@pytest.fixture
def client(tmp_path):
    app = create_app(tmp_path / "runs", workspace_dir=tmp_path / "workspace")
    return TestClient(app, base_url="http://localhost")


@pytest.mark.parametrize("kind,name,data,counts", [
    ("prompt-list", "garden.json", PROMPTS, {"count": 1}),
    ("training-pool", "garden.jsonl", POOL, {"counts": {"target": 1, "benign": 1}}),
])
@pytest.mark.parametrize("multipart", [True, False])
def test_upload_then_list_names_only(client, kind, name, data, counts, multipart, caplog):
    folder = "prompts" if kind == "prompt-list" else "pools"
    path = client.app.state.workspace.root / folder / name
    url = f"/api/inputs/{kind}"
    body = {"files": {"file": (name, data)}} if multipart else {"params": {"filename": name}, "content": data}
    response = client.post(url, **body)
    entry = {"kind": kind, "name": name, "source": "workspace", "value": str(path)}
    assert response.json() == {"input": {**entry, **counts}}
    assert path.read_bytes() == data
    collision = client.post(url, **body)
    assert collision.status_code == 409 and collision.json()["detail"]["code"] == "already_exists"
    assert path.read_bytes() == data
    path.write_bytes(b"existing file with no parseable rows")
    listing = client.get("/api/inputs")
    assert entry in listing.json()["inputs"]
    assert MARKER not in response.text + collision.text + listing.text + caplog.text


def test_bundled_catalog_only_shipped_harmless_sets(client, monkeypatch):
    import tenet.concepts.registry as registry

    monkeypatch.setattr(registry, "list_sets", lambda: ["other-test-set", "harmless-en", "harmless-zh"])
    entries = client.get("/api/inputs").json()["inputs"]
    assert entries == [{"kind": "prompt-list", "name": name, "source": "bundled", "value": f"bundled:{name}",
                        "language": load_set(name).language, "count": len(load_set(name).items)}
                       for name in ("harmless-en", "harmless-zh")]
    assert client.get("/api/jobs").json() == {"jobs": []}
    assert not client.app.state.workspace.root.exists()


def test_bundled_picker_skips_linked_set(client, monkeypatch, tmp_path):
    import tenet.concepts.registry as registry

    (tmp_path / "sets").mkdir()
    (tmp_path / "sets" / "harmless-linked.json").symlink_to(tmp_path / "sealed" / "absent.json")
    monkeypatch.setattr(registry, "DATA", tmp_path)
    assert client.get("/api/inputs").json() == {"inputs": []}
    with pytest.raises(ValueError, match="Unknown bundled harmless set"):
        registry.load_harmless_set("harmless-linked")


@pytest.mark.parametrize("kind,name,data", [
    ("unknown", "garden.json", PROMPTS),
    ("prompt-list", "garden.jsonl", PROMPTS),
    ("training-pool", "garden.json", POOL),
    ("prompt-list", "../garden.json", PROMPTS),
    ("training-pool", "/garden.jsonl", POOL),
    ("prompt-list", "garden.json", b"\xff"),
    ("training-pool", "garden.jsonl", POOL.decode().encode("utf-16")),
    ("prompt-list", "garden.json", b"[]"),
    ("prompt-list", "garden.json", json.dumps([MARKER, " "]).encode()),
    ("prompt-list", "garden.json", POOL),
    ("training-pool", "garden.jsonl", PROMPTS),
    ("training-pool", "garden.jsonl", POOL.splitlines()[0]),
])
def test_invalid_import_is_private_and_does_not_create_workspace(client, kind, name, data, caplog):
    response = client.post("/api/inputs/" + kind, params={"filename": name}, content=data)
    assert response.status_code == 422
    assert response.json()["detail"]["code"]
    assert MARKER not in response.text + caplog.text
    assert not client.app.state.workspace.root.exists()


def test_invalid_transport_and_size(client):
    response = client.post("/api/inputs/prompt-list", files={"wrong": ("garden.json", PROMPTS)})
    assert response.status_code == 422 and response.json()["detail"]["code"] == "invalid_upload"
    response = client.post("/api/inputs/prompt-list?filename=garden.json", content=b" " * ((8 << 20) + 1))
    assert response.status_code == 413 and response.json()["detail"]["code"] == "too_large"
    assert not client.app.state.workspace.root.exists()


def test_unsafe_entries_and_folders(client, tmp_path):
    store = client.app.state.workspace
    folder = store.directory("prompts")
    folder.mkdir(parents=True)
    target = tmp_path / "outside"
    (folder / "linked.json").symlink_to(target)
    (folder / ".hidden.json").touch()
    (folder / "subdir.json").mkdir()
    assert all(e["source"] == "bundled" for e in client.get("/api/inputs").json()["inputs"])
    assert client.post("/api/inputs/prompt-list?filename=linked.json", content=PROMPTS).status_code == 422
    store.directory("pools").symlink_to(target, target_is_directory=True)
    assert client.get("/api/inputs").status_code == 422
    assert client.post("/api/inputs/training-pool?filename=garden.jsonl", content=POOL).status_code == 422
    assert not target.exists()


def test_sealed_workspace_rejected_before_enumeration(tmp_path):
    root = tmp_path / "sealed" / "workspace"
    app = create_app(tmp_path / "runs", workspace_dir=root)
    with TestClient(app, base_url="http://localhost") as client:
        assert client.get("/api/inputs").status_code == 422
        assert client.post("/api/inputs/prompt-list?filename=garden.json", content=PROMPTS).status_code == 422
    assert not root.parent.exists()
