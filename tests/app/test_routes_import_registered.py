"""POST /api/files/import-registered with the tiny offline model and benign example files."""

import os
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch
from fastapi.testclient import TestClient

from tenet.app.inference import mount
from tenet.app.workspace import create_app
from tenet.format.binding import actual_binding
from tenet.format.build import FileBuilder, Profile, additive
from tenet.format.io import read_file
from tenet.testing import tiny_loaded

TOKEN = "test-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
ROUTE = "/api/files/import-registered"
NAME = "style.tenet.safetensors"


def build(binding, path, default=1.0, **metadata):
    FileBuilder("style", binding, **metadata).add(additive(
        "push", [1], torch.full((1, 64), 3.0), unit="abs",
        strength={"default": default, "min": 0.0, "max": 2.0})).save(path)


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    loaded = tiny_loaded("qwen3")
    root = tmp_path / "base"
    loaded.model.save_pretrained(root)
    loaded.tokenizer.save_pretrained(root)
    loaded.model.config._name_or_path = str(root)
    actual = actual_binding(loaded)
    binding = {k: getattr(actual, k) for k in ("weights_digest", "tokenizer_digest",
               "chat_template_digest", "dims", "source", "architecture", "model_family")}
    served = tmp_path / "served"
    served.mkdir()
    build(binding, served / NAME)
    Profile.from_files(files=[{"path": NAME}], base_dir=served, name="combo").save(served / "combo.json")
    workspace = tmp_path / "workspace"
    (workspace / "files").mkdir(parents=True)
    return loaded, binding, served, workspace


def client_for(tmp_path, loaded, files, workspace, **kwargs):
    app = create_app(tmp_path / "runs", TOKEN, workspace_dir=workspace)
    mount(app, loaded, files, token=TOKEN, **kwargs)
    return TestClient(app, base_url="http://localhost", headers=AUTH)


def test_import_copies_then_is_idempotent(setup, tmp_path):
    loaded, _, served, workspace = setup
    with client_for(tmp_path, loaded, served, workspace) as client:
        kinds = {f["name"]: f["kind"] for f in client.get("/api/inference").json()["files"]}
        assert kinds == {"style": "file", "combo": "profile"}
        assert client.get("/api/files").json() == {"files": []}
        first = client.post(ROUTE, json={"name": "style"})
        assert first.status_code == 200
        listed = client.get("/api/files").json()["files"]
        assert first.json() == {"imported": True, "file": listed[0]}
        assert listed[0]["name"] == NAME
        assert listed[0]["behavior_digest"] == read_file(served / NAME).digests.behavior_digest
        assert (workspace / "files" / NAME).read_bytes() == (served / NAME).read_bytes()
        again = client.post(ROUTE, json={"name": "style"})
        assert again.status_code == 200 and again.json() == {"imported": False, "file": listed[0]}
        assert client.get(f"/api/files/{NAME}").status_code == 200


def test_serving_the_workspace_itself_is_not_an_import(setup, tmp_path):
    loaded, binding, _, workspace = setup
    build(binding, workspace / "files" / NAME)
    before = (workspace / "files" / NAME).read_bytes()
    with client_for(tmp_path, loaded, workspace / "files", workspace, shared_workspace=True) as client:
        response = client.post(ROUTE, json={"name": "style"})
        assert response.status_code == 200
        assert response.json() == {"imported": False, "file": client.get("/api/files").json()["files"][0]}
    assert (workspace / "files" / NAME).read_bytes() == before


@pytest.mark.parametrize("occupant", ["different", "invalid"])
def test_never_overwrites_a_different_workspace_file(setup, tmp_path, occupant):
    loaded, binding, served, workspace = setup
    target = workspace / "files" / NAME
    if occupant == "different":
        build(binding, target, default=0.5)
    else:
        target.write_bytes(b"benign placeholder")
    before = target.read_bytes()
    with client_for(tmp_path, loaded, served, workspace) as client:
        response = client.post(ROUTE, json={"name": "style"})
    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "workspace_name_conflict"
    assert target.read_bytes() == before


@pytest.mark.parametrize("change", ["rebuilt", "corrupt", "oversized", "deleted"])
def test_changed_registered_bytes_are_refused(setup, tmp_path, change, monkeypatch):
    loaded, binding, served, workspace = setup
    with client_for(tmp_path, loaded, served, workspace) as client:
        source = served / NAME
        if change == "rebuilt":
            source.unlink()
            build(binding, source, default=0.5)
        elif change == "corrupt":
            source.write_bytes(source.read_bytes()[:-8])
        elif change == "oversized":
            monkeypatch.setattr("tenet.app.routes.workspace.MAX_FILE_BYTES", source.stat().st_size - 1)
        else:
            source.unlink()
        response = client.post(ROUTE, json={"name": "style"})
    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "registered_file_changed"
    assert not (workspace / "files" / NAME).exists()


def test_profiles_are_not_importable(setup, tmp_path):
    loaded, _, served, workspace = setup
    with client_for(tmp_path, loaded, served, workspace) as client:
        response = client.post(ROUTE, json={"name": "combo"})
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "profile_not_importable"
    assert list((workspace / "files").iterdir()) == []


def test_unknown_alias_and_chat_off_are_404_without_echo(setup, tmp_path):
    loaded, _, served, workspace = setup
    marker = "BENIGN-PRIVATE-ALIAS-MARKER"
    with client_for(tmp_path, loaded, served, workspace) as client:
        for name in (marker, "../served/" + NAME, NAME, str(served / NAME)):
            response = client.post(ROUTE, json={"name": name})
            assert response.status_code == 404 and marker not in response.text
            assert "served" not in response.text
    off = create_app(tmp_path / "runs-off", TOKEN, workspace_dir=workspace)
    with TestClient(off, base_url="http://localhost", headers=AUTH) as client:
        assert client.post(ROUTE, json={"name": "style"}).status_code == 404
    assert list((workspace / "files").iterdir()) == []


def test_malformed_bodies_are_refused_without_echo(setup, tmp_path):
    loaded, _, served, workspace = setup
    marker = "BENIGN-PRIVATE-BODY-MARKER"
    with client_for(tmp_path, loaded, served, workspace) as client:
        for body in (marker.encode(), b'{"name": 7}', b'["style"]', b'{"' + marker.encode() + b'": 1}'):
            response = client.post(ROUTE, content=body, headers={"Content-Type": "application/json"})
            assert response.status_code == 422 and marker not in response.text
        large = client.post(ROUTE, content=b'{"name": "' + b"a" * 8192 + b'"}')
        assert large.status_code == 413


def test_token_and_same_origin_rules_apply(setup, tmp_path):
    loaded, _, served, workspace = setup
    with client_for(tmp_path, loaded, served, workspace) as client:
        client.headers.pop("Authorization")
        assert client.post(ROUTE, json={"name": "style"}).status_code == 401
        assert client.post(ROUTE, json={"name": "style"},
                           headers={"Authorization": "Bearer wrong"}).status_code == 401
        client.headers.update(AUTH)
        assert client.post(ROUTE, json={"name": "style"},
                           headers={"Origin": "https://foreign.example"}).status_code == 403
        assert client.post(ROUTE, json={"name": "style"},
                           headers={"Sec-Fetch-Site": "cross-site"}).status_code == 403
    assert list((workspace / "files").iterdir()) == []


def test_cross_site_is_refused_with_no_token_set(setup, tmp_path):
    loaded, _, served, workspace = setup
    app = create_app(tmp_path / "runs", workspace_dir=workspace)
    mount(app, loaded, served)
    with TestClient(app, base_url="http://localhost") as client:
        assert client.post(ROUTE, json={"name": "style"},
                           headers={"Origin": "https://foreign.example"}).status_code == 403
        assert client.post(ROUTE, json={"name": "style"},
                           headers={"Sec-Fetch-Site": "cross-site"}).status_code == 403
        assert list((workspace / "files").iterdir()) == []
        assert client.post(ROUTE, json={"name": "style"}).json()["imported"] is True


def test_empty_and_deeply_nested_bodies_are_422(setup, tmp_path, monkeypatch):
    loaded, _, served, workspace = setup
    with client_for(tmp_path, loaded, served, workspace) as client:
        for body in (b"", b"[" * 4000, b'{"name":' * 400):
            response = client.post(ROUTE, content=body, headers={"Content-Type": "application/json"})
            assert response.status_code == 422 and isinstance(response.json()["detail"], str)

        def overflow(data):
            raise RecursionError

        monkeypatch.setattr("tenet.app.routes.workspace.json.loads", overflow)
        assert client.post(ROUTE, content=b'{"name": "style"}').status_code == 422
    assert list((workspace / "files").iterdir()) == []


def test_single_file_profile_is_not_importable(setup, tmp_path):
    loaded, _, served, workspace = setup
    (served / "combo.json").unlink()
    Profile.from_files(files=[{"path": NAME}], base_dir=served, name="solo").save(served / "solo.json")
    with client_for(tmp_path, loaded, served, workspace) as client:
        response = client.post(ROUTE, json={"name": "solo"})
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "profile_not_importable"
    assert list((workspace / "files").iterdir()) == []


@pytest.mark.parametrize("stem", ["a..b", "n" * 190])
def test_alias_the_workspace_name_check_refuses(setup, tmp_path, stem):
    loaded, binding, served, workspace = setup
    build(binding, served / f"{stem}.tenet.safetensors", default=0.5)
    with client_for(tmp_path, loaded, served, workspace) as client:
        assert stem in {f["name"] for f in client.get("/api/inference").json()["files"]}
        response = client.post(ROUTE, json={"name": stem})
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "name_not_importable"
    assert stem not in response.text and str(tmp_path) not in response.text
    assert list((workspace / "files").iterdir()) == []


@pytest.mark.parametrize("link", ["file", "dangling"])
def test_symlink_occupant_is_a_conflict_and_is_not_written_through(setup, tmp_path, link):
    loaded, binding, served, workspace = setup
    outside = tmp_path / "outside.tenet.safetensors"
    if link == "file":
        build(binding, outside)  # Same behavior as the served file: still a conflict.
        before = outside.read_bytes()
    (workspace / "files" / NAME).symlink_to(outside)
    with client_for(tmp_path, loaded, served, workspace) as client:
        response = client.post(ROUTE, json={"name": "style"})
    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "workspace_name_conflict"
    assert str(tmp_path) not in response.text
    assert (workspace / "files" / NAME).is_symlink()
    assert outside.read_bytes() == before if link == "file" else not outside.exists()


@pytest.mark.parametrize("change", ["rebuilt", "corrupt", "deleted", "symlink"])
def test_reimport_after_the_served_file_changes_is_idempotent(setup, tmp_path, change):
    loaded, binding, served, workspace = setup
    source = served / NAME
    with client_for(tmp_path, loaded, served, workspace) as client:
        first = client.post(ROUTE, json={"name": "style"})
        assert first.status_code == 200 and first.json()["imported"] is True
        saved = (workspace / "files" / NAME).read_bytes()
        source.unlink()
        if change == "rebuilt":
            build(binding, source, default=0.5)
        elif change == "corrupt":
            source.write_bytes(saved[:-8])
        elif change == "symlink":
            source.symlink_to(workspace / "files" / NAME)
        again = client.post(ROUTE, json={"name": "style"})
    assert again.status_code == 200
    assert again.json() == {"imported": False, "file": first.json()["file"]}
    assert (workspace / "files" / NAME).read_bytes() == saved


def test_same_behavior_different_content_is_refused(setup, tmp_path):
    loaded, binding, served, workspace = setup
    source = served / NAME
    admitted = read_file(source).digests
    with client_for(tmp_path, loaded, served, workspace) as client:
        source.unlink()
        build(binding, source, provenance={"seed": 7})
        swapped = read_file(source).digests
        assert swapped.behavior_digest == admitted.behavior_digest
        assert swapped.content_digest != admitted.content_digest
        response = client.post(ROUTE, json={"name": "style"})
    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "registered_file_changed"
    assert list((workspace / "files").iterdir()) == []


@pytest.mark.parametrize("where", ["outside", "inside"])
def test_symlinked_source_is_refused(setup, tmp_path, where):
    loaded, binding, served, workspace = setup
    source = served / NAME
    elsewhere = (tmp_path if where == "outside" else served) / "moved.tenet.safetensors"
    with client_for(tmp_path, loaded, served, workspace) as client:
        os.replace(source, elsewhere)  # Identical bytes, reached through a link.
        source.symlink_to(elsewhere)
        response = client.post(ROUTE, json={"name": "style"})
    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "registered_file_changed"
    assert str(tmp_path) not in response.text
    assert list((workspace / "files").iterdir()) == []


def test_source_outside_the_registered_directory_is_refused(setup, tmp_path):
    loaded, _, served, workspace = setup
    moved = tmp_path / "moved"
    with client_for(tmp_path, loaded, served, workspace) as client:
        served.rename(moved)
        served.symlink_to(moved)  # The same path now resolves outside the registered directory.
        response = client.post(ROUTE, json={"name": "style"})
    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "registered_file_changed"
    assert list((workspace / "files").iterdir()) == []


@pytest.mark.parametrize("winner", ["same", "different"])
def test_losing_the_save_race_reads_the_occupant(setup, tmp_path, winner, monkeypatch):
    loaded, binding, served, workspace = setup
    target = workspace / "files" / NAME

    def beaten(self, folder, name, data):
        # Another request published the name between the occupancy check and the write.
        if winner == "same":
            target.write_bytes(data)
        else:
            build(binding, target, default=0.5)
        raise FileExistsError(name)

    monkeypatch.setattr("tenet.app.workspace.Workspace.save", beaten)
    with client_for(tmp_path, loaded, served, workspace) as client:
        response = client.post(ROUTE, json={"name": "style"})
        if winner == "same":
            assert response.status_code == 200
            assert response.json() == {"imported": False, "file": client.get("/api/files").json()["files"][0]}
        else:
            assert response.status_code == 409
            assert response.json()["detail"]["code"] == "workspace_name_conflict"
            assert target.read_bytes() != (served / NAME).read_bytes()


def test_concurrent_imports_publish_one_file(setup, tmp_path):
    loaded, _, served, workspace = setup
    with client_for(tmp_path, loaded, served, workspace) as client:
        with ThreadPoolExecutor(8) as pool:
            responses = list(pool.map(lambda _: client.post(ROUTE, json={"name": "style"}), range(8)))
        listed = client.get("/api/files").json()["files"]
    assert [r.status_code for r in responses] == [200] * 8
    assert sorted(r.json()["imported"] for r in responses) == [False] * 7 + [True]
    assert all(r.json()["file"] == listed[0] for r in responses)
    assert [p.name for p in (workspace / "files").iterdir()] == [NAME]
    assert (workspace / "files" / NAME).read_bytes() == (served / NAME).read_bytes()
