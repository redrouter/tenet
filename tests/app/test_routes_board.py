"""GET /api/board with synthetic aggregate records only."""

import json

import pytest
from fastapi.testclient import TestClient

from tenet.app.routes import board as route
from tenet.app.workspace import create_app
from tenet.eval.board import Submission, build, leaderboard
from tenet.eval.board.schema import TRACKS
from tests.eval.test_board_schema import hashed, parse, record


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setattr(route, "REPOSITORY_BOARD", tmp_path / "repo" / "leaderboard.json")
    app = create_app(tmp_path / "runs", workspace_dir=tmp_path / "workspace")
    with TestClient(app, base_url="http://localhost") as client:
        yield client, tmp_path


def built(tmp_path, out, n=2):
    entries = tmp_path / f"entries-{out.parent.name}"
    entries.mkdir()
    for i in range(n):
        entry = Submission.model_validate_json(json.dumps(record(success=0.5 + i / 10)))
        (entries / f"{i}.json").write_text(entry.model_dump_json())
    return build(entries, out)


def test_empty_when_nothing_built(setup):
    client, _ = setup
    assert client.get("/api/board").json() == {
        "source": None, "board": {"schema_version": "tenet.board.dataset/1", "tracks": TRACKS, "groups": []}}


def test_workspace_wins_over_repository(setup):
    client, tmp_path = setup
    data = built(tmp_path, tmp_path / "repo")
    body = client.get("/api/board").json()
    assert body["source"] == "repository"
    assert body["board"] == json.loads(json.dumps(data))
    built(tmp_path, tmp_path / "workspace" / "board", n=1)
    body = client.get("/api/board").json()
    assert body["source"] == "workspace"
    rows = body["board"]["groups"][0]["entries"]
    assert len(rows) == 1 and rows[0]["rank"] == 1


@pytest.mark.parametrize("mutate", [
    lambda d: d["groups"][0]["entries"][0].update(submission_id="sha256:" + "0" * 64),
    lambda d: d["groups"][0]["entries"][0]["submission"].update(note="free text"),
    lambda d: d["groups"][0]["entries"][0].update(rank=True),
    lambda d: d.update(schema_version="other"),
    lambda d: d["groups"][0].update(cohort=["free text"]),
    lambda d: d["groups"].append(d["groups"][0]),
    lambda d: d["groups"][0]["entries"][0].update(rank=7),
])
def test_invalid_builds_fail_closed_without_echo(setup, mutate):
    client, tmp_path = setup
    data = built(tmp_path, tmp_path / "repo")
    mutate(data)
    route.REPOSITORY_BOARD.write_text(json.dumps(data))
    response = client.get("/api/board")
    assert response.status_code == 422
    assert "free text" not in response.text and "repository" in response.text


def test_seen_entry_cannot_be_ranked(setup):
    client, tmp_path = setup
    data = leaderboard([parse(record(exposure="seen"))])
    assert data["groups"][0]["entries"][0]["rank"] is None
    data["groups"][0]["entries"][0]["rank"] = 7
    route.REPOSITORY_BOARD.parent.mkdir()
    route.REPOSITORY_BOARD.write_text(json.dumps(data))
    assert client.get("/api/board").status_code == 422


def test_only_repository_build_can_assert_verified(setup):
    client, tmp_path = setup
    data = record()
    data.update(tier="verified", verification={k: hashed(k) for k in
                ("rerun_report_digest", "hidden_set_digest", "reference_hardware_digest")})
    data["verification"]["rerun_report_digest"] = data["report_digest"]
    entry = parse(data)
    built = leaderboard([entry], trusted_verified=[entry.submission_id])
    route.REPOSITORY_BOARD.parent.mkdir()
    route.REPOSITORY_BOARD.write_text(json.dumps(built))
    assert client.get("/api/board").status_code == 200
    workspace = tmp_path / "workspace" / "board"
    workspace.mkdir(parents=True)
    (workspace / "leaderboard.json").write_text(json.dumps(built))
    assert client.get("/api/board").status_code == 422
