"""Packaged UI fallback and clear failures without frontend assets."""

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("torch")  # API route discovery uses the core dependencies.

from fastapi.testclient import TestClient

from tenet.app import server


def test_frontend_lookup(tmp_path, monkeypatch, capsys):
    local, packaged = tmp_path / "local", tmp_path / "packaged"
    monkeypatch.setattr(server, "WEB_DIST", local)
    monkeypatch.setattr(server, "WEB_PACKAGE_JSON", local.parent / "package.json")
    monkeypatch.setattr(server, "PACKAGE_WEB_DIST", packaged)

    def request(path="/"):
        # No lifespan: this test needs neither workers nor a CLI subprocess.
        return TestClient(server.create_app(tmp_path / "runs"),
                          base_url="http://127.0.0.1").get(path)

    response = request()
    assert capsys.readouterr().err.strip() == response.json()["detail"]
    assert response.status_code == 503
    assert "pip install" in response.json()["detail"]
    assert "npm run build" in response.json()["detail"]
    assert request("/api/unknown").status_code == 404
    (local.parent / "package.json").write_text("{}")
    for directory, content in ((packaged, "packaged"), (local, "local")):
        (directory / "assets").mkdir(parents=True)
        (directory / "index.html").write_text(content)
        (directory / "assets" / "index-abc123.js").write_text("// benign asset")
        assert request().text == content
        assert request("/workbench").text == content
        assert request("/assets/index-abc123.js").status_code == 200
        assert request("/assets/missing.js").status_code == 404
        assert request("/..%2Foutside").status_code == 404


def test_installed_package_ignores_unrelated_web_dist(tmp_path, monkeypatch):
    local = tmp_path / "web" / "dist"
    packaged = tmp_path / "package" / "dist"
    for directory, content in ((local, "unrelated"), (packaged, "tenet")):
        directory.mkdir(parents=True)
        (directory / "index.html").write_text(content)
    monkeypatch.setattr(server, "WEB_DIST", local)
    monkeypatch.setattr(server, "WEB_PACKAGE_JSON", local.parent / "package.json")
    monkeypatch.setattr(server, "PACKAGE_WEB_DIST", packaged)
    app = server.create_app(tmp_path / "runs")
    assert TestClient(app, base_url="http://127.0.0.1").get("/").text == "tenet"
