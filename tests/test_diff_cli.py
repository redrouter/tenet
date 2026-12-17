import json

from tenet.cli.main import main


def _run(capsys, *args, status=0):
    assert main(["diff", *args, "--json"]) == status
    result = json.loads(capsys.readouterr().out)
    assert result["ok"] == (status == 0)
    return result["data"]


def test_discover(monkeypatch, capsys):
    def fake(query, limit):
        assert (query, limit) == ("tiny", 2)
        return [dict(downloads=9, likes=4, repo="test/tiny", bases=["test/base"])]

    monkeypatch.setattr("tenet.diff.discover.discover", fake)
    assert _run(capsys, "discover", "tiny", "--limit", "2")[0]["likes"] == 4
    assert main(["diff", "discover", "tiny", "--limit", "2"]) == 0
    assert "test/tiny" in capsys.readouterr().out


def test_diff_round_trip(monkeypatch, capsys, tmp_path):
    report = tmp_path / "scan.json"

    def fake(base, target, **options):
        assert (base, target) == ("base", "target")
        assert options["pattern"] == "writer" and options["base_revision"] == "rev"
        return {"rows": options["rows"], "raw": True}

    monkeypatch.setattr("tenet.diff.scan.scan", fake)
    monkeypatch.setattr("tenet.diff.scan.summary", lambda r: {"count": r["rows"]})
    monkeypatch.setattr("tenet.diff.scan.compare_reports", lambda a, b: {"same": a == b})
    args = ["scan", "base", "target", "--base-revision", "rev", "--rows", "3", "--out", str(report)]
    _run(capsys, *args, status=2)
    args += ["--pattern", "writer"]
    assert _run(capsys, *args) == {"count": 3}
    _run(capsys, *args, status=3)
    assert json.loads(report.read_text()) == {"rows": 3, "raw": True}
    assert _run(capsys, "report", str(report)) == {"count": 3}
    assert _run(capsys, "compare", str(report), str(report)) == {"same": True}
    report.write_text("[]")
    _run(capsys, "report", str(report), status=3)
    _run(capsys, "report", str(tmp_path / "missing"), status=5)
