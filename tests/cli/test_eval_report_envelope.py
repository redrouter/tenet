"""Opt-in aggregate report snapshots use the same CLI envelope on exits 0 and 6."""

import json

import pytest

from tenet.cli.main import main
from tenet.eval.report import SCHEMA


@pytest.mark.parametrize("failed", [False, True])
@pytest.mark.parametrize("include", [False, True])
def test_eval_report_envelope(tmp_path, monkeypatch, capsys, failed, include):
    constraints = [{"name": "fixture check", "status": "failed" if failed else "passed"}]
    report = {"schema": SCHEMA, "run_id": "fixture", "constraints": {"garden": constraints},
              "verdict": {"garden": {}}, "headline": {}, "complete": True, "incomplete": [], "wall_seconds": 0}

    class Runner:
        def __init__(self, *args, out, **kwargs):
            self.dir = out

        def run(self):
            (self.dir / "report.json").write_text(json.dumps(report))
            return report

    monkeypatch.setattr("tenet.eval.runner.Runner", Runner)
    monkeypatch.setattr("tenet.engine.load.load_model", lambda *args, **kw: object())
    monkeypatch.setattr("tenet.eval.sealed.SealedStore", lambda *args: object())
    monkeypatch.setattr("tenet.eval.judges.discover", lambda: {"wildguard": object, "qwen_refusal": object})
    args = ["eval", "--model", "fixture", "--variant", "garden.tenet.safetensors", "--out", str(tmp_path), "--json"]
    assert main(args + (["--include-report"] if include else [])) == (6 if failed else 0)
    envelope = json.loads(capsys.readouterr().out)
    assert envelope["ok"] is (not failed)
    path = tmp_path / "report.json"
    expected = {k: report[k] for k in ("run_id", "headline", "complete", "incomplete", "wall_seconds", "verdict")}
    expected.update(report=str(path), constraints_failed={"garden": ["fixture check"]} if failed else {})
    if include:
        expected["report_data"] = json.loads(path.read_text())
    assert envelope["data"] == expected


def test_judge_notice_precedes_base_load(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_CACHE", str(tmp_path))

    def unavailable(*args, **kwargs):
        notice = capsys.readouterr().err
        assert "allenai/wildguard" in notice and " GB" in notice
        assert "Qwen/Qwen3.5-27B" not in notice
        raise OSError

    monkeypatch.setattr("tenet.engine.load.load_model", unavailable)
    assert main(["eval", "--model", "fixture", "--judge=primary", "--json"]) == 5
    assert not json.loads(capsys.readouterr().out)["ok"]


def test_uncached_edited_checkpoint_stops_before_loading(monkeypatch, capsys, tmp_path):
    from tenet.eval.variants import Variant

    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.setattr("tenet.engine.load.load_model", lambda *a, **k: pytest.fail("loaded a model"))
    path = tmp_path / "edited.json"
    Variant(name="edited", kind="weight_edited", checkpoint_repo="fixture/edited", revision="a" * 40).save(path)
    assert main(["eval", "--model", "fixture", "--variant", str(path), "--allow-two-models", "--json"]) == 5
    assert f"hf download fixture/edited --revision {'a' * 40}" in json.loads(capsys.readouterr().out)["error"]["message"]
