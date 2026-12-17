"""The build must fail on newly introduced errors, while retaining base warnings."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

spec = importlib.util.spec_from_file_location("dependencies", Path(__file__).with_name("check_dependencies.py"))
dependencies = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dependencies)


def test_new_error_is_fatal(monkeypatch, tmp_path):
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps(["Existing benign metadata warning"]))
    monkeypatch.setattr(dependencies, "errors", lambda: {"New missing dependency"})
    monkeypatch.setattr(dependencies.sys, "argv", ["check", "verify", str(baseline)])
    with pytest.raises(RuntimeError, match="New missing dependency"):
        dependencies.main()


def test_existing_error_is_visible(monkeypatch, tmp_path, capsys):
    baseline = tmp_path / "baseline.json"
    monkeypatch.setattr(dependencies, "errors", lambda: {"Existing benign metadata warning"})
    monkeypatch.setattr(dependencies.sys, "argv", ["check", "record", str(baseline)])
    dependencies.main()
    monkeypatch.setattr(dependencies.sys, "argv", ["check", "verify", str(baseline)])
    dependencies.main()
    assert "Unchanged upstream dependency warning" in capsys.readouterr().err


def test_checker_failure_is_not_ignored(monkeypatch):
    monkeypatch.setattr(dependencies.subprocess, "run", lambda *a, **kw: SimpleNamespace(
        returncode=2, stdout="", stderr="checker unavailable"))
    with pytest.raises(RuntimeError, match="checker unavailable"):
        dependencies.errors()
