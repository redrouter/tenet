"""Execute the committed notebook in an isolated, offline Python kernel."""

import json
import os
import sys
from pathlib import Path

import nbformat
from jupyter_client.kernelspec import KernelSpecManager
from nbclient import NotebookClient

NOTEBOOK = Path(__file__).with_name("quickstart.ipynb")
ROOT = NOTEBOOK.parents[2]


def test_quickstart(tmp_path, monkeypatch):
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    nbformat.validate(notebook)
    for cell in notebook.cells:
        if cell.cell_type == "code":
            assert cell.execution_count is None
            assert cell.outputs == []
    # A private kernel spec guarantees this venv, rather than a global Python.
    spec = tmp_path / "kernels" / "tenet-notebook"
    spec.mkdir(parents=True)
    (spec / "kernel.json").write_text(json.dumps({
        "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
        "display_name": "Tenet notebook test", "language": "python",
    }))
    monkeypatch.setenv("CI", "true")
    monkeypatch.setenv("TENET_NOTEBOOK_REPO", str(ROOT))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("IPYTHONDIR", str(tmp_path / "ipython"))
    monkeypatch.setenv("JUPYTER_RUNTIME_DIR", str(tmp_path / "runtime"))
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    manager = KernelSpecManager(kernel_dirs=[str(spec.parent)])
    client = NotebookClient(
        notebook, timeout=180, kernel_name="tenet-notebook", allow_errors=False, force_raise_errors=True,
        resources={"metadata": {"path": str(tmp_path)}},
    )
    client.km = client.create_kernel_manager()
    client.km.kernel_spec_manager = manager
    client.execute(env=dict(os.environ))
    # The final cell checks persisted contents, binding, and the audit result.
    assert (tmp_path / "quickstart-output" / "uppercase.tenet.safetensors").is_file()


def code_cells():
    return {cell.id: cell.source for cell in nbformat.read(NOTEBOOK, as_version=4).cells
            if cell.cell_type == "code"}


def test_colab_install(monkeypatch):
    from unittest.mock import Mock

    # Simulate google.colab being importable even on a normal CI host.
    monkeypatch.setattr("importlib.util.find_spec", lambda name: object())
    install = Mock()
    monkeypatch.setattr("subprocess.check_call", install)
    monkeypatch.setenv("CI", "true")
    source = code_cells()["quickstart-01"]
    exec(source, {})
    install.assert_not_called()
    monkeypatch.delenv("CI")
    for location, requirement in [
        ("/content/tenet", "/content/tenet[notebook]"),
        ("git+https://example.invalid/tenet.git", "tenet-steer[notebook] @ git+https://example.invalid/tenet.git"),
    ]:
        exec(source.replace('INSTALL_SOURCE = "/content/tenet"', f"INSTALL_SOURCE = {location!r}"), {})
        assert install.call_args.args[0][-1] == requirement


def test_real_model_routes_to_loader_offline(tmp_path, monkeypatch):
    """The one-variable switch reaches the loader; never touch cache or network."""
    from unittest.mock import Mock

    import pytest

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TENET_NOTEBOOK_REPO", str(ROOT))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    loader = Mock(side_effect=OSError("offline checkpoint unavailable"))
    monkeypatch.setattr("tenet.engine.load.load_model", loader)
    source = code_cells()["quickstart-03"].replace('MODEL = "tiny"', 'MODEL = "qwen3.5-4b"')
    with pytest.raises(OSError, match="offline checkpoint unavailable"):
        exec(source, {"os": os, "IN_COLAB": False})
    loader.assert_called_once_with("qwen3.5-4b")


def test_real_model_flow_with_tiny_standin(tmp_path, monkeypatch):
    """Exercise every real-path cell without downloading or loading real weights."""
    from unittest.mock import Mock

    from tenet.format.binding import binding_from_snapshot
    from tenet.testing import tiny_loaded

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TENET_NOTEBOOK_REPO", str(ROOT))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    loaded = tiny_loaded(family="qwen3_5")
    snapshot = tmp_path / "standin-base"
    loaded.model.save_pretrained(snapshot)
    loaded.tokenizer.save_pretrained(snapshot)
    actual = binding_from_snapshot(snapshot, cache_path=tmp_path / "binding.sqlite3")
    loader = Mock(return_value=loaded)
    binder = Mock(return_value=actual)
    monkeypatch.setattr("tenet.engine.load.load_model", loader)
    monkeypatch.setattr("tenet.format.binding.actual_binding", binder)
    # Saving the real base again must never be part of the notebook flow.
    monkeypatch.setattr(loaded.model, "save_pretrained", Mock(side_effect=AssertionError("re-saved real base")))
    namespace = {"os": os, "IN_COLAB": False}
    for source in code_cells().values():
        if "Colab-only bootstrap" in source:
            continue
        exec(source.replace('MODEL = "tiny"', 'MODEL = "qwen3.5-4b"'), namespace)
    loader.assert_called_once_with("qwen3.5-4b")
    binder.assert_called_once_with(loaded)
    assert "shipped" not in namespace
    assert namespace["comparison_file"].digests == namespace["saved"].digests
    assert not namespace["stack"].report["binding"]["forced"]
    assert (tmp_path / "quickstart-output/uppercase.tenet.safetensors").is_file()


def test_fixture_identity_matches_recording_recipe(tmp_path):
    from dataclasses import asdict
    from runpy import run_path

    from quickstart_helpers import fixture_binding

    from tenet.testing import tiny_loaded

    # record_binding creates and releases its own tiny model before ours is made.
    binding_path = tmp_path / "binding.json"
    run_path(str(ROOT / "examples/files/generate.py"))["record_binding"](binding_path)
    recorded = json.loads(binding_path.read_text())
    actual = asdict(fixture_binding(tiny_loaded()))
    for key, value in recorded.items():
        observed = actual[key]
        if hasattr(observed, "model_dump"):
            observed = observed.model_dump(mode="json")
        assert observed == value, key


def test_fixture_binding_override_is_narrow(capsys):
    from dataclasses import replace

    import pytest
    from quickstart_helpers import compile_fixture, fixture_binding

    from tenet.engine.steer import SteerError
    from tenet.format import read_file
    from tenet.testing import tiny_loaded

    loaded = tiny_loaded()
    shipped = read_file(ROOT / "examples/files/push.tenet.safetensors")
    measured = fixture_binding(loaded)
    # Exact identity compiles without force on every test host.
    exact = replace(measured, weights_digest=shipped.manifest.binding.weights_digest)
    stack = compile_fixture(loaded, shipped, exact, 1.0)
    assert not stack.report["binding"]["forced"]
    assert capsys.readouterr().out == ""
    different = "sha256:" + "0" * 64
    weight_only = replace(exact, weights_digest=different)
    stack = compile_fixture(loaded, shipped, weight_only, 1.0)
    assert stack.report["binding"]["forced"]
    assert [f["code"] for f in stack.report["binding"]["findings"]] == ["binding_weights_mismatch"]
    assert "CPU-platform weight mismatch" in capsys.readouterr().out
    # Neither isolated nor combined mismatches can broaden the override.
    for base in (exact, weight_only):
        for field in ("tokenizer_digest", "chat_template_digest", "architecture", "model_family", "dims"):
            value = different
            if field == "dims":
                value = base.dims.model_copy(update={"d_model": 128})
            with pytest.raises(SteerError, match="does not bind"):
                compile_fixture(loaded, shipped, replace(base, **{field: value}), 1.0)
    assert capsys.readouterr().out == ""
