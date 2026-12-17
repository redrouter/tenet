"""Pinned sizes and simulated Hub snapshots. No network or model downloads."""

import math

import huggingface_hub
import huggingface_hub.constants
import huggingface_hub.errors
import pytest

from tenet.engine import catalog
from tenet.engine.models import MODELS, REFERENCE
from tenet.engine.runtime_files import RUNTIME_FILES, RuntimeFiles

SMALL = "qwen3-0.6b"


@pytest.fixture
def hub(tmp_path, monkeypatch):
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.setattr(huggingface_hub.HfApi, "model_info", lambda *a, **k: pytest.fail("unexpected Hub lookup"))
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **k: pytest.fail("unexpected pull"))


def devices(total, device="cpu"):
    return {"auto": device, "devices": [{"id": device, "type": device, "total_bytes": total}]}


def test_offline_sizes_for_every_pin(hub, monkeypatch):
    assert set(RUNTIME_FILES) == {(s.hf_repo, s.revision) for s in MODELS.values()}
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    models = catalog.list_models(devices=devices(10**12), wait=True)
    assert [m["name"] for m in models] == list(MODELS)
    for m in models:
        assert m["download_bytes"] > m["weights_bytes"] > 0 and not m["cached"]
        assert catalog.download_status(m["name"])["download_bytes"] == m["download_bytes"]
        assert m["fits"] is True
    small = next(m for m in models if m["name"] == SMALL)
    assert small["weights_bytes"] == 1_503_300_328
    assert small["download_bytes"] == 1_514_733_679
    assert [m["name"] for m in models if m["recommended"]] == [REFERENCE]
    monkeypatch.delenv("HF_HUB_OFFLINE")
    assert catalog.list_models(devices=devices(10**12)) == models


def test_memory_estimates_and_recommendations_follow_loader_dtype(hub):
    def listing(device):
        return {m["name"]: m for m in catalog.list_models(devices=devices(12_000_000_000, device))}

    cpu, mps = listing("cpu"), listing("mps")
    assert cpu[REFERENCE]["memory_estimate_bytes"] == math.ceil(4_659_865_088 * 4 * 1.2)
    assert mps[REFERENCE]["memory_estimate_bytes"] == math.ceil(4_659_865_088 * 2 * 1.2)
    assert not cpu[REFERENCE]["fits"] and cpu["qwen3-1.7b"]["recommended"]
    assert mps[REFERENCE]["fits"] and mps[REFERENCE]["recommended"]
    assert all(m["fits"] is None for m in catalog.list_models(devices=devices(None)))


def test_recommends_largest_fitting_when_reference_does_not_fit():
    entries = [dict(name=n, validated=True, reference=n == REFERENCE, weights_bytes=w, fits=f)
               for n, w, f in ((REFERENCE, 900, False), ("a", 500, True), ("b", 700, True), ("c", 800, False))]
    assert catalog._recommend(entries) == "b"
    for entry in entries:
        entry["fits"] = False
    assert catalog._recommend(entries) == "a"
    for entry in entries:
        entry.update(fits=None, weights_bytes=None)
    assert catalog._recommend(entries) == REFERENCE


def tiny_files(monkeypatch, spec):
    """Keep the real filenames but use tiny blobs in the temporary cache."""
    key = spec.hf_repo, spec.revision
    files = RUNTIME_FILES[key]
    sizes = {name: i for i, name in enumerate(files.sizes, 1)}
    monkeypatch.setitem(RUNTIME_FILES, key, RuntimeFiles(files.parameters, sizes))
    return sizes


@pytest.mark.parametrize("name", MODELS)
def test_runtime_files_suffice_without_readme(hub, monkeypatch, name):
    spec = MODELS[name]
    sizes = tiny_files(monkeypatch, spec)
    assert {"config.json", "tokenizer.json", "tokenizer_config.json"} <= sizes.keys()
    assert "README.md" not in sizes
    if spec.vision:
        assert "chat_template.jinja" in sizes
    snapshot = catalog.snapshot_dir(spec)
    snapshot.mkdir(parents=True)
    for filename, size in sizes.items():
        (snapshot / filename).write_bytes(bytes(size))
    for offline in ("0", "1"):
        monkeypatch.setenv("HF_HUB_OFFLINE", offline)
        assert catalog.download_status(name)["cached"]
        assert catalog.download_notice(name) is None and catalog.download_required(name) is None
        assert not catalog.pull(name)["downloaded"]
        entry = next(m for m in catalog.list_models(devices=devices(None)) if m["name"] == name)
        assert entry["cached"] and entry["download_bytes"] == sum(sizes.values())
    # Extra files cannot inflate sizes or compensate for any missing runtime file.
    (snapshot / "README.md").write_text("extra")
    (snapshot / "consolidated.safetensors").write_bytes(b"extra")
    assert catalog.download_status(name)["download_bytes"] == sum(sizes.values())
    for filename, size in sizes.items():
        path = snapshot / filename
        path.unlink()
        assert not catalog.download_status(name, wait=False)["cached"]
        path.write_bytes(bytes(size - 1))
        assert not catalog.download_status(name)["cached"]
        path.write_bytes(bytes(size))


def test_download_guard_and_notice(hub):
    spec = MODELS[SMALL]
    assert catalog.download_required(SMALL) == {
        "code": "download_required", "model": SMALL, "repo": spec.hf_repo,
        "revision": spec.revision, "download_bytes": 1_514_733_679}
    assert catalog.download_notice(SMALL) == (
        f"Downloading {SMALL} ({spec.hf_repo}@{spec.revision[:7]}) 1.5 GB to the Hugging Face cache")
    assert catalog.download_required("not-a-model") is None


def test_pull_requires_tokenizer_and_reports_progress(hub, monkeypatch):
    spec = MODELS[SMALL]
    sizes = tiny_files(monkeypatch, spec)
    total = sum(sizes.values())
    snapshot = catalog.snapshot_dir(spec)
    snapshot.mkdir(parents=True)
    for name, size in sizes.items():
        if name != "tokenizer.json":
            (snapshot / name).write_bytes(bytes(size))
    assert catalog.download_required(SMALL) is not None
    pulls, seen = [], []

    def snapshot_download(repo, *, revision, allow_patterns):
        pulls.append((repo, revision, set(allow_patterns)))
        if len(pulls) == 2:
            (snapshot / "tokenizer.json").write_bytes(bytes(sizes["tokenizer.json"]))
        return str(snapshot)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    with pytest.raises(huggingface_hub.errors.LocalEntryNotFoundError, match="incomplete"):
        catalog.pull(SMALL)
    result = catalog.pull(SMALL, progress=lambda done, total: seen.append((done, total)))
    assert result["downloaded"] and result["cached"] and result["download_bytes"] == total
    assert seen[-1] == (total, total)
    assert not catalog.pull(SMALL)["downloaded"]
    assert pulls == [(spec.hf_repo, spec.revision, set(sizes))] * 2
    with pytest.raises(KeyError):
        catalog.pull("not-a-model")


def test_watch_measures_partial_blobs(hub):
    spec = MODELS[SMALL]
    blobs = catalog.snapshot_dir(spec).parents[1] / "blobs"
    blobs.mkdir(parents=True)
    (blobs / "existing").write_bytes(b"{}")
    watch = catalog.DownloadWatch(spec, present=2, total=322)
    (blobs / "partial.incomplete").write_bytes(b"p" * 100)
    assert watch.done() == 102
    (blobs / "more.incomplete").write_bytes(b"p" * 1000)
    assert watch.done() == 322


def test_error_summary_has_no_paths():
    code, status, message = catalog.error_summary(OSError("cannot open /home/user/.cache/x/y.bin"))
    assert (code, status) == ("failure", 1) and "/home" not in message and "<path>" in message
    assert catalog.error_summary(KeyError("unknown model 'x'"))[:2] == ("validation_failed", 3)
    offline = huggingface_hub.errors.LocalEntryNotFoundError("missing")
    assert catalog.error_summary(offline)[:2] == ("unavailable", 5)


def test_load_model_announces_before_downloading(monkeypatch):
    from tenet.engine import load

    class Stop(Exception):
        pass

    announced = []

    def announce(spec):
        announced.append(spec.name)
        raise Stop

    monkeypatch.setattr(catalog, "announce_download", announce)
    with pytest.raises(Stop):
        load.load_model(SMALL, device="cpu")
    assert announced == [SMALL]


def test_announce_writes_stderr_only(hub, capsys):
    catalog.announce_download(SMALL)
    out, err = capsys.readouterr()
    assert out == "" and err.startswith(f"Downloading {SMALL} (")
