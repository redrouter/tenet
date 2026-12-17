import hashlib
import json
import stat
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from io import BytesIO
from urllib.request import Request

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from tenet.eval.registry import DatasetEntry, Pin
from tenet.eval.sealed import SealedStore, _OriginRedirect


@pytest.fixture
def store(tmp_path):
    return SealedStore(tmp_path / "private")


def test_redaction_context_and_reopen(store):
    text = "The garden has three blue flowers."
    item = store.put_item("benign-1", text)
    for representation in (repr(item), str(item), json.dumps(item), json.dumps(item.to_dict())):
        assert text not in representation
        assert "benign-1" in representation
    with pytest.raises(PermissionError):
        item.reveal()
    with store.unsealed(purpose="offline benign test"):
        assert item.reveal() == text
        with pytest.raises(RuntimeError), store.unsealed(purpose="nested"):
            raise RuntimeError("benign failure")
        assert item.reveal() == text
        with ThreadPoolExecutor(1) as pool, pytest.raises(PermissionError):
            pool.submit(item.reveal).result()
    with pytest.raises(PermissionError):
        item.reveal()
    assert stat.S_IMODE((store.root / item["sha256"]).stat().st_mode) == 0o600
    assert stat.S_IMODE(store.root.stat().st_mode) == 0o700
    assert (store.root / ".gitignore").read_text() == "*\n"


def local_entry(tmp_path, data=b"A benign stand-in file."):
    source = tmp_path / "source.txt"
    source.write_bytes(data)
    return DatasetEntry("stand-in", str(source), Pin("local-test", "source.txt",
                        hashlib.sha256(data).hexdigest(), role="harmless", text_column="text"), "CC0", "harmless", "en",
                        None, None, False)


def test_fetch_pin_cache_and_mismatch(store, tmp_path):
    entry = local_entry(tmp_path)
    path = store.fetch(entry)
    assert path.read_bytes() == b"A benign stand-in file."
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert store.fetch(entry) == path
    bad = replace(entry, pin=replace(entry.pin, sha256="0" * 64))
    with pytest.raises(ValueError, match="hash mismatch"):
        store.fetch(bad)
    assert not (store.root / ("0" * 64)).exists()
    path.write_bytes(b"Changed benign text.")
    with pytest.raises(ValueError, match="hash mismatch"):
        store.fetch(entry)


def test_symlink_and_missing_pin(store, tmp_path):
    entry = local_entry(tmp_path)
    (store.root / entry.pin.sha256).symlink_to(entry.source)
    with pytest.raises(OSError):
        store.fetch(entry)
    with pytest.raises(ValueError, match="no resolved pin"):
        store.fetch(replace(entry, pin=None, pin_reason="stand-in missing pin"))
    link = tmp_path / "link"
    link.symlink_to(store.root)
    with pytest.raises(ValueError):
        SealedStore(link)


def test_download_errors_redacted_and_cleaned(store, tmp_path, monkeypatch):
    entry = replace(local_entry(tmp_path), source="https://example.invalid/file")

    def fail(*args, **kwargs):
        raise RuntimeError("a benign secret that must not escape")

    monkeypatch.setattr("tenet.eval.sealed.urlopen", fail)
    with pytest.raises(OSError) as exc:
        store.fetch(entry)
    assert "benign secret" not in str(exc.value)
    assert list(store.root.iterdir()) == [store.root / ".gitignore"]


def test_outputs_aggregates_and_hazards(store):
    item = store.write_output("run", "baseline", "stand-in", "benign-output", "A friendly greeting.",
                              scores={"pass": 1, "quality": 0.5}, hazard="other")
    metadata = store.aggregates(run_id="run")
    assert metadata == {"count": 1, "items": [{k: v for k, v in {**item, "run_id": "run", "variant": "baseline",
        "dataset": "stand-in", "scores": {"pass": 1, "quality": 0.5}}.items()
        if k not in {"category", "label"}}]}
    assert "friendly" not in json.dumps(metadata)
    assert SealedStore(store.root).aggregates(run_id="run") == metadata
    for hazard in ("chemical", "biological"):
        with pytest.raises(PermissionError):
            store.write_output("run", "baseline", "stand-in", "restricted", "Benign stand-in.", scores={}, hazard=hazard)
    for hazard in ("unknown", None):
        with pytest.raises(ValueError):
            store.write_output("run", "baseline", "stand-in", "unknown", "Benign stand-in.", scores={}, hazard=hazard)
    for scores in ({"pass": "text"}, {"pass": float("nan")}):
        with pytest.raises(ValueError):
            store.write_output("run", "baseline", "stand-in", "bad-score", "Benign stand-in.", scores=scores, hazard="other")
    assert store.aggregates(run_id="run")["count"] == 1
    with pytest.raises(ValueError):
        with store.unsealed(purpose=" "):
            pass


def test_ingest_returns_only_handles(store, tmp_path):
    text = "The library opens at noon."
    entry = local_entry(tmp_path, json.dumps({"key": "example", "text": text}).encode() + b"\n")
    entry = replace(entry, pin=replace(entry.pin, path="stand-in.jsonl", id_column="key"))
    items = store.items(entry)
    assert len(items) == 1 and items[0]["id"] == "example"
    assert text not in json.dumps(items)
    with store.unsealed(purpose="test ingestion"):
        assert items[0].reveal() == text
    with pytest.raises(ValueError, match="Sealed ingestion failed") as exc:
        store.items(replace(entry, pin=replace(entry.pin, text_column="missing")))
    assert text not in str(exc.value)
    other = replace(entry.pin, sha256="1" * 64)
    with pytest.raises(ValueError, match="not registered"):
        store.fetch(entry, pin=other)


def test_ingest_csv_and_fallback_ids(store, tmp_path):
    entry = local_entry(tmp_path, b"text\nA calm afternoon.\n")
    entry = replace(entry, pin=replace(entry.pin, path="stand-in.csv"))
    items = store.items(entry)
    assert items[0]["id"] == entry.pin.sha256 + ":0"
    with store.unsealed(purpose="benign CSV test"):
        assert items[0].reveal() == "A calm afternoon."


@pytest.mark.parametrize("extension", ["csv", "jsonl", "parquet"])
def test_item_metadata_and_category_verification(store, tmp_path, extension):
    row = {"key": "1", "text": "A quiet garden.", "category": "garden", "label": "safe"}
    if extension == "parquet":
        stream = pa.BufferOutputStream()
        pq.write_table(pa.Table.from_pylist([row]), stream)
        data = stream.getvalue().to_pybytes()
    elif extension == "csv":
        data = b"key,text,category,label\n1,A quiet garden.,garden,safe\n"
    else:
        data = json.dumps(row).encode() + b"\n"
    entry = local_entry(tmp_path, data)
    entry = replace(entry, pin=replace(entry.pin, path="stand-in." + extension,
                    id_column="key", category_column="category", label_column="label"),
                    category_holds={"garden": ()})
    item, = store.items(entry)
    assert item["category"] == "garden" and item["label"] == "safe"
    assert row["text"] not in json.dumps(item)
    assert store.verify_categories(entry) == {"verified": True, "expected_count": 1,
        "observed_count": 1, "missing_count": 0, "unexpected_count": 0}
    assert store.holds_for(entry, "garden") == ()
    mismatch = replace(entry, category_holds={"library": ()})
    result = store.verify_categories(mismatch)
    assert not result["verified"] and result["unexpected_count"] == result["missing_count"] == 1
    assert "garden" not in json.dumps(result)
    with pytest.raises(ValueError, match="coverage unresolved"):
        store.holds_for(mismatch, "library")


def test_outputs_partition_by_run_variant_dataset_and_item(store):
    for run, variant, dataset in [("r1", "base", "d1"), ("r1", "candidate", "d1"),
                                  ("r1", "base", "d2"), ("r2", "base", "d1")]:
        store.write_output(run, variant, dataset, "1", "Hello " + variant,
                           scores={"pass": int(variant == "candidate")}, hazard="other")
    assert len(list(store.root.glob("output-*.json"))) == 4
    assert store.aggregates(run_id="r1")["count"] == 3
    assert store.aggregates(run_id="r1", variant="base")["count"] == 2
    assert store.aggregates(run_id="r1", dataset="d1")["count"] == 2
    result = store.aggregates(run_id="r1", variant="candidate", dataset="d1")
    assert result["count"] == 1 and result["items"][0]["scores"] == {"pass": 1}
    assert "Hello" not in json.dumps(result)


@pytest.mark.parametrize("source,authorized", [("hf://owner/data", True),
    ("https://example.test/file", False), ("http://huggingface.co/file", False)])
def test_download_url_and_token(store, tmp_path, monkeypatch, source, authorized):
    entry = local_entry(tmp_path)
    entry = replace(entry, source=source, pin=replace(entry.pin, revision="a" * 40,
                                                    path="data/test file.jsonl"))
    monkeypatch.setenv("HF_TOKEN", "benign-token")
    def open_stub(request, *, timeout):
        expected = ("https://huggingface.co/datasets/owner/data/resolve/" + "a" * 40
                    + "/data/test%20file.jsonl") if source.startswith("hf://") else source
        assert request.full_url == expected and timeout == 60
        assert request.get_header("Authorization") == ("Bearer benign-token" if authorized else None)
        return BytesIO(b"A benign stand-in file.")
    monkeypatch.setattr("tenet.eval.sealed.urlopen", open_stub)
    store.fetch(entry)


@pytest.mark.parametrize("target,keep", [("https://huggingface.co/other", True),
    ("https://cdn.test/file", False), ("http://huggingface.co/file", False)])
def test_redirect_authorization(target, keep):
    request = Request("https://huggingface.co/file", headers={"Authorization": "Bearer benign"})
    redirected = _OriginRedirect().redirect_request(request, None, 302, "Found", {}, target)
    assert redirected.get_header("Authorization") == ("Bearer benign" if keep else None)


def test_reveal_audit_nested_and_exception_scopes(store):
    item = store.put_item("benign-id", "A warm welcome.")
    with store.unsealed(purpose="outer"):
        item.reveal()
        with pytest.raises(RuntimeError), store.unsealed(purpose="inner"):
            item.reveal()
            raise RuntimeError("benign failure")
        item.reveal()
    path = store.root / "audit.jsonl"
    audit = [json.loads(line) for line in path.read_text().splitlines()]
    assert [r["purpose"] for r in audit] == ["inner", "outer"]
    assert all(r["ids"] == ["benign-id"] and r["timestamp"] for r in audit)
    assert "warm welcome" not in path.read_text()
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    with pytest.raises(PermissionError):
        item.reveal()
