"""Exercise the public scan flow with tensor-relative reads and no network."""

import json
from hashlib import sha256

import numpy as np
import pytest

from tenet.diff.remote import TensorInfo
from tenet.diff.scan import compare_reports, scan, scan_models, summary

PATTERN = r"layers\.(?P<layer>\d+)\."


class Model:
    def __init__(self, repo, revision, delta=0):
        self.repo, self.sha = repo, revision
        self.files = {"a": sha256(repo.encode()).hexdigest(), "b": "b" * 64, "c": None}
        x = np.arange(48, dtype="<f4").reshape(12, 4)
        self.weights = {
            f"layers.{i}.{name}.weight": x + shift
            for i in (0, 1, 2, 10)
            for name, shift in [("out", delta), ("other", 0)]
        }

    def names(self):
        return self.weights.keys()

    def info(self, name):
        x = self.weights[name]
        return TensorInfo("a", x.shape, "F32", 0, x.nbytes)

    def read(self, name, offset, length):
        return self.weights[name].tobytes()[offset : offset + length]


def test_pinned_scan_and_comparison(monkeypatch):
    monkeypatch.setattr("tenet.diff.scan.RemoteModel", Model)
    base = Model("base", "a" * 40)
    target = Model("one", "b" * 40, 1)
    opts = dict(pattern=PATTERN, layers=2, rows=3)
    stock = scan("base", "copy", base_revision=base.sha, target_revision=target.sha, **opts)
    assert stock["target_sha"] == target.sha
    assert summary(stock)["changed"] == 0
    a = json.loads(json.dumps(scan_models(base, target, **opts)))
    assert set(a["tensors"]) == {n for n in base.names() if n.split(".")[1] in {"0", "10"}}
    assert a["matching_shards"] == 1
    assert summary(a)["entries"] == 4 * 3 * 4
    assert summary(a)["changed"] == 2
    assert compare_reports(a, stock)["median_cosine"] is None
    assert compare_reports(a, a)["identical_changed"] == 2
    b = scan_models(base, Model("two", "c" * 40, -2), **opts)
    result = compare_reports(a, b)
    assert result["nonzero_pairs"] == 2
    assert result["median_cosine"] == pytest.approx(-1)
    assert result["identical_changed"] == 0


def test_full_rows_and_mismatches():
    base, target = Model("base", "a" * 40), Model("one", "b" * 40, 1)
    del target.weights["layers.0.out.weight"]
    target.weights["layers.0.other.weight"] = np.zeros((5, 6), dtype="<f4")
    a = scan_models(base, target, pattern=PATTERN, layers=0, rows=0)
    assert len(a["skipped"]) == 2
    assert summary(a)["entries"] == 6 * 48
    with pytest.raises(ValueError, match="pinned base"):
        compare_reports(a, dict(a, base_sha="c" * 40))
    with pytest.raises(ValueError, match="common tensors"):
        compare_reports(a, dict(a, tensors={}))
    with pytest.raises(ValueError, match="incompatible"):
        compare_reports(a, scan_models(base, target, pattern=PATTERN, rows=2))
    for bad in (r"layers\.0\.", "missing", "["):
        with pytest.raises(ValueError):
            scan_models(base, target, pattern=bad)
