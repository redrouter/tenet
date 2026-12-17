"""Synthetic checks for streaming delta fingerprints."""

import json

import numpy as np
import pytest

from tenet.diff.math import compare, fingerprint


def test_chunk_boundaries_and_magnitude():
    x = np.arange(24, dtype=np.float16).reshape(6, 4)
    y = x + 1
    whole = fingerprint([(0, x, y)], x.shape)
    parts = fingerprint([(0, x[:2], y[:2]), (2, x[2:], y[2:])], x.shape)
    assert json.loads(json.dumps(whole)) == parts
    assert whole["coverage"] == 1 and whole["changed"] == 24
    assert whole["relative_norm"] == pytest.approx(np.sqrt(24) / np.linalg.norm(x.astype(float)))
    assert compare(whole, parts)["same_delta"]
    opposite = fingerprint([(0, x, x - 2)], x.shape)
    result = compare(whole, opposite)
    assert result["cosine"] == pytest.approx(-1)
    assert result["norm_ratio"] == 2
    assert not result["same_delta"]


def test_sampling_cannot_claim_unobserved_changes():
    x = np.zeros((3, 5))
    a = fingerprint([(0, x, x)], (10, 5))
    assert a["coverage"] == 0.3 and a["changed"] == 0
    assert a["relative_norm"] is None
    assert compare(a, a) == {"cosine": None, "norm_ratio": None, "same_delta": True}
    for other in (
        fingerprint([(1, x, x)], (10, 5)),
        fingerprint([(0, x + 1, x)], (10, 5)),
        fingerprint([(0, x, x)], (10, 5), seed=1),
        fingerprint([(0, x, x)], (10, 5), buckets=8),
    ):
        with pytest.raises(ValueError, match="incompatible"):
            compare(a, other)


def test_sketch_approximates_signed_cosine():
    rng = np.random.default_rng(17)
    a, b = rng.standard_normal((2, 80, 128))
    b -= a
    x = np.zeros_like(a)
    left, right = (fingerprint([(0, x, y)], x.shape) for y in (a, b))
    exact = np.sum(a * b) / (np.linalg.norm(a) * np.linalg.norm(b))
    assert compare(left, right)["cosine"] == pytest.approx(exact, abs=0.08)


def test_reject_invalid_rows():
    x = np.ones((2, 4))
    for chunks in (
        [],
        [(1, x, x)],
        [(0, x, x), (0, x, x)],
        [(0, x, x.T)],
        [(0, x, x * np.inf)],
    ):
        with pytest.raises(ValueError):
            fingerprint(chunks, x.shape)


def test_rank_diagnostics_cover_entire_observed_sample_or_skip():
    x = np.zeros((300, 4))
    a = fingerprint([(0, x[:2], np.eye(2, 4)), (50, x[:2], x[:2])], x.shape)
    assert a["k95"] == 2 and a["top1_energy"] == pytest.approx(0.5)
    b = fingerprint([(0, x[:2], x[:2]), (2, x[2:], x[2:] + 1)], x.shape)
    assert b["k95"] is None and b["top1_energy"] is None
    assert fingerprint([(0, x, x)], x.shape)["k95"] == 0
