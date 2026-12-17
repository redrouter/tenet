"""Streaming comparisons of corresponding matrix entries in two checkpoints."""

from collections.abc import Iterable
from hashlib import sha256
from math import sqrt

import numpy as np


def fingerprint(
    chunks: Iterable[tuple[int, np.ndarray, np.ndarray]],
    shape: tuple[int, int],
    *,
    seed: int = 0,
    buckets: int = 1024,
) -> dict:
    """Summarize (first row, base, target) blocks in ascending row order.

    Hashes cover the sampled decoded values in little-endian float64, row-major.
    CountSketch assigns one random bucket and sign per *observed* coordinate.
    Comparison therefore requires identical row selections. Storage scales with
    the largest input block plus the number of buckets and a bounded SVD buffer.
    k95 counts directions covering 95% of the observed squared Frobenius norm.
    Skip SVD above 256 observed rows or 2**21 entries.
    """
    rows, cols = shape
    if rows <= 0 or cols <= 0 or buckets <= 0:
        raise ValueError("matrix dimensions and bucket count must be positive")
    rng = np.random.PCG64(seed)
    sketch = np.zeros(buckets)
    indices, original, edited, diff = (sha256() for _ in range(4))
    small: list[np.ndarray] = []
    stop = count = changed = 0
    base_sq = delta_sq = 0.0
    for start, base, target in chunks:
        x = np.asarray(base, dtype="<f8", order="C")
        y = np.asarray(target, dtype="<f8", order="C")
        if x.ndim != 2 or x.shape != y.shape or x.shape[1] != cols or not len(x):
            raise ValueError("expected matching nonempty row blocks of the declared width")
        if not isinstance(start, (int, np.integer)) or start < stop or start + len(x) > rows:
            raise ValueError("row blocks must be ordered, disjoint and in bounds")
        stop = int(start) + len(x)
        count += len(x)
        indices.update(np.arange(start, stop, dtype="<i8"))
        original.update(x)
        edited.update(y)
        delta = np.subtract(y, x, dtype="<f8")
        if not np.isfinite(delta).all():
            raise ValueError("non-finite weight or delta")
        # Keep a bounded copy only while an exact SVD of all sampled rows is cheap.
        if count <= 256 and count * cols <= 2**21:
            small.append(delta)
        else:
            small.clear()
        diff.update(delta)
        changed += int(np.count_nonzero(delta))
        base_sq += float(np.einsum("ij,ij->", x, x))
        delta_sq += float(np.einsum("ij,ij->", delta, delta))
        # PCG64 consumes one word per entry regardless of how rows are chunked.
        bits = rng.random_raw(delta.size)
        signs = bits >> 63
        slots = ((bits & 0x7FFFFFFFFFFFFFFF) % buckets).astype(np.intp)
        signed = delta.ravel() * (1.0 - 2.0 * signs)
        sketch += np.bincount(slots, weights=signed, minlength=buckets)
    if not count:
        raise ValueError("no rows observed")
    if not np.isfinite([base_sq, delta_sq]).all():
        raise ValueError("weight or delta norm overflow")
    k95 = top1 = None
    if delta_sq == 0:
        k95 = 0
    elif small:
        energy = np.linalg.svd(np.concatenate(small), compute_uv=False) ** 2
        cumulative = np.cumsum(energy)
        k95 = int(np.searchsorted(cumulative, 0.95 * cumulative[-1])) + 1
        top1 = float(energy[0] / cumulative[-1])
    return {
        "k95": k95,
        "top1_energy": top1,
        "rows": rows,
        "cols": cols,
        "rows_read": count,
        "coverage": count / rows,
        "changed": changed,
        "delta_norm": sqrt(delta_sq),
        "relative_norm": sqrt(delta_sq) / sqrt(base_sq) if base_sq else None,
        "base_sha256": original.hexdigest(),
        "target_sha256": edited.hexdigest(),
        "delta_sha256": diff.hexdigest(),
        "rows_sha256": indices.hexdigest(),
        "seed": seed,
        "sketch": sketch.tolist(),
    }


def compare(a: dict, b: dict) -> dict:
    """Estimate signed delta cosine. Exact equality covers observed values only."""
    for key in ("rows", "cols", "rows_sha256", "base_sha256", "seed"):
        if a[key] != b[key]:
            raise ValueError(f"incompatible fingerprints: {key}")
    left, right = (np.asarray(item["sketch"], dtype=float) for item in (a, b))
    if left.ndim != 1 or not left.size or left.shape != right.shape:
        raise ValueError("incompatible sketch lengths")
    if not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError("non-finite sketch")
    scale = np.linalg.norm(left) * np.linalg.norm(right)
    return {
        "cosine": float(np.clip(left @ right / scale, -1, 1)) if scale else None,
        "norm_ratio": b["delta_norm"] / a["delta_norm"] if a["delta_norm"] else None,
        "same_delta": a["delta_sha256"] == b["delta_sha256"],
    }
