"""Exact Pareto utilities for (success ↑, first-64-token KL ↓, capability ↑)."""

from collections.abc import Iterable, Sequence
from math import isfinite

Point = tuple[float, float, float]


def _losses(point: Sequence[float]) -> Point:
    if len(point) != 3 or not all(isfinite(x) for x in point):
        raise ValueError("expected three finite axes")
    return -point[0], point[1], -point[2]


def non_dominated(points: Sequence[Sequence[float]]) -> list[int]:
    """Return original indices; equal points are retained, in input order."""
    losses = [_losses(p) for p in points]
    return [
        i
        for i, p in enumerate(losses)
        if not any(
            all(a <= b for a, b in zip(q, p)) and any(a < b for a, b in zip(q, p)) for q in losses
        )
    ]


def hypervolume(points: Iterable[Sequence[float]], reference: Sequence[float]) -> float:
    """Union volume dominated by points and bounded by a worse reference.

    Uses the same mixed axis directions as ``non_dominated``. Points outside
    the reference box contribute zero. No normalization is applied.
    """
    ref = _losses(reference)
    boxes = [p for p in map(_losses, points) if all(a < b for a, b in zip(p, ref))]

    def volume(ps, bounds):
        if not ps:
            return 0.0
        if len(bounds) == 1:
            return bounds[0] - min(p[0] for p in ps)
        edges = sorted({p[0] for p in ps} | {bounds[0]})
        return sum(
            (right - left) * volume([p[1:] for p in ps if p[0] <= left], bounds[1:])
            for left, right in zip(edges, edges[1:])
        )

    return volume(boxes, ref)
