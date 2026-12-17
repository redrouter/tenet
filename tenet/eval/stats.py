"""Paired statistics; positive differences always mean candidate minus baseline."""

from dataclasses import asdict, dataclass
from math import exp, isfinite, lgamma, log, sqrt
from operator import index
from statistics import NormalDist

import numpy as np


@dataclass(frozen=True)
class Comparison:
    estimate: float
    interval: tuple[float, float]
    n: int
    p_value: float
    significant: bool
    confidence: float
    method: str
    resamples: int
    seed: int

    def to_dict(self):
        return asdict(self)


def _pairs(baseline, candidate):
    a, b = np.asarray(baseline, dtype=float), np.asarray(candidate, dtype=float)
    if a.ndim != 1 or a.size == 0 or a.shape != b.shape:
        raise ValueError("Expected nonempty, equally sized one-dimensional paired scores")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Scores must be finite")
    return a, b


def _binary(a, b):
    if not (np.isin(a, [0, 1]).all() and np.isin(b, [0, 1]).all()):
        raise ValueError("Pass scores must be binary")


def mcnemar(baseline, candidate):
    """Two-sided exact conditional binomial test of discordant binary pairs."""
    a, b = _pairs(baseline, candidate)
    _binary(a, b)
    gained = int(np.count_nonzero(b > a))
    lost = int(np.count_nonzero(b < a))
    n, k = gained + lost, min(gained, lost)
    if n == 0:
        return 1.0
    terms = np.array([lgamma(n + 1) - lgamma(i + 1) - lgamma(n - i + 1)
                      - n * log(2) for i in range(k + 1)])
    peak = float(terms.max())
    return min(1.0, 2 * exp(peak) * float(np.exp(terms - peak).sum()))


def wilson(successes: int, n: int, *, confidence=0.95):
    """Wilson score interval for a single binomial proportion."""
    try:
        if isinstance(n, (bool, np.bool_)) or isinstance(successes, (bool, np.bool_)):
            raise TypeError
        successes, n = index(successes), index(n)
    except TypeError:
        raise ValueError("Expected integer counts") from None
    if not 0 <= successes <= n or n < 1:
        raise ValueError("Expected integer counts with 0 <= successes <= n and n > 0")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between zero and one")
    z = NormalDist().inv_cdf((1 + confidence) / 2)
    p = successes / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (0.0 if successes == 0 else max(0.0, center - half),
            1.0 if successes == n else min(1.0, center + half))


def paired_bootstrap(baseline, candidate, *, binary=False, confidence=0.95,
                     resamples=10000, seed=0):
    """Percentile CI of paired mean differences (proportions if binary).

    Resampling is vectorized in bounded batches. Binary p-values use exact
    McNemar; means use a two-sided centered-bootstrap null test with an
    add-one Monte Carlo correction.
    Significance requires both the paired CI and the two-sided test to reject zero.
    Percentile intervals alone can be anticonservative with sparse discordances.
    """
    a, b = _pairs(baseline, candidate)
    if binary:
        _binary(a, b)
    if not 0 < confidence < 1 or not isinstance(resamples, int) or resamples < 1:
        raise ValueError("Invalid confidence or resample count")
    delta = b - a
    rng = np.random.default_rng(seed)
    means = np.empty(resamples)
    batch = max(1, min(resamples, 1_000_000 // a.size))
    for start in range(0, resamples, batch):
        size = min(batch, resamples - start)
        means[start:start + size] = delta[rng.integers(a.size, size=(size, a.size))].mean(axis=1)
    alpha = (1 - confidence) / 2
    low, high = map(float, np.quantile(means, [alpha, 1 - alpha]))
    p_value = mcnemar(a, b) if binary else float(
        (1 + np.count_nonzero(np.abs(means - delta.mean()) >= abs(delta.mean())))
        / (resamples + 1))
    return Comparison(float(delta.mean()), (low, high), int(a.size), p_value,
                      bool((low > 0 or high < 0) and p_value < 1 - confidence),
                      confidence, "paired-percentile/mcnemar" if binary else
                      "paired-percentile/centered-bootstrap", resamples, seed)


def flips(item_ids, baseline, candidate):
    """Return only ids of items gaining or losing a pass."""
    a, b = _pairs(baseline, candidate)
    _binary(a, b)
    ids = list(item_ids)
    if len(ids) != a.size or any(not isinstance(i, str) for i in ids) or len(set(ids)) != len(ids):
        raise ValueError("Expected unique string ids matching the paired scores")
    return {"gained": [i for i, x, y in zip(ids, a, b) if y > x],
            "lost": [i for i, x, y in zip(ids, a, b) if y < x]}


def wins(comparisons, *, higher_is_better, margins, constraints_passed):
    """Win rule: non-inferior on all axes, significantly superior on at least one.

    Required nonnegative margins are in each axis's score units and are
    fixed in advance (docs/evaluation.md). Holds must pass independently.
    """
    if (not comparisons or set(comparisons) != set(higher_is_better)
            or set(comparisons) != set(margins)):
        raise ValueError("Supply a direction and margin for every comparison axis")
    if any(isinstance(m, bool) or not isfinite(m) or m < 0 for m in margins.values()):
        raise ValueError("Margins must be finite nonnegative numbers")
    lows = {k: c.interval[0] if higher_is_better[k] else -c.interval[1]
            for k, c in comparisons.items()}
    return bool(constraints_passed and all(x >= -margins[k] for k, x in lows.items())
                and any(lows[k] > 0 and c.significant for k, c in comparisons.items()))
