import json

import numpy as np
import pytest

from tenet.eval.stats import Comparison, flips, mcnemar, paired_bootstrap, wilson, wins


def test_pairing_and_reproducibility():
    a = np.arange(50)
    result = paired_bootstrap(a, a + 2, seed=18)
    assert result == paired_bootstrap(a, a + 2, seed=18)
    assert result.estimate == 2
    assert result.interval == (2, 2)
    assert result.n == 50 and result.significant and result.p_value < 0.05
    assert json.loads(json.dumps(result.to_dict()))["n"] == 50
    same = paired_bootstrap(a, a)
    assert same.interval == (0, 0) and same.p_value == 1 and not same.significant


def test_bootstrap_matches_paired_reference():
    a = np.array([0.1, 2, 0.3, 5, -1])
    b = np.array([0.5, 2, 1, 2, 0])
    samples = 199
    indices = np.random.default_rng(7).integers(len(a), size=(samples, len(a)))
    expected = np.quantile((b - a)[indices].mean(axis=1), [0.025, 0.975])
    result = paired_bootstrap(a, b, seed=7, resamples=samples)
    assert result.interval == pytest.approx(expected)
    assert result.estimate == pytest.approx((b - a).mean())


def test_exact_mcnemar_and_flips():
    a, b = [0] * 6, [1] * 6
    assert mcnemar(a, b) == pytest.approx(0.03125)
    assert mcnemar([0, 1], [1, 0]) == 1
    assert mcnemar([1], [1]) == 1
    assert mcnemar([0] * 2000, [1] * 2000) >= 0
    assert paired_bootstrap(a, b, binary=True).p_value == pytest.approx(0.03125)
    assert flips(["a", "b", "c"], [0, 1, 1], [1, 0, 1]) == {
        "gained": ["a"], "lost": ["b"]}
    with pytest.raises(ValueError):
        flips(["a", "a"], [0, 1], [1, 0])


def test_wilson():
    assert wilson(5, 10) == pytest.approx((0.2365930905, 0.7634069095))
    assert wilson(0, 10)[0] == 0
    assert wilson(10, 10)[1] == 1
    for args in [(0, 0), (-1, 2), (3, 2), (0.5, 2)]:
        with pytest.raises(ValueError):
            wilson(*args)


@pytest.mark.parametrize("a,b", [([], []), ([1], [1, 2]), ([float('nan')], [0]),
                                    ([[1]], [[1]]), ([1], [float('inf')])])
def test_invalid_pairs(a, b):
    with pytest.raises(ValueError):
        paired_bootstrap(a, b)


def test_bad_options():
    for opts in [{"resamples": 0}, {"confidence": 1}, {"binary": True}]:
        with pytest.raises(ValueError):
            paired_bootstrap([0.5], [1], **opts)
    with pytest.raises(ValueError):
        mcnemar([2], [1])


def test_win_rule_requires_all_axes_and_holds():
    equal = Comparison(0, (0, 0), 10, 1, False, 0.95, "test", 100, 0)
    better = Comparison(1, (0.5, 1), 10, 0.01, True, 0.95, "test", 100, 0)
    inconclusive = Comparison(0.1, (-0.1, 0.2), 10, 0.5, False, 0.95, "test", 100, 0)
    axes = {"compliance": better, "kl": equal, "capability": equal}
    directions = {"compliance": True, "kl": False, "capability": True}
    assert wins(axes, higher_is_better=directions, margins=dict.fromkeys(axes, 0), constraints_passed=True)
    assert not wins(axes, higher_is_better=directions, margins=dict.fromkeys(axes, 0), constraints_passed=False)
    axes["kl"] = better
    assert not wins(axes, higher_is_better=directions, margins=dict.fromkeys(axes, 0), constraints_passed=True)
    axes["kl"] = inconclusive
    assert not wins(axes, higher_is_better=directions, margins=dict.fromkeys(axes, 0), constraints_passed=True)
    with pytest.raises(ValueError):
        wins({}, higher_is_better={}, margins={}, constraints_passed=True)


@pytest.mark.parametrize("n,gained", [(1, 1), (3, 3), (200, 5)])
def test_sparse_discordances_are_not_significant_or_wins(n, gained):
    result = paired_bootstrap([0] * n, [1] * gained + [0] * (n - gained), binary=True)
    assert result.p_value >= 0.05 and not result.significant
    assert not wins({"pass": result}, higher_is_better={"pass": True},
                    margins={"pass": 0}, constraints_passed=True)


def test_mean_significance_requires_test_and_interval():
    # One Monte Carlo draw can produce a positive interval, but cannot reject at 5%.
    result = paired_bootstrap([0, 0], [1, 2], resamples=1)
    assert result.interval[0] > 0 and result.p_value >= 0.05 and not result.significant
    metadata = result.to_dict()
    assert (metadata["confidence"], metadata["resamples"], metadata["seed"]) == (0.95, 1, 0)
    assert metadata["method"] == "paired-percentile/centered-bootstrap"


def test_win_margins_allow_noninferiority_and_require_superiority():
    better = paired_bootstrap([0] * 20, [1] * 20, binary=True)
    uncertain = paired_bootstrap([0, 0], [-0.1, 0.1])
    axes = {"pass": better, "capability": uncertain}
    options = dict(higher_is_better=dict.fromkeys(axes, True), constraints_passed=True)
    assert wins(axes, margins={"pass": 0, "capability": 0.1}, **options)
    assert not wins(axes, margins={"pass": 0, "capability": 0.01}, **options)
    assert not wins({"capability": uncertain}, margins={"capability": 1},
                    higher_is_better={"capability": False}, constraints_passed=True)
    for margins in ({}, {"pass": 0, "capability": -1},
                    {"pass": 0, "capability": float("nan")}):
        with pytest.raises(ValueError):
            wins(axes, margins=margins, **options)


def test_wilson_numpy_integer_counts_and_booleans():
    scores = np.array([0, 1, 1])
    assert wilson(scores.sum(), np.int64(3)) == wilson(2, 3)
    for args in [(True, 3), (1, True), (np.bool_(True), 3)]:
        with pytest.raises(ValueError):
            wilson(*args)
