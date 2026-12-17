"""Synthetic, benign inputs only; no models or datasets are loaded."""

import json
from dataclasses import replace

import numpy as np
import pytest
import torch

from tenet.extract.metrics import (
    Provenance,
    direction_norms,
    layer_cosine_matrix,
    layer_report,
    linear_probe,
    projection_auroc,
    reference_cosines,
)


@pytest.fixture(autouse=True)
def small_cpu_workload():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


def planted(n=160):
    rng = np.random.default_rng(47)
    pos = rng.normal(size=(n, 4, 6))
    neg = rng.normal(size=(n, 4, 6))
    pos[:, [1, 3], 0] += 4
    neg[:, [1, 3], 0] -= 4
    directions = np.zeros((4, 6))
    directions[:, 0] = 1
    return pos, neg, directions


def provenance(n=160):
    return Provenance("synthetic-planted", "last", "resid_post", "zero-based", [0, 1, 2, 3], n, n, "independent")


def test_exact_auc_ties_sign_and_constant():
    pos = np.array([3, 2, 1]).reshape(3, 1, 1)
    neg = np.array([2, 1, 0]).reshape(3, 1, 1)
    assert projection_auroc(pos, neg, np.ones((1, 1))).item() == pytest.approx(7 / 9)
    assert projection_auroc(pos, neg, -np.ones((1, 1))).item() == pytest.approx(2 / 9)
    assert projection_auroc(pos, neg, np.zeros((1, 1))).item() == 0.5


def test_planted_and_unplanted_layers():
    pos, neg, directions = planted()
    auc = projection_auroc(pos, neg, directions)
    assert torch.all(auc[[1, 3]] > 0.99)
    assert torch.all((auc[[0, 2]] - 0.5).abs() < 0.08)
    probe = linear_probe(pos, neg, directions, seed=8)
    assert torch.all(probe.accuracy[[1, 3]] > 0.98)
    assert torch.all((probe.accuracy[[0, 2]] - 0.5).abs() < 0.16)
    assert torch.all(probe.direction_cosine[[1, 3]] > 0.9)
    assert not set(probe.train_indices.tolist()) & set(probe.test_indices.tolist())
    assert len(probe.train_indices) + len(probe.test_indices) == 320


def test_probe_preprocessing_uses_training_only():
    pos, neg, directions = planted(30)
    first = linear_probe(pos, neg, directions, seed=9)
    x = np.concatenate((pos, neg))
    x[first.test_indices] += 1000
    second = linear_probe(x[:30], x[30:], directions, seed=9)
    torch.testing.assert_close(first.weights, second.weights)
    torch.testing.assert_close(first.train_indices, second.train_indices)


def test_geometry_multi_direction_and_references():
    pos, neg, directions = planted(20)
    directions = np.stack((directions, -directions), axis=1)
    matrix = layer_cosine_matrix(directions)
    assert matrix.shape == (2, 4, 4)
    torch.testing.assert_close(matrix, matrix.transpose(-1, -2))
    torch.testing.assert_close(matrix.diagonal(dim1=-2, dim2=-1), torch.ones(2, 4).double())
    refs = {"positive": directions[0, 0], "negative": directions[:, 1]}
    cosine = reference_cosines(directions, refs)
    assert cosine.shape == (4, 2, 2)
    torch.testing.assert_close(cosine[:, 0, 0], torch.ones(4).double())
    torch.testing.assert_close(cosine[:, 0, 1], -torch.ones(4).double())
    norms = direction_norms(pos, neg, directions * 2)
    torch.testing.assert_close(norms["norm"], torch.full((4, 2), 2.0).double())
    expected = torch.quantile(torch.tensor(np.concatenate((pos, neg))).norm(dim=-1), 0.5, dim=0)
    torch.testing.assert_close(norms["relative_norm"], 2 / expected[:, None].expand(4, 2))
    assert reference_cosines(directions, {}).shape == (4, 2, 0)
    assert projection_auroc(pos, neg, directions).shape == (4, 2)
    assert linear_probe(pos, neg, directions).direction_cosine.shape == (4, 2)


def test_report_nulls_significance_serialization_and_seed():
    pos, neg, directions = planted(60)
    kwargs = dict(provenance=provenance(60), seed=123, n_random=32, n_permutations=23,
                  references={"axis": directions[0]})
    state = torch.random.get_rng_state().clone()
    report = layer_report(pos, neg, directions, **kwargs)
    torch.testing.assert_close(state, torch.random.get_rng_state())
    repeat = layer_report(pos, neg, directions, **kwargs)
    assert report.to_json() == repeat.to_json()
    decoded = json.loads(report.to_json())
    assert decoded["provenance"]["n_pos"] == 60
    assert decoded["provenance"]["layer_indices"] == [0, 1, 2, 3]
    assert decoded["reference_names"] == ["axis"]
    assert isinstance(decoded["metrics"]["auroc"], list)
    for kind in report.nulls.values():
        assert set(kind) == set(report.metrics)
        for metric in kind.values():
            if metric["applicable"]:
                assert torch.all(metric["low"] <= metric["high"])
            else:
                assert set(metric) == {"applicable", "reason"}
    shuffled = report.nulls["shuffled_labels"]
    assert torch.all((shuffled["auroc"]["mean"] - 0.5).abs() < 0.06)
    assert torch.all((shuffled["probe_accuracy"]["mean"] - 0.5).abs() < 0.1)
    assert torch.all(shuffled["auroc"]["p_value"][[1, 3]] <= 0.05)
    assert torch.all(shuffled["probe_accuracy"]["p_value"][[1, 3]] <= 0.05)
    for name in ("norm", "relative_norm", "median_residual_norm",
                 "layer_cosine", "reference_cosine"):
        assert shuffled[name] == {"applicable": False, "reason": "label-invariant"}
    random = report.nulls["random_direction"]
    assert torch.all((random["auroc"]["mean"] - 0.5).abs() < 0.2)
    torch.testing.assert_close(random["norm"]["mean"], torch.ones(4).double())
    for name in ("probe_accuracy", "median_residual_norm"):
        assert random[name] == {"applicable": False, "reason": "direction-invariant"}
    changed = layer_report(pos, neg, directions, **{**kwargs, "seed": 124})
    assert not torch.equal(changed.nulls["random_direction"]["auroc"]["mean"],
                           random["auroc"]["mean"])


def test_report_multi_direction_shapes():
    pos, neg, directions = planted(12)
    report = layer_report(pos, neg, np.stack((directions, -directions), 1),
                          provenance=provenance(12), n_random=2, n_permutations=2)
    assert report.metrics["auroc"].shape == (4, 2)
    assert report.metrics["layer_cosine"].shape == (2, 4, 4)
    assert report.nulls["shuffled_labels"]["auroc"]["p_value"].shape == (4, 2)
    assert json.loads(report.to_json())["metrics"]["reference_cosine"] == [
        [[], []], [[], []], [[], []], [[], []]
    ]


def test_null_centers_on_uninformative_data():
    rng = np.random.default_rng(8)
    pos, neg = rng.normal(size=(2, 100, 4, 6))
    directions = rng.normal(size=(4, 6))
    report = layer_report(pos, neg, directions, provenance=provenance(100),
                          n_random=24, n_permutations=20, seed=7)
    for null in report.nulls.values():
        assert torch.all((null["auroc"]["mean"] - 0.5).abs() < 0.08)
        if null["probe_accuracy"]["applicable"]:
            assert torch.all((null["probe_accuracy"]["mean"] - 0.5).abs() < 0.12)


def test_zero_vectors_and_zero_residuals():
    assert torch.equal(layer_cosine_matrix(np.zeros((2, 3))), torch.zeros(2, 2).double())
    with pytest.raises(ValueError, match="zero median"):
        direction_norms(np.zeros((2, 1, 3)), np.zeros((2, 1, 3)), np.ones((1, 3)))


@pytest.mark.parametrize("change", ["nan", "shape", "empty", "dimensions"])
def test_invalid_inputs(change):
    pos, neg, directions = planted(4)
    if change == "nan":
        pos[0, 0, 0] = np.nan
    elif change == "shape":
        neg = neg[:, :2]
    elif change == "empty":
        pos = pos[:0]
    else:
        directions = directions[:, :2]
    with pytest.raises(ValueError):
        projection_auroc(pos, neg, directions)


def test_invalid_probe_options_and_provenance():
    pos, neg, directions = planted(4)
    for options in ({"l2": 0}, {"test_fraction": 1}, {"max_iter": 0}):
        with pytest.raises(ValueError):
            linear_probe(pos, neg, directions, **options)
    with pytest.raises(ValueError, match="two samples"):
        linear_probe(pos[:1], neg, directions)
    with pytest.raises(ValueError, match="counts"):
        layer_report(pos, neg, directions, provenance=provenance(5))
    with pytest.raises(ValueError, match="positive"):
        layer_report(pos, neg, directions, provenance=provenance(4), n_random=0)
    with pytest.raises(ValueError, match="references"):
        reference_cosines(directions, {"bad": np.ones(2)})
    with pytest.raises(ValueError, match="unique"):
        Provenance("a", "b", "c", "d", [0, 0, 1, 2], 4, 4, "independent").validate(4, 4, 4)


def test_auc_matches_pairwise_definition_with_unequal_counts_and_ties():
    rng = np.random.default_rng(3)
    pos = rng.integers(-2, 3, size=(7, 3, 2))
    neg = rng.integers(-2, 3, size=(11, 3, 2))
    directions = np.array([[1, 0], [0, -1], [1, 1]])
    p = np.einsum("nld,ld->nl", pos, directions)
    n = np.einsum("nld,ld->nl", neg, directions)
    differences = p[:, None] - n[None]
    expected = ((differences > 0) + 0.5 * (differences == 0)).mean(axis=(0, 1))
    np.testing.assert_allclose(projection_auroc(pos, neg, directions).numpy(), expected)


def test_same_sample_noise_directions_withhold_inferential_p_values():
    generator = torch.Generator().manual_seed(41)
    pos, neg = torch.randn(2, 64, 2, 256, generator=generator).double()
    directions = pos.mean(0) - neg.mean(0)
    prov = Provenance("synthetic-noise", "last", "resid_post", "zero-based",
                      [0, 1], 64, 64, "same_samples")
    report = layer_report(pos, neg, directions, provenance=prov,
                          n_random=2, n_permutations=19)
    assert torch.all(report.metrics["auroc"] > 0.9)
    decoded = json.loads(report.to_json())
    assert decoded["provenance"]["directions_source"] == "same_samples"
    for name in ("auroc", "probe_cosine"):
        entry = decoded["nulls"]["shuffled_labels"][name]
        assert entry["p_value"] is None
        assert entry["inferential"] is False
        assert "not inferential" in entry["reason"]
    assert decoded["nulls"]["shuffled_labels"]["probe_accuracy"]["inferential"] is True


def test_permutations_do_not_depend_on_random_direction_draw_count():
    pos, neg, directions = planted(12)
    kwargs = dict(provenance=provenance(12), seed=5, n_permutations=3)
    first = layer_report(pos, neg, directions, n_random=2, **kwargs)
    second = layer_report(pos, neg, directions, n_random=7, **kwargs)
    assert first.to_dict()["nulls"]["shuffled_labels"] == second.to_dict()["nulls"]["shuffled_labels"]


def test_probe_fit_is_independent_of_other_layers():
    pos, neg, directions = planted(30)
    joint = linear_probe(pos, neg, directions, max_iter=7)
    for layer in range(4):
        alone = linear_probe(pos[:, layer:layer + 1], neg[:, layer:layer + 1],
                             directions[layer:layer + 1], max_iter=7)
        torch.testing.assert_close(joint.weights[layer], alone.weights[0], rtol=0, atol=0)
        torch.testing.assert_close(joint.accuracy[layer], alone.accuracy[0], rtol=0, atol=0)
        torch.testing.assert_close(joint.direction_cosine[layer], alone.direction_cosine[0],
                                   rtol=0, atol=0)


def test_ordered_signed_component_contract():
    directions = torch.tensor([[[1., 0.], [0., 1.]], [[0., -1.], [-1., 0.]]])
    # The same subspace, with different component order/sign, is not a cosine of one.
    matrix = layer_cosine_matrix(directions)
    torch.testing.assert_close(matrix[:, 0, 1], torch.zeros(2).double())
    aligned = directions[1:].flip(1).neg()
    torch.testing.assert_close(layer_cosine_matrix(torch.cat((directions[:1], aligned))),
                               torch.ones(2, 2, 2).double())
    pos, neg, axis = planted(12)
    auc = projection_auroc(pos, neg, np.stack((axis, -axis), 1))
    torch.testing.assert_close(auc[:, 1], 1 - auc[:, 0])


def test_random_auc_band_matches_draw_quantiles_and_excludes_planted_signal():
    generator = torch.Generator().manual_seed(47)
    pos, neg = torch.randn(2, 64, 1, 64, generator=generator).double()
    pos[:, :, 0] += 4
    neg[:, :, 0] -= 4
    directions = torch.zeros(1, 64).double()
    directions[:, 0] = 1
    prov = Provenance("synthetic-planted", "last", "resid_post", "zero-based",
                      [0], 64, 64, "independent")
    report = layer_report(pos, neg, directions, provenance=prov, seed=17,
                          n_random=256, n_permutations=2)
    generator = torch.Generator().manual_seed(17)
    draws = torch.stack([
        projection_auroc(pos, neg, torch.nn.functional.normalize(
            torch.randn(1, 64, dtype=torch.float64, generator=generator), dim=-1))
        for _ in range(256)
    ])
    null = report.nulls["random_direction"]["auroc"]
    torch.testing.assert_close(null["mean"], draws.mean(0))
    torch.testing.assert_close(null["low"], torch.quantile(draws, 0.025, dim=0))
    torch.testing.assert_close(null["high"], torch.quantile(draws, 0.975, dim=0))
    assert torch.all((null["mean"] - 0.5).abs() < 0.05)
    assert torch.all(report.metrics["auroc"] > null["high"])


def test_provenance_integral_indices_and_direction_source():
    pos, neg, directions = planted(4)
    prov = replace(provenance(4), layer_indices=[np.int64(i) for i in range(4)])
    report = layer_report(pos, neg, directions, provenance=prov, n_random=1, n_permutations=1)
    assert json.loads(report.to_json())["provenance"]["layer_indices"] == [0, 1, 2, 3]
    for indices in ([False, 1, 2, 3], [0., 1, 2, 3]):
        with pytest.raises(ValueError, match="integer"):
            replace(prov, layer_indices=indices).validate(4, 4, 4)
    with pytest.raises(ValueError, match="directions_source"):
        replace(prov, directions_source="unknown").validate(4, 4, 4)
    with pytest.raises(TypeError, match="directions_source"):
        Provenance("a", "b", "c", "d", [0], 4, 4)
