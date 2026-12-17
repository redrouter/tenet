"""Synthetic, benign activation geometry only; no model or dataset access."""

import json
import subprocess
import sys

import pytest
import torch

from tenet.extract.directions import (
    DirectionAccumulator,
    DirectionStatistics,
    biprojection,
    centered_pca,
    difference_in_means,
    median_residual_norm,
    multi_direction,
    norm_preserving_ablation,
    obliteratus_default,
    orthonormalize,
    paired_pca,
    project_off,
)


@pytest.fixture
def planted():
    gen = torch.Generator().manual_seed(731)
    axis = torch.randn(2, 256, generator=gen, dtype=torch.float64)
    axis /= axis.norm(dim=-1, keepdim=True)
    neg = torch.randn(512, 2, 256, generator=gen, dtype=torch.float64) * 0.5
    amplitude = 4 + 2 * torch.randn(512, 2, 1, generator=gen, dtype=torch.float64)
    pos = amplitude * axis + torch.randn(512, 2, 256, generator=gen, dtype=torch.float64) * 0.5
    return pos, neg, axis


@pytest.mark.parametrize('estimator', [difference_in_means, paired_pca, centered_pca, multi_direction])
def test_recovers_planted_direction(estimator, planted):
    pos, neg, axis = planted
    result = estimator(pos, neg, layers=(0, 1))
    assert result.vectors.shape == (2, 1, 256)
    # Independent pair noise makes centered difference PCA less precise.
    threshold = 0.95 if estimator is paired_pca else 0.99
    assert ((result.vectors[:, 0] * axis).sum(-1) > threshold).all()
    assert result.method['name']
    assert result.method['n_pos'] == 512
    assert result.scalars['mean_difference_norm'].shape == (2,)
    json.dumps(result.method)  # Provenance can go directly into a manifest.


@pytest.mark.parametrize('estimator', [difference_in_means, paired_pca, centered_pca, multi_direction])
def test_sign_scale_and_statistics_agreement(estimator, planted):
    pos, neg, _ = planted
    full = estimator(pos, neg, layers=(0, 1)).vectors
    stats = DirectionStatistics.from_activations(pos, neg, layers=(0, 1))
    torch.testing.assert_close(estimator(stats).vectors, full)
    torch.testing.assert_close(estimator(5 * pos, 5 * neg, layers=(0, 1)).vectors, full)
    torch.testing.assert_close(estimator(neg, pos, layers=(0, 1)).vectors, -full)


def test_raw_means_unequal_counts_and_means_only_stats(planted):
    pos, neg, _ = planted
    neg = neg[:37]
    stats = DirectionStatistics(pos.mean(0), neg.mean(0), len(pos), len(neg), layers=(0, 1))
    expected = (pos.mean(0) - neg.mean(0)).unsqueeze(1)
    result = difference_in_means(pos, neg, normalize=False, layers=(0, 1))
    torch.testing.assert_close(result.vectors, expected)
    torch.testing.assert_close(difference_in_means(stats, normalize=False).vectors, expected)
    torch.testing.assert_close(difference_in_means(3 * pos, 3 * neg, normalize=False, layers=(0, 1)).vectors, 3 * expected)
    with pytest.raises(ValueError, match='equal counts'):
        paired_pca(stats)


def test_pca_centering_conventions():
    # Difference mean is on axis 0; centered variance is entirely on axis 1.
    pos = torch.tensor([[[8., -1.]], [[8., 1.]]])
    neg = torch.zeros_like(pos)
    torch.testing.assert_close(paired_pca(pos, neg, layers=(0,)).vectors, torch.tensor([[[0., 1.]]]).double())
    torch.testing.assert_close(centered_pca(pos, neg, layers=(0,)).vectors, torch.tensor([[[1., 0.]]]).double())
    # Common translation cancels in both pair-based estimators.
    for estimator in (paired_pca, centered_pca):
        torch.testing.assert_close(estimator(pos + 17, neg + 17, layers=(0,)).vectors, estimator(pos, neg, layers=(0,)).vectors)


def test_biprojection_and_norm_restoration():
    neg = torch.tensor([[[3., 0., 0.]], [[3., 0., 0.]]])
    pos = neg + torch.tensor([[[2., 4., 0.]]])
    result = biprojection(pos, neg, layers=(0,))
    torch.testing.assert_close(result.vectors, torch.tensor([[[0., 1., 0.]]]).double())
    stats = DirectionStatistics.from_activations(pos, neg, layers=(0,))
    torch.testing.assert_close(biprojection(stats).vectors, result.vectors)
    x = torch.tensor([[[3., 4., 2.]], [[0., 0., 0.]]])
    edited = norm_preserving_ablation(x, result.vectors)
    torch.testing.assert_close(edited.norm(dim=-1), x.double().norm(dim=-1))
    assert edited[0, 0, 1] == 0
    torch.testing.assert_close(norm_preserving_ablation(x, -7 * result.vectors), edited)
    with pytest.raises(ValueError, match='undefined'):
        norm_preserving_ablation(torch.tensor([[[0., 1., 0.]]]), result.vectors)
    with pytest.raises(ValueError, match='degenerate'):
        biprojection(neg * 2, neg, layers=(0,))


def test_helpers():
    vectors = torch.tensor([[[1., 1., 0.], [1., 0., 1.]]])
    basis = orthonormalize(vectors)
    torch.testing.assert_close(basis @ basis.transpose(-1, -2), torch.eye(2).double().unsqueeze(0))
    torch.testing.assert_close(vectors.double() @ basis.transpose(-1, -2) @ basis, vectors.double())
    direction = torch.tensor([[1., 2., 3.]])
    torch.testing.assert_close(project_off(direction, torch.zeros_like(direction)), direction.double())
    torch.testing.assert_close(project_off(direction, direction), torch.zeros_like(direction).double())
    x = torch.tensor([[[0., 3.]], [[0., 1.]], [[0., 7.]], [[0., 5.]]])
    torch.testing.assert_close(median_residual_norm(x), torch.tensor([4.]).double())
    with pytest.raises(ValueError, match='rank deficient'):
        orthonormalize(vectors[:, :1].expand(-1, 2, -1))


def test_rank_k_svd_matches_full_matrix(planted):
    pos, neg, _ = planted
    result = multi_direction(pos, neg, k=4, layers=(0, 1))
    _, singular, expected = torch.linalg.svd((pos - neg).movedim(0, 1), full_matrices=False)
    actual = result.vectors
    torch.testing.assert_close(actual @ actual.transpose(-1, -2), torch.eye(4).double().expand(2, -1, -1))
    torch.testing.assert_close(actual.transpose(-1, -2) @ actual,
                               expected[:, :4].transpose(-1, -2) @ expected[:, :4])
    torch.testing.assert_close(result.scalars['leading_rms_singular_value'], singular[:, 0] / len(pos) ** 0.5)
    recipe = obliteratus_default(pos, neg, layers=(0, 1))
    torch.testing.assert_close(recipe.vectors, actual)
    assert recipe.method['downstream_recipe']['regularization'] == 0.3
    assert recipe.method['downstream_recipe']['passes'] == 2
    assert recipe.method['source'] == 'OBLITERATUS advanced preset, written documentation'
    assert not {'passes', 'norm_preserve', 'bias_projection', 'regularization'} & recipe.method.keys()
    assert recipe.method['scope'] == 'direction_estimation_only'


def test_whitening_matches_dense_inverse_and_streaming(planted):
    pos, neg, _ = planted
    stats = DirectionStatistics.from_activations(pos, neg, layers=(0, 1))
    ridge = 0.2
    result = multi_direction(pos, neg, k=3, whiten=True, ridge=ridge, layers=(0, 1))
    torch.testing.assert_close(multi_direction(stats, k=3, whiten=True, ridge=ridge).vectors, result.vectors)
    pooled = torch.cat((pos - pos.mean(0), neg - neg.mean(0))).movedim(0, 1)
    covariance = pooled.transpose(-1, -2) @ pooled / (len(pos) + len(neg))
    whitened = torch.linalg.solve(covariance + ridge * torch.eye(256), (pos - neg).movedim(0, 1).transpose(-1, -2))
    _, _, expected = torch.linalg.svd(whitened.transpose(-1, -2), full_matrices=False)
    actual = result.vectors
    torch.testing.assert_close(actual.transpose(-1, -2) @ actual,
                               expected[:, :3].transpose(-1, -2) @ expected[:, :3])
    torch.testing.assert_close(multi_direction(pos * 3, neg * 3, k=3, whiten=True, ridge=ridge * 9, layers=(0, 1)).vectors,
                               actual)
    torch.testing.assert_close(multi_direction(neg, pos, k=3, whiten=True, ridge=ridge, layers=(0, 1)).vectors, -actual)


def test_whitened_planted_recovery(planted):
    pos, neg, axis = planted
    # Isotropic background covariance leaves the signal axis intact.
    stats = DirectionStatistics(pos.mean(0), neg.mean(0), len(pos), len(neg),
                                DirectionStatistics.from_activations(pos, neg, layers=(0, 1)).difference_factor,
                                torch.eye(256).double().expand(2, -1, -1), layers=(0, 1))
    result = multi_direction(stats, whiten=True)
    assert ((result.vectors[:, 0] * axis).sum(-1) > 0.99).all()


def test_whitening_solve_is_batched_cholesky_and_refuses_overflow(planted):
    pos, neg, _ = planted
    stats = DirectionStatistics.from_activations(pos, neg, layers=(0, 1))
    # Each layer solves its own system: whitening one layer alone gives the same rows.
    both = multi_direction(stats, k=2, whiten=True, ridge=0.2).vectors
    single = DirectionStatistics(stats.pos_mean[1:], stats.neg_mean[1:], 512, 512, stats.difference_factor[1:],
                                 stats.within_factor[1:], layers=(1,))
    torch.testing.assert_close(multi_direction(single, k=2, whiten=True, ridge=0.2).vectors, both[1:])
    huge = DirectionStatistics(stats.pos_mean, stats.neg_mean, 512, 512, stats.difference_factor,
                               stats.within_factor * 1e160, layers=(0, 1))
    with pytest.raises(ValueError, match='not positive definite'):
        multi_direction(huge, whiten=True, ridge=1.0)


THREAD_CHANGE_SCRIPT = """
import torch
from tenet.extract.directions import DirectionStatistics, multi_direction
gen = torch.Generator().manual_seed(5)
pos = torch.randn(512, 2, 256, generator=gen, dtype=torch.float64) + 1
neg = torch.randn(512, 2, 256, generator=gen, dtype=torch.float64)
stats = DirectionStatistics.from_activations(pos, neg, layers=(0, 1))
before = multi_direction(stats, k=2, whiten=True, ridge=0.2).vectors
torch.set_num_threads(1)
torch.randn(64, 64) @ torch.randn(64, 64)
torch.set_num_threads(2)
torch.testing.assert_close(multi_direction(stats, k=2, whiten=True, ridge=0.2).vectors, before)
print('ok')
"""


def test_whitening_survives_a_thread_count_change():
    # Changing torch's thread count in a running process broke MKL's LU on CI runners
    # (invalid pivots on AMD, a deadlock on Intel). A subprocess keeps that state out of the suite.
    done = subprocess.run([sys.executable, '-c', THREAD_CHANGE_SCRIPT], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip() == 'ok'


def test_low_rank_covariance_and_provenance(planted):
    pos, neg, _ = planted
    stats = DirectionStatistics.from_activations(pos, neg, rank=3, layers=(0, 1))
    assert stats.difference_factor.shape == (2, 3, 256)
    result = multi_direction(stats, k=2, whiten=True)
    assert result.method['statistics']['factor_rank_limit'] == 3
    assert result.method['within_factor_rank'] == 3
    basis = result.vectors
    torch.testing.assert_close(basis @ basis.transpose(-1, -2), torch.eye(2).double().expand(2, -1, -1))


@pytest.mark.parametrize('bad', [torch.zeros(0, 2, 3), torch.zeros(2, 3), torch.ones(2, 2, 3).long(),
                                 torch.full((2, 2, 3), float('nan'))])
def test_bad_inputs(bad):
    with pytest.raises(ValueError):
        difference_in_means(bad, torch.zeros(2, 2, 3), layers=(0, 1))


def test_invalid_statistics_and_parameters(planted):
    pos, neg, _ = planted
    stats = DirectionStatistics.from_activations(pos, neg, layers=(0, 1))
    for k in (0, 257, 1.5, True):
        with pytest.raises(ValueError, match='k must'):
            multi_direction(stats, k=k)
    for ridge in (0, -1, float('nan')):
        with pytest.raises(ValueError, match='ridge'):
            multi_direction(stats, whiten=True, ridge=ridge)
    with pytest.raises(ValueError, match='rtol'):
        paired_pca(stats, rtol=0)
    with pytest.raises(ValueError, match='within-class'):
        multi_direction(DirectionStatistics(stats.pos_mean, stats.neg_mean, 512, 512,
                                            stats.difference_factor, layers=(0, 1)), whiten=True)
    with pytest.raises(ValueError, match='positive integers'):
        difference_in_means(DirectionStatistics(stats.pos_mean, stats.neg_mean, 0, 512, layers=(0, 1)))
    with pytest.raises(ValueError, match='shape'):
        difference_in_means(DirectionStatistics(stats.pos_mean, stats.neg_mean, 512, 512,
                                                torch.ones(2, 3, 17), layers=(0, 1)))
    with pytest.raises(ValueError, match='neg must'):
        difference_in_means(stats, neg)
    with pytest.raises(ValueError, match='numerical rank'):
        multi_direction(torch.ones(8, 1, 5), torch.zeros(8, 1, 5), k=4, layers=(0,))
    with pytest.raises(ValueError, match='numerical rank'):
        paired_pca(torch.ones(8, 1, 5), torch.zeros(8, 1, 5), layers=(0,))
    with pytest.raises(ValueError, match='degenerate'):
        difference_in_means(pos, pos, layers=(0, 1))
    torch.testing.assert_close(difference_in_means(pos, pos, normalize=False, layers=(0, 1)).vectors,
                               torch.zeros(2, 1, 256).double())


@pytest.mark.parametrize('estimator,center', [(paired_pca, True), (centered_pca, False),
                                             (multi_direction, False)])
def test_streaming_uneven_batches_against_dense(estimator, center):
    gen = torch.Generator().manual_seed(85)
    pos = torch.randn(43, 2, 9, generator=gen, dtype=torch.float64) + 2
    neg = torch.randn(43, 2, 9, generator=gen, dtype=torch.float64)
    # Large offset exercises the between-batch correction, not just local moments.
    pos[7:31] += 7
    accumulator = DirectionAccumulator(layers=(0, 1))
    partial = DirectionAccumulator(layers=(0, 1))
    for begin, end in ((0, 1), (1, 7), (7, 31)):
        accumulator.update(pos[begin:end], neg[begin:end])
    partial.update(pos[31:], neg[31:])
    accumulator.merge(partial)
    stats = accumulator.statistics()
    assert (stats.n_pos, stats.n_neg) == (43, 43)
    torch.testing.assert_close(stats.pos_mean, pos.mean(0))
    torch.testing.assert_close(stats.neg_mean, neg.mean(0))
    delta = (pos - neg).movedim(0, 1)
    centered = delta - delta.mean(1, keepdim=True)
    expected_cov = centered.transpose(-1, -2) @ centered / len(pos)
    torch.testing.assert_close(stats.difference_factor.transpose(-1, -2) @ stats.difference_factor,
                               expected_cov)
    pooled = torch.cat((pos - pos.mean(0), neg - neg.mean(0))).movedim(0, 1)
    within = pooled.transpose(-1, -2) @ pooled / (len(pos) + len(neg))
    torch.testing.assert_close(stats.within_factor.transpose(-1, -2) @ stats.within_factor, within)
    _, _, vh = torch.linalg.svd(centered if center else delta, full_matrices=False)
    expected = vh[:, :1]
    expected *= (expected * delta.mean(1).unsqueeze(1)).sum(-1, keepdim=True).sign()
    torch.testing.assert_close(estimator(stats).vectors, expected)
    torch.testing.assert_close(difference_in_means(stats, normalize=False).vectors,
                               (pos.mean(0) - neg.mean(0)).unsqueeze(1))
    # Whitening reference uses dense sample rows and a dense inverse, no constructor.
    ridge = 0.2
    white = torch.linalg.solve(within + ridge * torch.eye(9), delta.transpose(-1, -2))
    _, _, vh = torch.linalg.svd(white.transpose(-1, -2), full_matrices=False)
    actual = multi_direction(stats, k=3, whiten=True, ridge=ridge).vectors
    torch.testing.assert_close(actual.transpose(-1, -2) @ actual,
                               vh[:, :3].transpose(-1, -2) @ vh[:, :3])
    truncated = accumulator.statistics(rank=3)
    assert truncated.difference_factor.shape == (2, 3, 9)
    assert truncated.within_factor.shape == (2, 3, 9)
    assert truncated.metadata['factor_rank_limit'] == 3


def test_accumulator_empty_unequal_and_merge_ownership():
    accumulator = DirectionAccumulator(layers=(0, 1))
    with pytest.raises(ValueError, match='empty'):
        accumulator.statistics()
    x = torch.arange(24, dtype=torch.float64).reshape(4, 2, 3)
    partial = DirectionAccumulator(layers=(0, 1)).update(x[:1], x[:2])
    accumulator.merge(partial).merge(DirectionAccumulator(layers=(0, 1)))
    partial.update(x, x)
    stats = accumulator.statistics()
    assert (stats.n_pos, stats.n_neg) == (1, 2)
    assert stats.difference_factor is None
    with pytest.raises(ValueError, match='equal counts'):
        paired_pca(stats)
    for rank in (0, True, 1.5):
        with pytest.raises(ValueError, match='rank'):
            accumulator.statistics(rank=rank)
    with pytest.raises(ValueError, match='layers'):
        accumulator.update(torch.ones(1, 1, 3), torch.ones(1, 1, 3))
    # Matching final counts do not imply that earlier unequal batches were paired.
    accumulator.update(x[:2], x[:1])
    assert accumulator.statistics().difference_factor is None


def test_relative_whitening_scale_and_dense_reference():
    gen = torch.Generator().manual_seed(11)
    pos = torch.randn(47, 2, 7, generator=gen, dtype=torch.float64) + 1
    neg = torch.randn(47, 2, 7, generator=gen, dtype=torch.float64)
    result = multi_direction(pos, neg, whiten=True, k=2, layers=(0, 1))
    pooled = torch.cat((pos - pos.mean(0), neg - neg.mean(0))).movedim(0, 1)
    covariance = pooled.transpose(-1, -2) @ pooled / (len(pos) + len(neg))
    ridge = 1e-3 * covariance.diagonal(dim1=-2, dim2=-1).mean(-1)
    torch.testing.assert_close(result.scalars['effective_ridge'], ridge)
    assert result.method['shrinkage'] == 1e-3
    white = torch.linalg.solve(covariance + ridge[:, None, None] * torch.eye(7),
                               (pos - neg).movedim(0, 1).transpose(-1, -2))
    _, _, vh = torch.linalg.svd(white.transpose(-1, -2), full_matrices=False)
    actual = result.vectors
    torch.testing.assert_close(actual.transpose(-1, -2) @ actual,
                               vh[:, :2].transpose(-1, -2) @ vh[:, :2])
    scaled = multi_direction(pos * 100, neg * 100, whiten=True, k=2, layers=(0, 1))
    torch.testing.assert_close(scaled.vectors, actual)
    torch.testing.assert_close(scaled.scalars['effective_ridge'], ridge * 10000)
    for shrinkage in (0, -1, float('nan')):
        with pytest.raises(ValueError, match='shrinkage'):
            multi_direction(pos, neg, whiten=True, shrinkage=shrinkage, layers=(0, 1))
    with pytest.raises(ValueError, match='zero covariance'):
        multi_direction(torch.ones(4, 1, 3), torch.zeros(4, 1, 3), whiten=True, layers=(0,))


def test_streaming_rank_deficiency_matches_dense():
    gen = torch.Generator().manual_seed(17)
    axis = torch.randn(1, 7, generator=gen, dtype=torch.float64)
    rows = torch.arange(1, 8, dtype=torch.float64)[:, None, None] * axis
    accumulator = DirectionAccumulator(layers=(0,)).update(rows[:2], torch.zeros_like(rows[:2]))
    accumulator.update(rows[2:], torch.zeros_like(rows[2:]))
    stats = accumulator.statistics()
    torch.testing.assert_close(paired_pca(stats).vectors, paired_pca(rows, torch.zeros_like(rows), layers=(0,)).vectors)
    with pytest.raises(ValueError, match='numerical rank'):
        multi_direction(stats, k=2)


@pytest.mark.parametrize('estimator', [difference_in_means, biprojection, paired_pca,
                                       centered_pca, multi_direction, obliteratus_default])
def test_capture_identity_tensor_statistics_and_streaming_parity(estimator):
    gen = torch.Generator().manual_seed(83)
    pos = torch.randn(32, 2, 6, generator=gen, dtype=torch.float64) + 2
    neg = torch.randn(32, 2, 6, generator=gen, dtype=torch.float64)
    identity = {'layers': (7, 2), 'position': 'prompt[-2:]'}
    stats = DirectionStatistics.from_activations(pos, neg, **identity)
    accumulator = DirectionAccumulator(**identity).update(pos[:13], neg[:13])
    accumulator.merge(DirectionAccumulator(**identity).update(pos[13:], neg[13:]))
    expected = estimator(pos, neg, **identity)
    for result in (expected, estimator(stats), estimator(accumulator.statistics())):
        assert result.layers == (7, 2)
        assert result.position == 'prompt[-2:]'
        assert result.method['layers'] == [7, 2]
        assert result.method['position'] == 'prompt[-2:]'
        torch.testing.assert_close(result.vectors, expected.vectors)
    assert stats.layers == (7, 2) and stats.position == identity['position']
    assert accumulator.statistics().layers == (7, 2)
    with pytest.raises(ValueError, match='identity'):
        estimator(stats, layers=(2, 7))
    with pytest.raises(ValueError, match='identity'):
        estimator(stats, position='response_mean')
    with pytest.raises(ValueError, match='layers'):
        estimator(pos, neg)


@pytest.mark.parametrize('layers', [(2,), (2, 2), (-1, 2), (True, 2), (1.5, 2), [2, 7]])
def test_invalid_capture_layer_identity(layers):
    x = torch.ones(3, 2, 4)
    with pytest.raises(ValueError, match='layers'):
        DirectionStatistics.from_activations(x, x, layers=layers)
    with pytest.raises(ValueError, match='layers'):
        difference_in_means(x, x, layers=layers, normalize=False)


@pytest.mark.parametrize('layers,position', [((2, 7), 'last'), ((7, 2), 'response_mean'),
                                           ((7, 2), None)])
@pytest.mark.parametrize('populated', [False, True])
def test_accumulator_merge_rejects_different_capture_identity(layers, position, populated):
    x = torch.ones(3, 2, 4)
    accumulator = DirectionAccumulator(layers=(7, 2), position='last').update(x, x)
    other = DirectionAccumulator(layers=layers, position=position)
    if populated:
        other.update(x, x)
    with pytest.raises(ValueError, match='layer ids and position'):
        accumulator.merge(other)
    assert accumulator.statistics().n_pos == 3


@pytest.mark.parametrize('position', ['', ' ', 3, ['last']])
def test_invalid_capture_position(position):
    with pytest.raises(ValueError, match='position'):
        DirectionAccumulator(layers=(2, 7), position=position)
