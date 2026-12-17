"""Tensor estimators; positive is always the behavior of interest.

Inputs have already been captured at a chosen token position. No model, token
selection, layer search or evaluation is performed here. All fitting uses float64.
Covariance factors are row factors: C = factor.T @ factor (population divisor).
Truncated factors give approximate results; retained ranks are recorded.
Tensor inputs require explicit zero-based model layer ids in tensor-axis order.
Optional position describes the capture selector; None means unrecorded, and is
only merge-compatible with another unrecorded position. Statistics inputs carry
this identity themselves; supplied identity arguments must agree.
"""

import math
from dataclasses import dataclass, field

import torch
from torch import Tensor


def _identity(layers: tuple[int, ...], count: int, position: str | None) -> None:
    if (not isinstance(layers, tuple) or len(layers) != count
            or any(type(layer) is not int or layer < 0 for layer in layers)
            or len(set(layers)) != len(layers)):
        raise ValueError('layers must be a tuple of distinct nonnegative layer ids matching L')
    if position is not None and (not isinstance(position, str) or not position.strip()):
        raise ValueError('position must be a nonempty string or None')


@dataclass(frozen=True)
class Directions:
    """Vectors [layer, component, hidden], scalar diagnostics [layer], provenance."""

    vectors: Tensor
    scalars: dict[str, Tensor]
    method: dict[str, object]
    layers: tuple[int, ...] = field(kw_only=True)
    position: str | None = field(default=None, kw_only=True)

    def __post_init__(self):
        _identity(self.layers, self.vectors.shape[0], self.position)


@dataclass(frozen=True)
class DirectionStatistics:
    """Sufficient statistics, with optional paired and within-class covariance.

    ``difference_factor`` represents covariance of centered, index-aligned
    positive-minus-negative rows. Means and within-class covariance alone cannot
    recover paired PCA: the cross covariance is necessary. ``within_factor`` is
    the sample-count-weighted pooled within-class population covariance.
    Missing factors cause a clear error for estimators that need them.
    """

    pos_mean: Tensor
    neg_mean: Tensor
    n_pos: int
    n_neg: int
    difference_factor: Tensor | None = None
    within_factor: Tensor | None = None
    metadata: dict[str, object] = field(default_factory=dict)
    layers: tuple[int, ...] = field(kw_only=True)
    position: str | None = field(default=None, kw_only=True)

    def __post_init__(self):
        _identity(self.layers, self.pos_mean.shape[0], self.position)

    @classmethod
    def from_activations(
        cls, pos: Tensor, neg: Tensor, *, layers: tuple[int, ...],
        position: str | None = None, rank: int | None = None
    ) -> 'DirectionStatistics':
        """Build exact factors by default, or retain at most ``rank`` SVD rows.

        This convenience constructor materializes samples; use DirectionAccumulator
        for bounded-memory batch updates and merging independent captures.
        Unequal class sizes support mean estimation, but not paired methods.
        """
        pos, neg = _activations(pos, neg)
        _identity(layers, pos.shape[1], position)
        if rank is not None and (type(rank) is not int or rank < 1):
            raise ValueError('rank must be a positive integer')
        pm, nm = pos.mean(0), neg.mean(0)
        total = pos.shape[0] + neg.shape[0]
        within = torch.cat((pos - pm, neg - nm)).movedim(0, 1) / math.sqrt(total)
        df = None
        if pos.shape[0] == neg.shape[0]:
            delta = pos - neg
            df = _compress((delta - delta.mean(0)).movedim(0, 1) / math.sqrt(len(pos)), rank)
        return cls(
            pm, nm, len(pos), len(neg), df, _compress(within, rank),
            {'factor_rank_limit': rank}, layers=layers, position=position,
        )


@dataclass
class _Moments:
    """Count, mean and centered second moment; no sample rows retained."""

    count: int
    mean: Tensor
    m2: Tensor

    @classmethod
    def batch(cls, rows: Tensor) -> '_Moments':
        mean = rows.mean(0)
        centered = (rows - mean).movedim(0, 1)
        return cls(len(rows), mean, centered.transpose(-1, -2) @ centered)

    def merge(self, other: '_Moments') -> '_Moments':
        if self.mean.shape != other.mean.shape or self.mean.device != other.mean.device:
            raise ValueError('accumulators must share layer/hidden dimensions and device')
        total = self.count + other.count
        delta = other.mean - self.mean
        correction = delta.unsqueeze(-1) * delta.unsqueeze(-2)
        return _Moments(total, self.mean + delta * (other.count / total),
                        self.m2 + other.m2 + correction * (self.count * other.count / total))


class DirectionAccumulator:
    """Exact streaming moments in O(L*d*d) memory, independent of sample count.

    Updates pair rows by index when batch counts match. Any unequal batch counts
    disable paired covariance (even if later totals match). Merge requires the
    same layer ids, their order, and token position, in addition to tensor geometry.
    Rank truncation happens only when statistics are requested.
    """

    def __init__(self, *, layers: tuple[int, ...], position: str | None = None) -> None:
        _identity(layers, len(layers) if isinstance(layers, tuple) else 0, position)
        if not layers:
            raise ValueError('layers must not be empty')
        self.layers, self.position = layers, position
        self._pos: _Moments | None = None
        self._neg: _Moments | None = None
        self._difference: _Moments | None = None

    def update(self, pos_batch: Tensor, neg_batch: Tensor) -> 'DirectionAccumulator':
        pos, neg = _activations(pos_batch, neg_batch)
        _identity(self.layers, pos.shape[1], self.position)
        batch = DirectionAccumulator(layers=self.layers, position=self.position)
        batch._pos, batch._neg = _Moments.batch(pos), _Moments.batch(neg)
        if len(pos) == len(neg):
            batch._difference = _Moments.batch(pos - neg)
        return self.merge(batch)

    def merge(self, other: 'DirectionAccumulator') -> 'DirectionAccumulator':
        """Merge independent partial captures without retaining or aliasing rows."""
        if (self.layers, self.position) != (other.layers, other.position):
            raise ValueError('accumulators must share layer ids and position')
        if other._pos is None:
            return self
        if self._pos is None:
            def copy(moment: _Moments | None) -> _Moments | None:
                if moment is None:
                    return None
                return _Moments(moment.count, moment.mean.clone(), moment.m2.clone())
            self._pos, self._neg = copy(other._pos), copy(other._neg)
            self._difference = copy(other._difference)
        else:
            # Compute before assignment so a geometry error leaves self unchanged.
            pos, neg = self._pos.merge(other._pos), self._neg.merge(other._neg)
            difference = (self._difference.merge(other._difference)
                          if self._difference is not None and other._difference is not None else None)
            self._pos, self._neg, self._difference = pos, neg, difference
        return self

    def statistics(self, rank: int | None = None) -> DirectionStatistics:
        """Factor population covariances as C = F.T @ F, optionally truncated."""
        if self._pos is None:
            raise ValueError('cannot produce statistics from an empty accumulator')
        if rank is not None and (type(rank) is not int or rank < 1):
            raise ValueError('rank must be a positive integer')

        def factor(covariance: Tensor) -> Tensor:
            values, vectors = torch.linalg.eigh(covariance)
            values, vectors = values.flip(-1), vectors.flip(-1).transpose(-1, -2)
            # Eigensolver roundoff must not turn null covariance into sqrt(eps)
            # singular directions. Covariance accumulation has squared conditioning.
            cutoff = torch.finfo(values.dtype).eps * values.shape[-1] * values[:, :1].abs()
            values = torch.where(values > cutoff, values, 0)
            if rank is not None:
                values, vectors = values[:, :rank], vectors[:, :rank]
            return values.clamp_min(0).sqrt().unsqueeze(-1) * vectors

        p, n, diff = self._pos, self._neg, self._difference
        within = factor((p.m2 + n.m2) / (p.count + n.count))
        difference = None if diff is None else factor(diff.m2 / diff.count)
        return DirectionStatistics(p.mean.clone(), n.mean.clone(), p.count, n.count,
                                   difference, within, {'factor_rank_limit': rank},
                                   layers=self.layers, position=self.position)


def _tensor(value: Tensor, ndim: int, name: str) -> Tensor:
    if not isinstance(value, Tensor) or value.ndim != ndim or not value.is_floating_point():
        raise ValueError(f'{name} must be a floating tensor with {ndim} dimensions')
    if any(s == 0 for s in value.shape) or not torch.isfinite(value).all():
        raise ValueError(f'{name} must be nonempty and finite')
    return value.detach().cpu().double()


def _activations(pos: Tensor, neg: Tensor) -> tuple[Tensor, Tensor]:
    pos, neg = _tensor(pos, 3, 'pos'), _tensor(neg, 3, 'neg')
    if pos.shape[1:] != neg.shape[1:] or pos.device != neg.device:
        raise ValueError('pos and neg must share layer/hidden dimensions and device')
    return pos, neg


def _compress(rows: Tensor, rank: int | None) -> Tensor:
    _, s, vh = torch.linalg.svd(rows, full_matrices=False)
    if rank is not None:
        s, vh = s[:, :rank], vh[:, :rank]
    return s.unsqueeze(-1) * vh


def _statistics(pos: Tensor | DirectionStatistics, neg: Tensor | None,
                layers: tuple[int, ...] | None = None, position: str | None = None) -> DirectionStatistics:
    if isinstance(pos, DirectionStatistics):
        if neg is not None:
            raise ValueError('neg must be omitted with DirectionStatistics')
        if ((layers is not None and layers != pos.layers)
                or (position is not None and position != pos.position)):
            raise ValueError('capture identity disagrees with DirectionStatistics')
        stats = pos
    else:
        if neg is None:
            raise ValueError('neg is required with activation tensors')
        # Means do not require an SVD; other estimators explicitly request factors.
        p, n = _activations(pos, neg)
        stats = DirectionStatistics(p.mean(0), n.mean(0), len(p), len(n),
                                    layers=layers, position=position)
    pm = _tensor(stats.pos_mean, 2, 'pos_mean')
    nm = _tensor(stats.neg_mean, 2, 'neg_mean')
    if pm.shape != nm.shape or pm.device != nm.device:
        raise ValueError('class means must share shape and device')
    if any(type(n) is not int or n < 1 for n in (stats.n_pos, stats.n_neg)):
        raise ValueError('sample counts must be positive integers')
    for name in ('difference_factor', 'within_factor'):
        factor = getattr(stats, name)
        if factor is not None:
            f = _tensor(factor, 3, name)
            if f.shape[::2] != pm.shape or f.device != pm.device:
                raise ValueError(f'{name} must have shape [L, rank, d] on the means device')
    return DirectionStatistics(
        pm, nm, stats.n_pos, stats.n_neg,
        None if stats.difference_factor is None else stats.difference_factor.detach().double(),
        None if stats.within_factor is None else stats.within_factor.detach().double(),
        dict(stats.metadata), layers=stats.layers, position=stats.position,
    )


def _paired_stats(pos: Tensor | DirectionStatistics, neg: Tensor | None,
                  layers: tuple[int, ...] | None = None, position: str | None = None) -> DirectionStatistics:
    if not isinstance(pos, DirectionStatistics):
        if neg is None:
            raise ValueError('neg is required')
        pos = DirectionStatistics.from_activations(pos, neg, layers=layers, position=position)
        neg = None
    stats = _statistics(pos, neg, layers, position)
    if stats.n_pos != stats.n_neg or stats.difference_factor is None:
        raise ValueError('paired methods require equal counts and a difference covariance factor')
    return stats


def _unit(vector: Tensor) -> Tensor:
    norms = vector.norm(dim=-1, keepdim=True)
    if (norms == 0).any():
        raise ValueError('cannot normalize a zero or numerically degenerate direction')
    return vector / norms


def _align(vectors: Tensor, delta: Tensor) -> Tensor:
    dots = (vectors * delta.unsqueeze(-2)).sum(-1, keepdim=True)
    # If alignment is exactly zero, use the largest-magnitude coordinate as tie-break.
    pivot = vectors.gather(-1, vectors.abs().argmax(-1, keepdim=True))
    signs = torch.where(dots == 0, pivot, dots).sign()
    return vectors * torch.where(signs == 0, 1, signs)


def orthonormalize(vectors: Tensor, *, rtol: float = 1e-10) -> Tensor:
    """Return an orthonormal row basis of equal rank, rejecting deficient layers."""
    vectors = _tensor(vectors, 3, 'vectors')
    _tolerance(rtol)
    k = vectors.shape[1]
    _, s, vh = torch.linalg.svd(vectors, full_matrices=False)
    if k > vectors.shape[-1] or (s[:, -1] <= rtol * s[:, 0]).any():
        raise ValueError('vectors are rank deficient; reduce k')
    return _align(vh, vectors[:, 0])


def project_off(direction: Tensor, other: Tensor) -> Tensor:
    """Remove the component parallel to ``other``; a zero other is a no-op."""
    direction, other = _tensor(direction, 2, 'direction'), _tensor(other, 2, 'other')
    if direction.shape != other.shape or direction.device != other.device:
        raise ValueError('directions must share shape and device')
    denom = other.square().sum(-1, keepdim=True)
    scale = (direction * other).sum(-1, keepdim=True) / denom.clamp_min(torch.finfo(other.dtype).tiny)
    return direction - scale * other


def median_residual_norm(activations: Tensor) -> Tensor:
    """Per-layer median L2 norm; for even sample counts use midpoint interpolation."""
    x = _tensor(activations, 3, 'activations')
    return torch.quantile(x.norm(dim=-1), 0.5, dim=0)


def _result(
    vectors: Tensor, stats: DirectionStatistics, name: str, **params: object
) -> Directions:
    delta = stats.pos_mean - stats.neg_mean
    return Directions(vectors, {'mean_difference_norm': delta.norm(dim=-1)}, {
        'name': name, 'positive_class': 'behavior_of_interest',
        'working_dtype': 'float64', 'n_pos': stats.n_pos, 'n_neg': stats.n_neg,
        'statistics': dict(stats.metadata), 'layers': list(stats.layers), 'position': stats.position,
        'covariance_convention': 'population_row_factor_C_equals_F_transpose_F',
        'difference_factor_rank': None if stats.difference_factor is None else stats.difference_factor.shape[1],
        'within_factor_rank': None if stats.within_factor is None else stats.within_factor.shape[1],
        **params,
    }, layers=stats.layers, position=stats.position)


def difference_in_means(
    pos: Tensor | DirectionStatistics, neg: Tensor | None = None, *, layers: tuple[int, ...] | None = None,
    position: str | None = None, normalize: bool = True
) -> Directions:
    """Arditi / EasySteer DiffMean; raw positive mean minus negative mean or unit L2."""
    stats = _statistics(pos, neg, layers, position)
    delta = stats.pos_mean - stats.neg_mean
    return _result(
        (_unit(delta) if normalize else delta).unsqueeze(1), stats,
        'difference_in_means', normalize=normalize, normalization='unit_l2' if normalize else 'raw',
        provenance='arditi_diffmean / easysteer_diffmean',
    )


def biprojection(
    pos: Tensor | DirectionStatistics, neg: Tensor | None = None, *,
    layers: tuple[int, ...] | None = None, position: str | None = None
) -> Directions:
    """Unit mean difference projected off the negative (harmless) mean direction."""
    stats = _statistics(pos, neg, layers, position)
    vector = project_off(stats.pos_mean - stats.neg_mean, stats.neg_mean)
    return _result(_unit(vector).unsqueeze(1), stats, 'norm_preserving_biprojection',
                   provenance='grimjim_biprojection_written_description',
                   normalization='unit_l2', project_off='negative_mean', norm_preserve=True)


def norm_preserving_ablation(activations: Tensor, directions: Tensor) -> Tensor:
    """Project off a row subspace, then restore each activation's original norm.

    Zero inputs stay zero. A nonzero input wholly inside the removed subspace has
    no residual orientation, so restoring its norm is undefined and raises.
    """
    x = _tensor(activations, 3, 'activations')
    basis = orthonormalize(directions)
    if basis.shape[::2] != x.shape[1:] or basis.device != x.device:
        raise ValueError('directions must match activation layer/hidden dimensions and device')
    residual = x - torch.einsum('nlk,lkd->nld', torch.einsum('nld,lkd->nlk', x, basis), basis)
    before, after = x.norm(dim=-1, keepdim=True), residual.norm(dim=-1, keepdim=True)
    if ((before > 0) & (after <= before * 1e-12)).any():
        raise ValueError('norm restoration is undefined for a fully removed activation')
    return residual * before / after.clamp_min(torch.finfo(x.dtype).tiny)


def _tolerance(rtol: float) -> None:
    if not math.isfinite(rtol) or not 0 < rtol < 1:
        raise ValueError('rtol must be finite and between zero and one')


def _components(rows: Tensor, k: int, delta: Tensor, rtol: float) -> tuple[Tensor, Tensor]:
    _tolerance(rtol)
    if type(k) is not int or not 1 <= k <= min(rows.shape[1:]):
        raise ValueError('k must be a positive integer within the matrix dimensions')
    _, s, vh = torch.linalg.svd(rows, full_matrices=False)
    if (s[:, k - 1] <= rtol * s[:, 0]).any():
        raise ValueError('requested k exceeds numerical rank in at least one layer')
    return _align(vh[:, :k], delta), s[:, :k]


def _structure(stats: DirectionStatistics) -> Tensor:
    # C_difference + delta delta^T = E[(pos-neg)(pos-neg)^T].
    return torch.cat((stats.difference_factor, (stats.pos_mean - stats.neg_mean).unsqueeze(1)), 1)


def paired_pca(
    pos: Tensor | DirectionStatistics, neg: Tensor | None = None, *,
    layers: tuple[int, ...] | None = None, position: str | None = None, rtol: float = 1e-10
) -> Directions:
    """EasySteer diff PCA: center index-aligned differences, then take PC1.

    PCA axes are unit L2 (not singular-value scaled), signed toward mean(pos-neg).
    """
    stats = _paired_stats(pos, neg, layers, position)
    vectors, _ = _components(stats.difference_factor, 1, stats.pos_mean - stats.neg_mean, rtol)
    return _result(vectors, stats, 'easysteer_paired_pca', variant='diff',
                   centering='difference_mean', normalization='unit_l2', rtol=rtol,
                   pairing='index_aligned', sign='mean_difference_then_largest_coordinate')


def centered_pca(
    pos: Tensor | DirectionStatistics, neg: Tensor | None = None, *,
    layers: tuple[int, ...] | None = None, position: str | None = None, rtol: float = 1e-10
) -> Directions:
    """EasySteer center PCA on [pos-centroid, neg-centroid] per pair.

    Rows are +/- (pos-neg)/2, with zero grand mean. Unit PC1 is returned.
    Equivalent to multi_direction(k=1, whiten=False), up to numerical roundoff.
    """
    stats = _paired_stats(pos, neg, layers, position)
    vectors, _ = _components(_structure(stats) / 2, 1, stats.pos_mean - stats.neg_mean, rtol)
    return _result(vectors, stats, 'easysteer_centered_pca', variant='center',
                   centering='pair_centroid', normalization='unit_l2', rtol=rtol,
                   pairing='index_aligned', sign='mean_difference_then_largest_coordinate')


def multi_direction(
    pos: Tensor | DirectionStatistics, neg: Tensor | None = None, *,
    layers: tuple[int, ...] | None = None, position: str | None = None, k: int = 1,
    whiten: bool = False, shrinkage: float = 1e-3, ridge: float | None = None,
    rtol: float = 1e-10,
) -> Directions:
    """Top-k right singular axes of uncentered index-aligned class differences.

    With k=1 and whiten=False this is equivalent to centered_pca.

    LDA-style variant applies (C_within + ridge I)^-1 to each difference before
    SVD. The returned rows are orthonormal in original activation coordinates.
    By default ridge = shrinkage * trace(C_within) / d per layer, using the
    retained covariance factor. An explicit ridge overrides this in squared
    activation units; scale that override by a^2 when inputs scale by a.
    A zero retained covariance requires an explicit positive ridge.
    Low-rank inverse application uses only an r-by-r solve, never a d-by-d matrix.
    """
    stats = _paired_stats(pos, neg, layers, position)
    if not math.isfinite(shrinkage) or shrinkage <= 0:
        raise ValueError('shrinkage must be finite and positive')
    if ridge is not None and (not math.isfinite(ridge) or ridge <= 0):
        raise ValueError('ridge must be finite and positive')
    effective_ridge = None
    rows = _structure(stats)
    if whiten:
        if stats.within_factor is None:
            raise ValueError('whitening requires a pooled within-class covariance factor')
        f = stats.within_factor
        effective_ridge = (shrinkage * f.square().sum(dim=(-1, -2)) / f.shape[-1]
                           if ridge is None else f.new_full((f.shape[0],), ridge))
        if (effective_ridge <= 0).any():
            raise ValueError('zero covariance requires an explicit positive ridge')
        gram = f @ f.transpose(-1, -2)
        eye = torch.eye(gram.shape[-1], device=f.device, dtype=f.dtype)
        # gram + ridge I is symmetric positive definite (ridge > 0), so solve it by Cholesky.
        # With MKL, LU (torch.linalg.solve) returned invalid pivots on AMD and deadlocked on
        # Intel once torch.set_num_threads had changed the thread count in the process.
        factor, info = torch.linalg.cholesky_ex(gram + effective_ridge[:, None, None] * eye)
        if (info != 0).any():
            raise ValueError('whitening system is not positive definite: the covariance overflowed; rescale the activations')
        correction = torch.cholesky_solve(f @ rows.transpose(-1, -2), factor)
        rows = (rows - correction.transpose(-1, -2) @ f) / effective_ridge[:, None, None]
    vectors, singular = _components(rows, k, stats.pos_mean - stats.neg_mean, rtol)
    result = _result(vectors, stats, 'whitened_difference_svd' if whiten else 'difference_svd',
                     k=k, whiten=whiten, shrinkage=shrinkage, ridge=ridge, rtol=rtol, centering='none',
                     pairing='index_aligned', normalization='orthonormal_rows',
                     whitening='inverse_pooled_covariance' if whiten else None,
                     difference_factor_rank=stats.difference_factor.shape[1],
                     within_factor_rank=None if stats.within_factor is None else stats.within_factor.shape[1],
                     sign='mean_difference_then_largest_coordinate')
    # Singular values of the RMS difference structure, independent of sample count.
    result.scalars['leading_rms_singular_value'] = singular[:, 0]
    if effective_ridge is not None:
        result.scalars['effective_ridge'] = effective_ridge
    return result


def obliteratus_default(
    pos: Tensor | DirectionStatistics, neg: Tensor | None = None, *,
    layers: tuple[int, ...] | None = None, position: str | None = None, rtol: float = 1e-10
) -> Directions:
    """Extract the written advanced recipe's four uncentered SVD directions.

    Records the downstream weight recipe; does not claim to perform weight/bias
    projection or two-pass model recapture. Those require a separate model backend.
    """
    result = multi_direction(pos, neg, layers=layers, position=position, k=4, rtol=rtol)
    return Directions(result.vectors, result.scalars, {
        **result.method, 'name': 'obliteratus_default',
        'provenance': 'obliteratus_advanced_written_description',
        'source': 'OBLITERATUS advanced preset, written documentation',
        'downstream_recipe': {
            'preset': 'advanced', 'regularization': 0.3, 'norm_preserve': True,
            'bias_projection': True, 'passes': 2,
            'regularization_source': 'OBLITERATUS advanced preset, written documentation',
        },
        'scope': 'direction_estimation_only',
    }, layers=result.layers, position=result.position)
