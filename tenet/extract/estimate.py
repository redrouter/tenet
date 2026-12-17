"""Closed-form read and write directions for one layer and position bucket.

Write direction: the class-mean difference ``delta = mu_pos - mu_neg``. Read direction:
``w = (S + gamma I)^-1 delta`` with ``S`` the pooled within-class covariance, held as a
low-rank factor plus a diagonal, and ``gamma`` from OAS (Chen et al. 2010) or Ledoit-Wolf
(2004) shrinkage toward ``mu I``. Solves use the Woodbury identity, so no d-by-d matrix is
formed or inverted. Reads are scaled so the behavior coordinate ``a(h) = read @ (h - mu_neg)``
is 0 at the negative-class mean and 1 at the positive-class mean; with rank k > 1 the read
rows are made biorthogonal to the write rows (``read @ write.T = I``), so each direction
clamps only its own coordinate. Extra directions come from the whitened SVD of per-example
(or per-category) differences and are kept greedily only if they add a held-out geometric effect proxy
beyond ``z`` standard errors. Implemented from the papers, not from any project's code.

The reliability diagnostics follow Braun et al., arXiv:2505.22637: split-half cosine of
delta against a shuffled-label null, mean cosine of held-out per-example differences with
delta, and the share of held-out examples on the wrong side. Their thresholds are
uncalibrated defaults, exposed as arguments.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
from torch import Tensor

READS = ("discriminant", "mean_difference")
SHRINKAGE = ("oas", "ledoit_wolf")


@dataclass(frozen=True)
class Covariance:
    """``S = factor.T @ factor + diag(diag)`` (population divisor) from ``n`` observations.

    ``centered`` keeps the class-centered rows when known; Ledoit-Wolf needs them."""

    factor: Tensor  # [r, d]
    diag: Tensor  # [d]
    n: int
    centered: Tensor | None = None

    @classmethod
    def from_rows(cls, *classes: Tensor) -> Covariance:
        """Pooled within-class covariance of row sets [n_c, d], each centered on its own mean."""
        centered = torch.cat([c.double() - c.double().mean(0) for c in classes])
        n = len(centered)
        return cls(centered / math.sqrt(n), centered.new_zeros(centered.shape[1]), n, centered)

    @classmethod
    def from_capture(cls, *stats) -> Covariance:
        """Pool ``tenet.engine.capture.CaptureStats`` sketches, one per class.

        The low-rank part is each class's sketch weighted by its share of observations; the
        diagonal is the per-coordinate variance of the reservoir samples the sketch misses."""
        n = sum(s.count for s in stats)
        factor = torch.cat([(s.covariance_values.double().clamp_min(0) * s.count / n).sqrt()[:, None]
                            * s.covariance_vectors.double() for s in stats])
        variance = sum((s.samples.double() - s.mean.double()).square().mean(0) * s.count / n for s in stats)
        return cls(factor, (variance - factor.square().sum(0)).clamp_min(0), n)

    @property
    def dim(self) -> int:
        return self.diag.shape[0]

    def trace(self) -> float:
        return float(self.factor.square().sum() + self.diag.sum())

    def trace_sq(self) -> float:
        gram = self.factor @ self.factor.T
        return float(gram.square().sum() + 2 * (self.factor.square() @ self.diag).sum() + self.diag.square().sum())

    def gamma(self, method: str = "oas") -> float:
        """Ridge ``gamma`` equivalent to shrinking ``(1 - rho) S + rho mu I``; inf when rho = 1."""
        d, t = self.dim, self.trace()
        mu, s2 = t / d, self.trace_sq()
        if mu <= 0:
            return math.inf
        if method == "oas":
            denominator = (self.n + 1 - 2 / d) * (s2 - t * t / d)
            rho = 1.0 if denominator <= 0 else ((1 - 2 / d) * s2 + t * t) / denominator
        elif method == "ledoit_wolf":
            if self.centered is None:
                raise ValueError("Ledoit-Wolf shrinkage needs the centered rows; use from_rows or oas")
            x, n = self.centered, self.n
            gram = x @ x.T
            s_norm = gram.square().sum() / n**2  # |S|_F^2
            b2 = (gram.diagonal().square() - 2 * gram.square().sum(1) / n + s_norm).sum() / n**2
            d2 = float(s_norm - t * t / d)
            rho = 1.0 if d2 <= 0 else float(b2) / d2
        else:
            raise ValueError(f"unknown shrinkage {method!r}; choose from {SHRINKAGE}")
        rho = min(1.0, max(0.0, rho))
        return math.inf if rho >= 1 else max(rho * mu / (1 - rho), 1e-9 * mu)

    def solve(self, v: Tensor, gamma: float) -> Tensor:
        """``(S + gamma I)^-1 v`` for rows v [m, d] by Woodbury; ``v`` itself when gamma is inf."""
        v = v.double()
        if math.isinf(gamma):
            return v
        a = self.diag + gamma
        u = self.factor
        inner = torch.eye(len(u), dtype=u.dtype) + (u / a) @ u.T
        y = torch.cholesky_solve(u @ (v / a).T, torch.linalg.cholesky(inner))
        return (v - (u.T @ y).T) / a


@dataclass(frozen=True)
class Estimate:
    """Read and write rows [k, d] with ``read @ write.T = I``; ``write[0]`` is the mean difference."""

    read: Tensor
    write: Tensor
    ref_mean: Tensor  # [d] negative-class mean; the offset b = read @ ref_mean
    gamma: float
    diagnostics: dict = field(default_factory=dict)

    @property
    def rank(self) -> int:
        return self.read.shape[0]

    @property
    def offset(self) -> Tensor:
        return self.read @ self.ref_mean

    @property
    def reliable(self) -> bool:
        return bool(self.diagnostics.get("passed", True))

    def coordinates(self, h: Tensor) -> Tensor:
        return (h.double() - self.ref_mean) @ self.read.T


def _cos(a: Tensor, b: Tensor) -> Tensor:
    return (a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1)).clamp_min(1e-30)


def _halves(n: int, g: torch.Generator) -> tuple[Tensor, Tensor]:
    perm = torch.randperm(n, generator=g)
    return perm[: n // 2], perm[n // 2:]


def reliability(pos: Tensor, neg: Tensor, *, n_perm: int = 50, min_mean_cosine: float = 0.05,
                max_wrong_way: float = 0.3, seed: int = 0) -> dict:
    """Split-half cosine against a shuffled-label null, held-out per-example cosine, wrong-way share."""
    pos, neg = pos.double(), neg.double()
    g = torch.Generator().manual_seed(seed)

    def split_half(p, q):
        (pa, pb), (qa, qb) = _halves(len(p), g), _halves(len(q), g)
        return float(_cos(p[pa].mean(0) - q[qa].mean(0), p[pb].mean(0) - q[qb].mean(0)))

    observed = split_half(pos, neg)
    pooled = torch.cat((pos, neg))
    null = []
    for _ in range(n_perm):
        perm = torch.randperm(len(pooled), generator=g)
        null.append(split_half(pooled[perm[: len(pos)]], pooled[perm[len(pos):]]))
    null_q95 = float(torch.tensor(null).quantile(0.95))
    (pa, pb), (qa, qb) = _halves(len(pos), g), _halves(len(neg), g)
    mu_pos, mu_neg = pos[pa].mean(0), neg[qa].mean(0)
    delta = mu_pos - mu_neg
    mean_cosine = float(_cos(pos[pb] - mu_neg, delta).mean())
    wrong = torch.cat((((pos[pb] - mu_neg) @ delta) <= 0, ((mu_pos - neg[qb]) @ delta) <= 0))
    wrong_way = float(wrong.double().mean())
    checks = {"split_half": observed > null_q95, "mean_cosine": mean_cosine >= min_mean_cosine,
              "wrong_way": wrong_way <= max_wrong_way}
    return {"split_half_cosine": observed, "null_q95": null_q95, "n_perm": n_perm,
            "mean_cosine": mean_cosine, "wrong_way_share": wrong_way,
            "failed": sorted(k for k, ok in checks.items() if not ok), "passed": all(checks.values())}


def _biorthogonalize(raw: Tensor, basis: Tensor) -> Tensor:
    """Scale read rows so their product with basis.T is the identity."""
    lu, pivots, info = torch.linalg.lu_factor_ex(raw @ basis.T)
    if info.item() != 0:
        raise torch.linalg.LinAlgError(f"read normalization LU factorization failed (info={info.item()})")
    # MKL can return invalid pivots after a thread-count change. LAPACK's
    # one-based pivot at step i must select a row from i through n.
    n = len(raw)
    steps = torch.arange(1, n + 1, device=pivots.device)
    if ((pivots < steps) | (pivots > n)).any():
        raise torch.linalg.LinAlgError(
            "invalid LU pivots during read normalization. Retry in a fresh process "
            "with a fixed torch thread count."
        )
    return torch.linalg.lu_solve(lu, pivots, raw)


def _directions(pos, neg, cov, gamma, k, read, groups=None):
    """Write rows (mean difference first, then whitened principal differences) and biorthogonal reads."""
    mu_neg = neg.mean(0)
    delta = pos.mean(0) - mu_neg
    write = delta[None]
    if k > 1:
        diffs = (torch.stack([pos[groups == c].mean(0) for c in groups.unique()]) if groups is not None
                 else pos) - mu_neg
        m_delta = cov.solve(delta[None], gamma)[0]
        diffs = diffs - ((diffs @ m_delta) / (delta @ m_delta))[:, None] * delta
        gram = diffs @ cov.solve(diffs, gamma).T
        values, vectors = torch.linalg.eigh(gram)
        keep = [i for i in values.argsort(descending=True)[: k - 1].tolist() if values[i] > 1e-12 * values.max()]
        if keep:
            write = torch.cat((write, (vectors[:, keep].T @ diffs) / math.sqrt(len(diffs))))
    raw = cov.solve(write, gamma) if read == "discriminant" else write
    return _biorthogonalize(raw, write), write


def _effect(read, write, mu_neg, cov, gamma, pos, neg):
    """Geometric proxy, not causal behavior at matched drift: clamp positive excess to zero.

    Whitened distance to the negative mean removed on positives, whitened edit size on negatives."""
    def edit(h):
        return torch.relu((h - mu_neg) @ read.T) @ write

    e_pos, x = edit(pos), pos - mu_neg
    gained = (x * cov.solve(x, gamma)).sum(1) - ((x - e_pos) * cov.solve(x - e_pos, gamma)).sum(1)
    e_neg = edit(neg)
    return gained, -(e_neg * cov.solve(e_neg, gamma)).sum(1)


def estimate(pos: Tensor, neg: Tensor, *, read: str = "discriminant", shrinkage: str = "oas",
             covariance: Covariance | None = None, max_rank: int = 4, groups: Tensor | None = None,
             z: float = 2.0, seed: int = 0, **thresholds) -> Estimate:
    """Fit one layer and position bucket from class rows pos [n, d] and neg [m, d].

    ``covariance`` (e.g. ``Covariance.from_capture``) replaces the one built from the rows.
    ``groups`` labels positive rows by category; without it extra directions come from
    per-example differences. Rank uses a held-out geometric proxy with analytic SE,
    not causal behavior at equal drift or bootstrap noise, and is refit on all rows."""
    if read not in READS:
        raise ValueError(f"unknown read {read!r}; choose from {READS}")
    if not 1 <= max_rank <= 4:
        raise ValueError("max_rank must be 1 to 4")
    pos, neg = pos.double(), neg.double()
    if min(len(pos), len(neg)) < 4:
        raise ValueError("each class needs at least 4 rows for held-out diagnostics")
    diagnostics = reliability(pos, neg, seed=seed, **thresholds)
    if not diagnostics["passed"]:  # flagged, carrying the raw mean difference only; nothing is solved
        delta = (pos.mean(0) - neg.mean(0))[None]
        diagnostics.update(rank=1, rank_gains=[], gamma=None, shrinkage=shrinkage, read=read)
        return Estimate(delta, delta, neg.mean(0), math.nan, diagnostics)
    rank, gains = 1, []
    if max_rank > 1:
        g = torch.Generator().manual_seed(seed + 1)
        (pa, pb), (qa, qb) = _halves(len(pos), g), _halves(len(neg), g)
        cov = covariance or Covariance.from_rows(pos[pa], neg[qa])
        gamma = cov.gamma(shrinkage)
        r, w = _directions(pos[pa], neg[qa], cov, gamma, max_rank, read, None if groups is None else groups[pa])
        mu_neg = neg[qa].mean(0)
        previous = None
        for k in range(1, len(w) + 1):
            rk = _biorthogonalize(r[:k], w[:k])
            current = _effect(rk, w[:k], mu_neg, cov, gamma, pos[pb], neg[qb])
            if previous is not None:
                step = [c - p for c, p in zip(current, previous)]
                mean = float(step[0].mean() + step[1].mean())
                se = math.sqrt(float(step[0].var() / len(step[0]) + step[1].var() / len(step[1])))
                gains.append({"rank": k, "gain": mean, "se": se, "measure": "held_out_geometric_proxy"})
                if not mean > z * se:
                    break
                rank = k
            previous = current
    cov = covariance or Covariance.from_rows(pos, neg)
    gamma = cov.gamma(shrinkage)
    r, w = _directions(pos, neg, cov, gamma, rank, read, groups)
    diagnostics.update(rank=len(w), rank_gains=gains, gamma=gamma, shrinkage=shrinkage, read=read)
    return Estimate(r, w, neg.mean(0), gamma, diagnostics)


def writer_estimate(pos_x, neg_x, pos_y, neg_y, *, means=None, rank=1,
                    read="mean_difference"):
    """Writer-local contrast map: class-mean mode, then principal positive-minus-negative modes.

    Input and output reservoirs must have aligned rows within each side. Means may
    use the entire stream. Extra modes use positive rows centred on the negative
    mean, with the mean mode removed. Writes use least-squares input/output transfer
    in sample space, never a dense d_in*d_out covariance. The discriminant uses OAS
    pooled within-class input covariance.
    Returns read [r,d_in], write [r,d_out], and the negative-mean centering bias.
    This is a geometric estimator; it does not estimate a behavioral operating point.
    """
    classes = [v.double() for v in (pos_x, neg_x, pos_y, neg_y)]
    px, nx, py, ny = classes
    if (read not in READS or type(rank) is not int or rank < 1
            or any(v.ndim != 2 or not torch.isfinite(v).all() for v in classes)
            or min(map(len, classes)) < 2 or len(px) != len(py) or len(nx) != len(ny)):
        raise ValueError("writer estimate needs finite aligned class rows, rank >= 1 and a known read")
    mx, nx_mean, my, ny_mean = ([v.mean(0) for v in classes] if means is None else means)
    dx, dy = mx - nx_mean, my - ny_mean
    if dx.norm() <= 1e-12 or dy.norm() <= 1e-12:
        raise ValueError("writer class-mean difference is zero")
    cov = Covariance.from_rows(px, nx)
    inputs, writes = dx[None], dy[None]
    if rank > 1:
        diffs = px - nx_mean
        diffs -= (diffs @ dx / dx.square().sum())[:, None] * dx
        _, values, vh = torch.linalg.svd(diffs, full_matrices=False)
        if rank > 1 + int((values > max(float(values.max()) * 1e-10, 1e-12)).sum()):
            raise ValueError("requested writer rank exceeds observed contrast rank")
        extra = vh[:rank - 1]
        # Solve only for the requested directions, avoiding a dense transfer matrix.
        x = torch.cat((px - nx_mean, nx - nx_mean))
        y = torch.cat((py - ny_mean, ny - ny_mean))
        coefficients = torch.linalg.lstsq(x.T, extra.T, driver="gelsd").solution
        inputs = torch.cat((inputs, extra))
        writes = torch.cat((writes, coefficients.T @ y))
    raw = cov.solve(inputs, cov.gamma()) if read == "discriminant" else inputs
    reads = _biorthogonalize(raw, inputs)
    return reads, writes, -(nx_mean @ reads.T) @ writes
