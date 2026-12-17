"""Model-free layer explorer metrics.

Positive examples have label one; AUROC is signed (larger projections predict
positive). Rank-one directions return [L] metrics; [L, k, d] directions return
[L, k]. Cross-layer cosines are [L, L] or [k, L, L], comparing matching
components, and reference cosines are [L, R] or [L, k, R]. Zero vectors have
cosine zero, including on the diagonal: their angle is undefined.
Multi-component inputs are ordered, signed directions, not unordered subspaces:
permuting components permutes results, and reversing signs reverses cosines and
maps AUROC to 1 - AUROC. Align basis order and signs before comparing SVD/PCA
outputs; these metrics do not measure subspace overlap.

Null bands are pointwise empirical 2.5/97.5 percentiles, not confidence
intervals on the mean. Label permutations leave geometric metrics unchanged;
random directions leave the full-activation probe accuracy unchanged. These
invariances are marked inapplicable, with no numerical null summary.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from numbers import Integral
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F

Array = torch.Tensor | np.ndarray


def _tensor(value: Array) -> torch.Tensor:
    value = torch.as_tensor(value).detach().cpu().double()
    if not torch.isfinite(value).all():
        raise ValueError("inputs must contain only finite values")
    return value


def _activations(pos: Array, neg: Array) -> tuple[torch.Tensor, torch.Tensor]:
    pos, neg = _tensor(pos), _tensor(neg)
    if (pos.ndim != 3 or neg.ndim != 3 or pos.shape[1:] != neg.shape[1:]
            or min(*pos.shape, *neg.shape) < 1):
        raise ValueError("activations must be nonempty [n, L, d] with matching L and d")
    return pos, neg


def _directions(directions: Array) -> tuple[torch.Tensor, bool]:
    directions = _tensor(directions)
    if directions.ndim not in (2, 3) or min(directions.shape) < 1:
        raise ValueError("directions must be nonempty [L, d] or [L, k, d]")
    single = directions.ndim == 2
    return directions.unsqueeze(1) if single else directions, single


def _compatible(x: torch.Tensor, directions: torch.Tensor) -> None:
    if (x.shape[1], x.shape[2]) != (directions.shape[0], directions.shape[2]):
        raise ValueError("activation and direction layer/hidden dimensions must match")


def _restore(value: torch.Tensor, single: bool) -> torch.Tensor:
    return value.squeeze(1) if single else value


def _unit(x: torch.Tensor) -> torch.Tensor:
    return F.normalize(x, dim=-1, eps=1e-15)


def _auc(scores: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    # Average ranks within ties, then the Mann–Whitney U statistic.
    shape = scores.shape[1:]
    flat = scores.reshape(scores.shape[0], -1)
    columns = []
    n_pos = int(labels.sum())
    n_neg = len(labels) - n_pos
    for column in flat.T:
        values, order = column.sort(stable=True)
        _, inverse, counts = torch.unique_consecutive(
            values, return_inverse=True, return_counts=True
        )
        ends = counts.cumsum(0).double()
        ranks = (ends - (counts.double() - 1) / 2)[inverse]
        rank_sum = ranks[labels[order].bool()].sum()
        columns.append((rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))
    return torch.stack(columns).reshape(shape)


def projection_auroc(pos: Array, neg: Array, directions: Array) -> torch.Tensor:
    """Exact rank-based AUROC, with half credit for tied projections."""
    pos, neg = _activations(pos, neg)
    directions, single = _directions(directions)
    _compatible(pos, directions)
    x = torch.cat((pos, neg))
    labels = torch.cat((torch.ones(len(pos)), torch.zeros(len(neg))))
    return _restore(_auc(torch.einsum("nld,lkd->nlk", x, _unit(directions)), labels), single)


@dataclass
class ProbeResult:
    accuracy: torch.Tensor
    direction_cosine: torch.Tensor
    weights: torch.Tensor
    train_indices: torch.Tensor
    test_indices: torch.Tensor


def _split(labels: torch.Tensor, fraction: float, generator: torch.Generator):
    train, test = [], []
    for label in (0, 1):
        indices = torch.where(labels == label)[0]
        if len(indices) < 2:
            raise ValueError("held-out probes require at least two samples per class")
        indices = indices[torch.randperm(len(indices), generator=generator)]
        count = max(1, min(len(indices) - 1, round(len(indices) * fraction)))
        test.append(indices[:count])
        train.append(indices[count:])
    return torch.cat(train), torch.cat(test)


def _fit_probe(x, labels, train, test, l2, max_iter):
    # Each layer gets its own optimizer, stopping tests and iteration budget.
    accuracies, raw_weights = [], []
    for layer in range(x.shape[1]):
        features = x[:, layer]
        mean = features[train].mean(0)
        scale = features[train].std(0, unbiased=False).clamp_min(1e-8)
        z = (features - mean) / scale
        weights = torch.zeros_like(mean, requires_grad=True)
        bias = torch.zeros((), dtype=x.dtype, requires_grad=True)
        optimizer = torch.optim.LBFGS(
            [weights, bias], max_iter=max_iter, line_search_fn="strong_wolfe",
            tolerance_grad=1e-9, tolerance_change=1e-12,
        )

        def closure(optimizer=optimizer, z=z, weights=weights, bias=bias):
            optimizer.zero_grad()
            logits = z[train] @ weights + bias
            loss = F.binary_cross_entropy_with_logits(logits, labels[train])
            loss = loss + l2 * weights.square().sum() / 2
            loss.backward()
            return loss

        with torch.enable_grad():
            optimizer.step(closure)
        raw_weights.append(weights.detach() / scale)
        prediction = (z[test] @ weights.detach() + bias.detach()) >= 0
        accuracies.append((prediction == labels[test].bool()).double().mean())
    return torch.stack(accuracies), torch.stack(raw_weights)


def linear_probe(
    pos: Array, neg: Array, directions: Array, *, seed: int = 0,
    test_fraction: float = 0.25, l2: float = 0.01, max_iter: int = 100,
) -> ProbeResult:
    """Stratified held-out logistic probe on all features, fitted in torch.

    L2 penalizes coefficients in train-standardized coordinates. Returned weights
    and their cosines use original activation coordinates. Splits are shared by
    all layers, with at least one train and test example from each class.
    """
    pos, neg = _activations(pos, neg)
    directions, single = _directions(directions)
    _compatible(pos, directions)
    _probe_options(test_fraction, l2, max_iter)
    labels = torch.cat((torch.ones(len(pos)), torch.zeros(len(neg)))).double()
    train, test = _split(labels, test_fraction, torch.Generator().manual_seed(seed))
    accuracy, weights = _fit_probe(torch.cat((pos, neg)), labels, train, test, l2, max_iter)
    cosine = (_unit(weights)[:, None] * _unit(directions)).sum(-1)
    return ProbeResult(accuracy, _restore(cosine, single), weights, train, test)


def _probe_options(fraction, l2, max_iter):
    if not 0 < fraction < 1 or not np.isfinite(l2) or l2 <= 0 or max_iter < 1:
        raise ValueError("require 0 < test_fraction < 1, positive finite l2 and max_iter")


def direction_norms(pos: Array, neg: Array, directions: Array) -> dict[str, torch.Tensor]:
    """Raw norms and ratios to the pooled, per-layer median residual norm.

    A zero median residual norm cannot define a relative dose and raises.
    """
    pos, neg = _activations(pos, neg)
    directions, single = _directions(directions)
    _compatible(pos, directions)
    median = torch.quantile(torch.cat((pos, neg)).norm(dim=-1), 0.5, dim=0)
    if (median == 0).any():
        raise ValueError("relative norm is undefined for zero median residual norm")
    raw = directions.norm(dim=-1)
    return {"norm": _restore(raw, single),
            "relative_norm": _restore(raw / median[:, None], single),
            "median_residual_norm": median}


def layer_cosine_matrix(directions: Array) -> torch.Tensor:
    directions, single = _directions(directions)
    unit = _unit(directions)
    matrix = torch.einsum("lkd,mkd->klm", unit, unit)
    return matrix[0] if single else matrix


def reference_cosines(directions: Array, references: Mapping[str, Array]) -> torch.Tensor:
    """Compare named global [d] or layer-specific [L, d] references in insertion order."""
    directions, single = _directions(directions)
    columns = []
    for reference in references.values():
        reference = _tensor(reference)
        if reference.shape == (directions.shape[-1],):
            reference = reference.expand(directions.shape[0], -1)
        if reference.shape != (directions.shape[0], directions.shape[-1]):
            raise ValueError("references must have shape [d] or [L, d]")
        columns.append((_unit(directions) * _unit(reference)[:, None]).sum(-1))
    result = (torch.stack(columns, -1) if columns else
              torch.empty((*directions.shape[:2], 0), dtype=torch.float64))
    return _restore(result, single)


@dataclass(frozen=True)
class Provenance:
    """Caller-supplied identifiers, never prompt text or model completions."""

    prompt_set: str
    token_position: str
    hook_site: str
    layer_numbering: str
    layer_indices: Sequence[int]
    n_pos: int
    n_neg: int
    directions_source: Literal["independent", "same_samples"]

    def validate(self, n_pos: int, n_neg: int, layers: int) -> None:
        if self.directions_source not in ("independent", "same_samples"):
            raise ValueError("directions_source must be independent or same_samples")
        if not all(isinstance(s, str) and s.strip() for s in
                   (self.prompt_set, self.token_position, self.hook_site, self.layer_numbering)):
            raise ValueError("all provenance identifiers must be nonempty strings")
        if (self.n_pos, self.n_neg) != (n_pos, n_neg):
            raise ValueError("provenance sample counts do not match activations")
        if (len(self.layer_indices) != layers or len(set(self.layer_indices)) != layers
                or any(not isinstance(i, Integral) or isinstance(i, bool) for i in self.layer_indices)):
            raise ValueError("layer_indices must contain one unique integer per layer")


def _lists(value: Any) -> Any:
    if isinstance(value, Integral) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, torch.Tensor):
        return value.tolist()
    if isinstance(value, dict):
        return {key: _lists(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_lists(item) for item in value]
    return value


@dataclass
class LayerReport:
    provenance: Provenance
    metrics: dict[str, torch.Tensor]
    nulls: dict[str, dict[str, dict[str, Any]]]
    reference_names: list[str]
    settings: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return _lists(asdict(self))

    def to_json(self, **kwargs: Any) -> str:
        return json.dumps(self.to_dict(), allow_nan=False, **kwargs)


def _geometry(pos, neg, directions, references):
    return {**direction_norms(pos, neg, directions),
            "layer_cosine": layer_cosine_matrix(directions),
            "reference_cosine": reference_cosines(directions, references)}


def _summary(samples, observed, *, permutations=False, inferential=True):
    result = {}
    for name, value in observed.items():
        if name not in samples[0]:
            reason = "label-invariant" if permutations else "direction-invariant"
            result[name] = {"applicable": False, "reason": reason}
            continue
        draws = torch.stack([sample[name] for sample in samples])
        entry = {"applicable": True, "mean": draws.mean(0),
                 "low": torch.quantile(draws, 0.025, dim=0) if value.numel() else value.clone(),
                 "high": torch.quantile(draws, 0.975, dim=0) if value.numel() else value.clone()}
        if permutations:
            # Accuracy tests improvement; AUROC/cosines test either orientation.
            if name == "auroc":
                extreme = (draws - 0.5).abs() >= (value - 0.5).abs()
            elif "cosine" in name:
                extreme = draws.abs() >= value.abs()
            else:
                extreme = draws >= value
            valid = inferential or name == "probe_accuracy"
            entry["inferential"] = valid
            entry["p_value"] = ((1 + extreme.double().sum(0)) / (len(samples) + 1)
                                if valid else None)
            if not valid:
                entry["reason"] = "not inferential: directions extracted from the same samples"
        result[name] = entry
    return result


def layer_report(
    pos: Array, neg: Array, directions: Array, *, provenance: Provenance,
    references: Mapping[str, Array] | None = None, seed: int = 0,
    n_random: int = 32, n_permutations: int = 32, test_fraction: float = 0.25,
    l2: float = 0.01, max_iter: int = 100,
) -> LayerReport:
    """Compute metrics, random unit-direction bands and label-permutation tests.

    Provenance must declare whether directions are independently supplied or
    extracted from these samples. For same-sample directions, AUROC and
    probe-cosine permutation summaries are descriptive: p-values are withheld
    and inferential is false. Probe accuracy tests the full-activation classifier
    independently of the supplied direction. Permuted probes refit train-only
    preprocessing and weights on a stratified split of each permutation; the
    same split RNG seed is used.
    No global RNG state is changed. Runtime scales with n_permutations probe fits.
    """
    pos, neg = _activations(pos, neg)
    canonical, single = _directions(directions)
    _compatible(pos, canonical)
    directions = canonical[:, 0] if single else canonical
    provenance.validate(len(pos), len(neg), pos.shape[1])
    if n_random < 1 or n_permutations < 1:
        raise ValueError("n_random and n_permutations must be positive")
    references = {} if references is None else references
    probe = linear_probe(pos, neg, directions, seed=seed, test_fraction=test_fraction,
                         l2=l2, max_iter=max_iter)
    metrics = {"auroc": projection_auroc(pos, neg, directions),
               "probe_accuracy": probe.accuracy, "probe_cosine": probe.direction_cosine,
               **_geometry(pos, neg, directions, references)}
    generator = torch.Generator().manual_seed(seed)
    permutation_generator = torch.Generator().manual_seed(seed + 1)
    random_samples, shuffled_samples = [], []
    x = torch.cat((pos, neg))
    for _ in range(n_random):
        random = _unit(torch.randn(directions.shape, dtype=torch.float64, generator=generator))
        cosine = (_unit(probe.weights)[:, None] * _directions(random)[0]).sum(-1)
        random_samples.append({"auroc": projection_auroc(pos, neg, random),
                               "probe_cosine": _restore(cosine, single),
                               **{key: value for key, value in
                                  _geometry(pos, neg, random, references).items()
                                  if key != "median_residual_norm"}})
    for _ in range(n_permutations):
        order = torch.randperm(len(x), generator=permutation_generator)
        p, n = x[order[:len(pos)]], x[order[len(pos):]]
        shuffled_probe = linear_probe(p, n, directions, seed=seed, test_fraction=test_fraction,
                                      l2=l2, max_iter=max_iter)
        shuffled_samples.append({"auroc": projection_auroc(p, n, directions),
                                 "probe_accuracy": shuffled_probe.accuracy,
                                 "probe_cosine": shuffled_probe.direction_cosine})
    return LayerReport(
        provenance, metrics,
        {"random_direction": _summary(random_samples, metrics),
         "shuffled_labels": _summary(
             shuffled_samples, metrics, permutations=True,
             inferential=provenance.directions_source == "independent")},
        list(references),
        {"seed": seed, "n_random": n_random, "n_permutations": n_permutations,
         "test_fraction": test_fraction, "l2": l2, "max_iter": max_iter,
         "probe_fit": "separate optimizer per layer",
         "probe_train_indices": probe.train_indices.tolist(),
         "probe_test_indices": probe.test_indices.tolist(),
         "band_quantiles": [0.025, 0.975], "permutation_hypothesis": "fixed directions"},
    )
