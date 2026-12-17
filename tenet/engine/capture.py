"""Bounded activation capture. No prompt or continuation text is persisted.

Covariance uses centered Frequent Directions: Welford correction rows feed a
2r-row sketch. ``covariance_error`` bounds spectral error of the returned
sample covariance (including the final rank truncation). Norm medians use the
a separate capped, uniform scalar reservoir; they are estimates once
count exceeds capacity. ``full_dump=True`` explicitly opts out of bounded storage.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import operator
import random
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from tenet.ops.positions import parse_selector

from .generate import generate, left_pad, render
from .sites import register_site_hook

_NORM_CAPACITY = 100_000


def _tensor_digest(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


@dataclass
class CaptureStats:
    """One (site, zero-based layer, slot); covariance = V.T @ diag(values) @ V.

    Sample ids are input ordinals, hashes identify prompts, and integer labels
    are caller-supplied probe targets (-1 means unlabelled). Samples stay aligned
    with all three. Full dumps, when requested, have their own aligned ids/labels.
    """

    count: int
    mean: torch.Tensor
    covariance_vectors: torch.Tensor
    covariance_values: torch.Tensor
    covariance_error: float
    samples: torch.Tensor
    sample_ids: torch.Tensor
    sample_hashes: list[str]
    labels: torch.Tensor
    median_norm: float | None
    median_is_estimate: bool
    full: torch.Tensor | None = None
    full_ids: torch.Tensor | None = None
    full_labels: torch.Tensor | None = None


@dataclass
class CaptureResult:
    """Statistics keyed by ``(site, layer, slot)`` and safe JSON provenance."""

    stats: dict[tuple[str, int, int], CaptureStats]
    residual_norms: dict[int, float | None]
    provenance: dict

    def save(self, path):
        """Write safetensors and ``<path>.json``. Neither contains prompt text."""
        path = Path(path)
        tensors, entries = {}, []
        for i, (key, stat) in enumerate(self.stats.items()):
            entry = dict(
                key=list(key),
                count=stat.count,
                covariance_error=stat.covariance_error,
                sample_hashes=stat.sample_hashes,
                median_norm=stat.median_norm,
                median_is_estimate=stat.median_is_estimate,
                tensors=[],
            )
            for field in (
                "mean",
                "covariance_vectors",
                "covariance_values",
                "samples",
                "sample_ids",
                "labels",
                "full",
                "full_ids",
                "full_labels",
            ):
                value = getattr(stat, field)
                if value is not None:
                    tensors[f"{i}.{field}"] = value.contiguous()
                    entry["tensors"].append(field)
            entries.append(entry)
        save_file(tensors, str(path))
        sidecar = dict(
            version=1, tensor_sha256=_tensor_digest(path), stats=entries,
            residual_norms=self.residual_norms, provenance=self.provenance
        )
        Path(str(path) + ".json").write_text(json.dumps(sidecar, indent=2) + "\n")

    @classmethod
    def load(cls, path):
        path = Path(path)
        meta = json.loads(Path(str(path) + ".json").read_text())
        if meta["version"] != 1:
            raise ValueError("unsupported capture version")
        if meta.get("tensor_sha256") != _tensor_digest(path):
            raise ValueError("capture tensor sha256 mismatch")
        tensors, stats = load_file(str(path)), {}
        for i, entry in enumerate(meta["stats"]):
            entry = dict(entry)
            key = tuple(entry.pop("key"))
            fields = entry.pop("tensors")
            stats[key] = CaptureStats(**entry, **{f: tensors[f"{i}.{f}"] for f in fields})
        return cls(
            stats, {int(k): v for k, v in meta["residual_norms"].items()}, meta["provenance"]
        )


class _Stream:
    """O((rank + capacity) * dimension) storage, independent of observation count."""

    def __init__(self, dimension, rank, capacity, seed, full_dump):
        self.rank = min(rank, dimension)
        self.capacity = capacity
        self.rng = random.Random(seed)
        self.count = 0
        self.mean = torch.zeros(dimension, dtype=torch.float64)
        self.sketch = torch.empty((0, dimension), dtype=torch.float64)
        self.discarded = 0.0
        self.samples, self.ids, self.hashes, self.labels = [], [], [], []
        self.full = [] if full_dump else None
        self.full_ids, self.full_labels = [], []

    def add(self, value, index, digest, label):
        x = value.detach().cpu().double().clone()  # MPS has no float64: move, then cast
        self.count += 1
        delta = x - self.mean
        self.mean += delta / self.count
        if self.count > 1:
            row = delta * math.sqrt((self.count - 1) / self.count)
            self.sketch = torch.cat((self.sketch, row[None]))
            if len(self.sketch) >= 2 * self.rank:
                _, s, v = torch.linalg.svd(self.sketch, full_matrices=False)
                loss = s[self.rank].square().item() if len(s) > self.rank else 0.0
                self.discarded += loss
                self.sketch = (s[: self.rank].square() - loss).clamp_min(0).sqrt()[:, None] * v[
                    : self.rank
                ]
        slot = self.count - 1 if self.count <= self.capacity else self.rng.randrange(self.count)
        if slot < self.capacity:
            if slot == len(self.samples):
                self.samples.append(x)
                self.ids.append(index)
                self.hashes.append(digest)
                self.labels.append(label)
            else:
                self.samples[slot], self.ids[slot] = x, index
                self.hashes[slot], self.labels[slot] = digest, label
        if self.full is not None:
            self.full.append(x)
            self.full_ids.append(index)
            self.full_labels.append(label)

    def finish(self):
        _, s, v = torch.linalg.svd(self.sketch, full_matrices=False)
        denom = max(self.count - 1, 1)
        extra = s[self.rank].square().item() if len(s) > self.rank else 0.0
        samples = (
            torch.stack(self.samples) if self.samples else self.mean.new_empty((0, len(self.mean)))
        )
        norms = samples.norm(dim=-1)
        median = float(norms.quantile(0.5)) if len(norms) else None
        return CaptureStats(
            self.count,
            self.mean,
            v[: self.rank],
            s[: self.rank].square() / denom,
            (self.discarded + extra) / denom,
            samples,
            torch.tensor(self.ids, dtype=torch.long),
            self.hashes,
            torch.tensor(self.labels, dtype=torch.long),
            median,
            self.count > self.capacity,
            torch.stack(self.full) if self.full else None,
            torch.tensor(self.full_ids, dtype=torch.long) if self.full is not None else None,
            torch.tensor(self.full_labels, dtype=torch.long) if self.full is not None else None,
        )


def _tail(loaded, prompt, text, system, thinking):
    """Find suffix tokens wholly after final user content, never exposing its tokens."""
    messages = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt
    if not messages or messages[-1].get("role") != "user":
        raise ValueError("template_tail requires a final user turn")
    content = messages[-1]["content"]
    if not isinstance(content, str):
        raise ValueError("template_tail requires text content")
    marker = "TENET_CAPTURE_CONTENT_BOUNDARY_2d689c"
    replaced = [*messages[:-1], {**messages[-1], "content": marker}]
    template = render(loaded, [replaced], system=system, thinking=thinking)[0]
    if template.count(marker) != 1:
        raise ValueError("cannot locate user content in chat template")
    prefix, suffix = template.split(marker)
    if text != prefix + content + suffix:
        raise ValueError("chat template transforms user content; tail boundary is ambiguous")
    encoded = loaded.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    boundary = len(prefix) + len(content)
    indices = [i for i, (a, b) in enumerate(encoded["offset_mapping"]) if a >= boundary and b > a]
    if not indices:
        raise ValueError("chat template has no tokens after user content")
    tokens = loaded.tokenizer.convert_ids_to_tokens([encoded["input_ids"][i] for i in indices])
    return indices, tokens


@torch.no_grad()
def capture(
    loaded,
    prompts,
    *,
    sites=("resid_post",),
    layers=None,
    positions="template_tail",
    system=None,
    thinking=False,
    batch_size=8,
    steering=None,
    rank=16,
    sample_size=128,
    seed=0,
    full_dump=False,
    labels=None,
    max_new_tokens=16,
) -> CaptureResult:
    """Capture a stream of prompts with bounded statistics for every position slot.

    ``last`` and ``template_tail`` slots count from the end of each prompt (-1
    is last). Explicit selectors with negative indices or bounds use end-relative
    slots; non-negative selectors use absolute logical prompt indices. Unbounded
    selectors are rejected. Generated selectors require ``response_mean`` instead.

    ``response_mean`` averages up to ``max_new_tokens`` forwarded continuation
    tokens per prompt, excluding EOS. Generation requests one lookahead token
    so the final sampled token has an activation. A prompt producing EOS first
    contributes no response sample. No continuation text or tokens are retained.
    Norm medians aggregate selected residual-post vectors per layer, with a
    capped reservoir; provenance records whether these are estimates.
    """
    if batch_size < 1 or rank < 1 or sample_size < 1 or max_new_tokens < 1:
        raise ValueError("batch_size, rank, sample_size and max_new_tokens must be positive")
    layers = tuple(range(len(loaded.blocks))) if layers is None else tuple(layers)
    sites = tuple(sites)
    if not sites or not layers or len(set(sites)) != len(sites) or len(set(layers)) != len(layers):
        raise ValueError("sites and layers must be nonempty and unique")
    selector = None
    if positions not in {"template_tail", "last", "response_mean"}:
        selector = parse_selector(positions)
        if selector.region in {"generated", "sampled"} or (
            selector.offset is not None and selector.offset > 0
        ):
            raise ValueError("generated positions require response_mean")
        bounds = selector.bounds
        if selector.region == "all" or (
            selector.index is None and selector.offset is None and (
                bounds is None or not (
                    (bounds[0] is not None and bounds[0] < 0)
                    or (bounds[1] is not None and bounds[1] >= 0)
                )
            )
        ):
            raise ValueError("capture requires a bounded position selector")
    relative = selector is not None and (
        selector.offset is not None
        or (selector.index is not None and selector.index < 0)
        or any(b is not None and b < 0 for b in (selector.bounds or ()))
    )
    if isinstance(steering, list) and not hasattr(prompts, "__len__"):
        raise ValueError("per-row steering requires a sized prompt sequence")
    if isinstance(steering, list) and len(steering) != len(prompts):
        raise ValueError("per-row steering length must match prompts")
    streams, norms = {}, {}
    prompt_hash = hashlib.sha256()
    n = 0
    tail_definitions = {}
    iterator = iter(prompts)
    label_iter = iter(labels) if labels is not None else None
    missing = object()

    def run_chunk(chunk, n):
        texts = render(loaded, chunk, system=system, thinking=thinking)
        _, _, lengths = left_pad(loaded, texts)
        hashes, targets, selections = [], [], []
        for prompt, text, length in zip(chunk, texts, lengths):
            digest = hashlib.sha256(
                json.dumps(prompt, sort_keys=True, ensure_ascii=False).encode()
            ).hexdigest()
            hashes.append(digest)
            prompt_hash.update(bytes.fromhex(digest))
            target = next(label_iter, None) if label_iter is not None else -1
            try:
                if isinstance(target, bool) or getattr(target, "dtype", None) == torch.bool:
                    raise TypeError
                target = operator.index(target)
            except TypeError:
                raise ValueError("labels must contain one integer per prompt") from None
            targets.append(target)
            if positions == "template_tail":
                indices, tokens = _tail(loaded, prompt, text, system, thinking)
                # Suffix strings are structural tokens only, never user tokens.
                definition = json.dumps(tokens)
                tail_definitions[definition] = dict(count=len(tokens), tokens=tokens)
                selections.append([(i, i - length) for i in indices])
            elif positions == "last":
                selections.append([(length - 1, -1)])
            elif selector is not None:
                indices = selector.mask(length, length).nonzero().flatten().tolist()
                selections.append([(i, i - length if relative else i) for i in indices])
            else:
                selections.append([])
        sums, response_counts = {}, {}
        steps = {}
        active = [True] * len(chunk)
        stops = set(loaded.adapter.stop_token_ids(loaded.tokenizer))
        handles = ExitStack()

        def add_norm(layer, row, vector):
            if layer not in norms:
                norms[layer] = _Stream(1, 1, _NORM_CAPACITY, seed, False)
            norms[layer].add(
                vector.float().norm().reshape(1), n + row, hashes[row], targets[row]
            )

        def add(site, layer, slot, row, vector):
            key = site, layer, slot
            if site in sites:
                if key not in streams:
                    streams[key] = _Stream(vector.numel(), rank, sample_size, seed, full_dump)
                stream = streams[key]
                stream.add(vector, n + row, hashes[row], targets[row])
            if site == "resid_post" and positions != "response_mean":
                add_norm(layer, row, vector)

        def hook(site, layer, tensor):
            step = steps.get((site, layer), 0)
            steps[site, layer] = step + 1
            if positions == "response_mean":
                if step == 0:
                    return
                for row in range(len(chunk)):
                    if active[row] and step <= max_new_tokens:
                        key = site, layer, row
                        vector = tensor[row, -1].detach().cpu().double()
                        if site == "resid_post":
                            add_norm(layer, row, vector)
                        sums[key] = sums.get(key, torch.zeros_like(vector)) + vector
                        response_counts[key] = response_counts.get(key, 0) + 1
            elif step == 0:
                for row, selection in enumerate(selections):
                    offset = tensor.shape[1] - lengths[row]
                    for index, slot in selection:
                        add(site, layer, slot, row, tensor[row, offset + index])

        forwards = 0

        def track_tokens(module, args, kwargs):
            nonlocal forwards
            forwards += 1
            if positions != "response_mean" or forwards == 1:
                return
            ids = kwargs.get("input_ids")
            if ids is None or ids.ndim != 2 or ids.shape != (len(chunk), 1):
                raise ValueError("response_mean decode requires single-token input_ids keyword")
            for row, token in enumerate(ids[:, -1].tolist()):
                if token in stops:
                    active[row] = False

        def install(module, args):
            # Install after generate has entered its steering context. Capture then
            # observes the steered value even when both hooks share a site.
            if installed[0]:
                return
            installed[0] = True
            for site in dict.fromkeys((*sites, "resid_post")):
                for layer in layers:
                    handles.enter_context(
                        register_site_hook(
                            loaded,
                            site,
                            layer,
                            lambda t, s=site, layer_id=layer: hook(s, layer_id, t),
                        )
                    )

        installed = [False]
        try:
            with handles:
                handles.enter_context(loaded.model.register_forward_pre_hook(install))
                handles.enter_context(
                    loaded.model.register_forward_pre_hook(track_tokens, with_kwargs=True)
                )
                kwargs = dict(
                    system=system,
                    thinking=thinking,
                    batch_size=len(chunk),
                    seed=seed,
                    max_new_tokens=max_new_tokens + 1 if positions == "response_mean" else 1,
                )
                if steering is not None:
                    kwargs["steering"] = (
                        steering[n : n + len(chunk)] if isinstance(steering, list) else steering
                    )
                generate(loaded, chunk, **kwargs)
        finally:
            handles.close()
        for (site, layer, row), total in sums.items():
            add(site, layer, 0, row, total / response_counts[site, layer, row])

    while chunk := list(itertools.islice(iterator, batch_size)):
        run_chunk(chunk, n)
        n += len(chunk)
    if label_iter is not None and next(label_iter, missing) is not missing:
        raise ValueError("labels must contain one integer per prompt")
    norm_results = {layer: stream.finish() for layer, stream in norms.items()}
    provenance = dict(
        prompt_set_hash=prompt_hash.hexdigest(),
        n=n,
        positions=positions,
        sites=list(sites),
        layers=list(layers),
        layer_numbering="zero-based decoder blocks",
        model_repo=loaded.spec.hf_repo,
        model_revision=loaded.spec.revision,
        dtype=str(loaded.dtype),
        device=str(loaded.device),
        seed=seed,
        rank=rank,
        sample_size=sample_size,
        residual_norm_capacity=_NORM_CAPACITY,
        batch_size=batch_size,
        thinking=thinking,
        system_hash=hashlib.sha256(system.encode()).hexdigest() if system is not None else None,
        full_dump=full_dump,
        steered=steering is not None,
        template_tails=list(tail_definitions.values()),
        max_new_tokens=max_new_tokens if positions == "response_mean" else None,
        residual_median_is_estimate={
            str(layer): s.median_is_estimate for layer, s in norm_results.items()
        },
    )
    return CaptureResult(
        {k: s.finish() for k, s in streams.items()},
        {layer: s.median_norm for layer, s in norm_results.items()},
        provenance,
    )
