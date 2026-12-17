"""Direct contrastive extraction at dense writer inputs and outputs; no checkpoint diff."""

import itertools
import math
import random
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass

import torch

from tenet.engine.generate import left_pad, render
from tenet.engine.sites import register_site_hook
from tenet.engine.steer import dense_writer
from tenet.extract.estimate import writer_estimate
from tenet.extract.pipeline import Built, ExtractError, Method
from tenet.extract.search import Parameter
from tenet.format.build import writer_delta


@dataclass(frozen=True)
class WriterStats:
    input_mean: torch.Tensor
    output_mean: torch.Tensor
    inputs: torch.Tensor
    outputs: torch.Tensor
    count: int


class _Reservoir:
    def __init__(self, capacity, seed):
        self.capacity, self.rng, self.count = capacity, random.Random(seed), 0
        self.x, self.y = [], []

    def add(self, x, y=None):
        single = y is None
        x = x.detach().cpu().double()
        for a, b in zip(x, x if single else y.detach().cpu().double()):
            self.count += 1
            if self.count == 1:
                self.mx, self.my = torch.zeros_like(a), torch.zeros_like(b)
            self.mx += (a - self.mx) / self.count
            self.my += (b - self.my) / self.count
            slot = self.count - 1 if self.count <= self.capacity else self.rng.randrange(self.count)
            if slot < self.capacity:
                if slot == len(self.x):
                    self.x.append(a.clone())
                    self.y.append(self.x[-1] if single else b.clone())
                else:
                    self.x[slot] = a.clone()
                    self.y[slot] = self.x[slot] if single else b.clone()

    def finish(self):
        x = torch.stack(self.x)
        return WriterStats(self.mx, self.my, x, x if self.y[0] is self.x[0] else torch.stack(self.y), self.count)


@torch.no_grad()
def capture_side(loaded, side, positions, *, seed, batch_size, sample_size, rows):
    """Prompt-only forwards, one bounded aligned reservoir per writer; no generation."""
    if positions != "last" or batch_size < 1 or sample_size < 2:
        raise ValueError("writer capture needs last position, positive batch size and sample_size >= 2")
    writers = {(site, layer): _Reservoir(sample_size, seed)
               for layer in range(len(loaded.blocks)) for site in ("attn_out", "mlp_out")}
    residuals = [_Reservoir(sample_size, seed) for _ in loaded.blocks]
    training = loaded.model.training
    loaded.model.eval()
    try:
        with ExitStack() as stack:
            for (site, layer), stream in writers.items():
                def hook(module, args, kwargs, output, stream=stream):
                    x = args[0] if args else kwargs["input"]
                    stream.add(x[:, -1], output[:, -1])
                stack.enter_context(dense_writer(loaded, site, layer).register_forward_hook(hook, with_kwargs=True))
            for layer, stream in enumerate(residuals):
                def resid(t, stream=stream):
                    stream.add(t[:, -1])
                stack.enter_context(register_site_hook(loaded, "resid_post", layer, resid))
            with side.store.unsealed(purpose="extraction") if side.store else nullcontext():
                iterator = iter(side.texts())
                while chunk := list(itertools.islice(iterator, batch_size)):
                    ids, mask, _ = left_pad(loaded, render(loaded, chunk, thinking=False))
                    position_ids = (mask.cumsum(-1) - 1).masked_fill(mask == 0, 0)
                    loaded.model(input_ids=ids, attention_mask=mask, position_ids=position_ids, use_cache=False)
        if any(s.count != side.n for s in (*writers.values(), *residuals)):
            raise ExtractError("writer capture count does not match side membership")
        stats = [s.finish() for s in residuals]
        provenance = {"dtype": str(loaded.dtype), "template_tails": [], "max_new_tokens": None}
        return (torch.stack([s.input_mean for s in stats]), torch.stack([s.inputs for s in stats], 1),
                None, side.n, side.n > sample_size, provenance,
                {key: stream.finish() for key, stream in writers.items()})
    finally:
        loaded.model.train(training)


def build(acts, req):
    p = req.params
    rank, read = p["rank"], p["read"]
    scales = {site: float(p[key]) for site, key in (("attn_out", "attention_scale"), ("mlp_out", "mlp_scale"))}
    if (type(rank) is not int or rank < 1 or read not in ("mean_difference", "discriminant")
            or any(not math.isfinite(x) or x < 0 for x in (*scales.values(), float(p["strength"])))):
        raise ValueError("invalid writer rank, estimator or scale")
    layers = list(req.layers or range(acts.n_layers))
    profile = req.layer_strengths or (1.,) * acts.n_layers
    if len(profile) != acts.n_layers or any(not math.isfinite(v) or v < 0 for v in profile):
        raise ValueError("invalid writer layer strength profile")
    ops = []
    for layer in layers:
        for site in scales:
            if (site, layer) not in acts.writer_sites:
                raise ExtractError(f"missing writer input/output capture at {site}:{layer}")
            pos, neg = acts.writer_sites[site, layer]
            r, w, b = writer_estimate(pos.inputs, neg.inputs, pos.outputs, neg.outputs,
                means=(pos.input_mean, neg.input_mean, pos.output_mean, neg.output_mean), rank=rank, read=read)
            scale = profile[layer] * scales[site] * (1 if req.intent == "induce" else -1)
            ops.append(writer_delta(f"writer-{site}-{layer}", [layer], r[None].float(),
                (w * scale)[None].float(), (b * scale)[None].float(), site=site,
                strength={"default": p["strength"], "min": 0., "max": max(2., p["strength"])},
                apply={"positions": "all"}))
    return Built(ops, layers, {"read": read, "rank": rank, "layer_strengths": list(profile),
        "site_scales": scales, "centering": "negative writer-input mean",
        "extra_modes": "positive-minus-negative principal modes with least-squares writes",
        "extraction_sites": ["attn_out", "mlp_out"], "read_at": "writer_input", "write_at": "writer_output",
        "behavioral_validation": "unmeasured"})


METHOD = Method("writer_site", "writer_delta", "Contrastive writer-local class means and OAS discriminant",
    {"rank": Parameter("int", 1, 4), "read": Parameter("categorical", choices=("mean_difference", "discriminant")),
     "attention_scale": Parameter("float", 0., 2.), "mlp_scale": Parameter("float", 0., 2.),
     "strength": Parameter("float", 0., 2.)},
    {"rank": 1, "read": "mean_difference", "attention_scale": 1., "mlp_scale": 1., "strength": 1.},
    build, capture_side=capture_side, extraction_site=None)
COMPONENT = METHOD.component
