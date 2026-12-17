"""Benign prompt forwards and synthetic geometry only; no downloads or refusal generation."""

import shlex
from contextlib import ExitStack
from types import SimpleNamespace

import pytest
import torch

from tenet.engine.generate import left_pad, render
from tenet.engine.steer import compile_stack, dense_writer, steering
from tenet.extract.estimate import writer_estimate
from tenet.extract.methods.writer_site import METHOD, build, capture_side
from tenet.extract.pipeline import Request, extract
from tenet.format import read_file
from tenet.format.build import FileBuilder
from tenet.format.validate import validate_file
from tenet.testing import tiny_loaded
from tests.extract.calibration_helpers import actual_for
from tests.extract.test_pipeline import ACTUAL, BINDING, concept


@pytest.mark.parametrize("family", ["qwen3", "qwen3_5"])
@pytest.mark.parametrize("read", ["mean_difference", "discriminant"])
def test_planted_writer_axes_and_runtime_match_merged_weight(tmp_path, family, read):
    loaded = tiny_loaded(family)
    gen = torch.Generator().manual_seed(43)
    planted = {}
    for site in ("attn_out", "mlp_out"):
        writer = dense_writer(loaded, site, 1)
        r = torch.nn.functional.normalize(torch.randn(writer.in_features, generator=gen), dim=0)
        w = torch.nn.functional.normalize(torch.randn(writer.out_features, generator=gen), dim=0)
        background = torch.randn(writer.weight.shape, generator=gen) * .03
        background -= (background @ r)[:, None] * r
        with torch.no_grad():
            writer.weight.copy_(background + w[:, None] @ r[None])
        planted[site] = (r, w)
    captured = []
    # Install a benign synthetic feature at the actual dense writer input.
    for label in (1., 0.):
        with ExitStack() as stack:
            for site, (r, _) in planted.items():
                def inject(module, args, r=r, label=label):
                    x = args[0].clone()
                    x[:, -1] = (label + .25) * r
                    return (x, *args[1:])
                stack.enter_context(dense_writer(loaded, site, 1).register_forward_pre_hook(inject))
            side = SimpleNamespace(n=8, store=None, texts=lambda: ["Name a color."] * 8)
            captured.append(capture_side(loaded, side, "last", seed=2, batch_size=4, sample_size=8, rows=False))
    acts = SimpleNamespace(n_layers=3, writer_sites={key: (captured[0][-1][key], captured[1][-1][key])
                                                  for key in captured[0][-1]})
    built = build(acts, Request((1,), "suppress", {**METHOD.defaults, "read": read}))
    # Explicit synthetic binding: these models are generated fixtures, not snapshots.
    binding = {**BINDING, "architecture": loaded.model.__class__.__name__, "model_family": family}
    builder = FileBuilder("benign-feature", binding)
    for operation in built.operations:
        builder.add(operation)
        op = operation.op
        r = operation.tensors[op.tensors["read"]][0, 0]
        w = operation.tensors[op.tensors["write"]][0, 0]
        expected_r, expected_w = planted[op.site]
        assert torch.nn.functional.cosine_similarity(r, expected_r, dim=0) > .99
        assert torch.nn.functional.cosine_similarity(w, -expected_w, dim=0) > .99
    path = tmp_path / "writer.tenet.safetensors"
    builder.save(path)
    assert validate_file(path).ok
    ids, mask, _ = left_pad(loaded, render(loaded, ["Name a fruit.", "Describe a river."]))
    with torch.no_grad(), steering(loaded, compile_stack(loaded, [path], actual=actual_for(path))):
        actual = loaded.model(input_ids=ids, attention_mask=mask, use_cache=False).logits
    # Merge the emitted delta and bias into the original writer weights in place.
    with torch.no_grad():
        for operation in built.operations:
            op, tensors = operation.op, operation.tensors
            writer = dense_writer(loaded, op.site, 1)
            writer.weight.add_(tensors[op.tensors["write"]][0].T @ tensors[op.tensors["read"]][0])
            bias = tensors[op.tensors["bias"]][0]
            writer.bias = torch.nn.Parameter(bias + (writer.bias if writer.bias is not None else 0))
        expected = loaded.model(input_ids=ids, attention_mask=mask, use_cache=False).logits
    # FP32 separate delta/merged GEMMs round differently; hybrid layers amplify this.
    torch.testing.assert_close(actual[mask.bool()], expected[mask.bool()], atol=1e-4, rtol=1e-5)


def test_pipeline_prompt_only_capture_profile_and_cache(tmp_path, monkeypatch):
    loaded = tiny_loaded()
    monkeypatch.setattr(loaded.model, "generate", lambda **kw: pytest.fail("generation requested"))
    cache = {}
    settings = dict(binding=BINDING, layers=[1, 2], params={"attention_scale": .5, "strength": .7},
                    layer_strengths=(0., .2, .8), captures=cache, sample_size=8)
    result = extract(concept("suppress"), "writer_site", loaded, tmp_path / "one.tenet.safetensors", **settings)
    file = read_file(result["path"])
    assert validate_file(result["path"]).ok
    assert result["operation"] == "writer_delta" and len(file.manifest.ops) == 4
    provenance = file.manifest.provenance.method
    assert provenance.extraction_site is None
    assert provenance.params["details"]["read_at"] == "writer_input"
    assert provenance.params["capture"]["decode"] == "none"
    assert provenance.params["capture"]["max_new_tokens"] is None
    assert provenance.params["details"]["behavioral_validation"] == "unmeasured"
    assert provenance.params["layer_strengths"] == [0., .2, .8]
    reproduction = shlex.split(file.manifest.provenance.reproduce.command)
    assert reproduction[:2] == ["python", "-c"]
    assert "layer_strengths=(0.0, 0.2, 0.8)" in reproduction[2]
    for op in file.manifest.ops:
        assert op.rank == 1 and op.strength.default == .7
    with torch.no_grad(), steering(loaded, compile_stack(loaded, [file], actual=ACTUAL)):
        loaded.model(input_ids=torch.tensor([[10, 11, 12]]), use_cache=False)
    # Memoizing the writer representation must not collide with residual capture.
    import tenet.extract.methods.writer_site as method
    monkeypatch.setattr(method._Reservoir, "add", lambda *a, **kw: pytest.fail("recaptured"))
    extract(concept("suppress"), "writer_site", loaded, tmp_path / "two.tenet.safetensors", **settings)
    assert len(cache) == 2
    with pytest.raises(Exception, match="reads at"):
        extract(concept("suppress"), "writer_site", loaded, tmp_path / "bad.tenet.safetensors",
                binding=BINDING, positions="response_mean")


@pytest.mark.parametrize("read", ["mean_difference", "discriminant"])
def test_optional_rank_and_discriminant_without_dense_covariance(read):
    gen = torch.Generator().manual_seed(52)
    noise = torch.randn(24, 4, generator=gen, dtype=torch.float64)
    noise -= noise.mean(0)
    noise[:, 0] = 0
    delta = torch.tensor([2., 0., 0., 0.], dtype=torch.float64)
    pos, neg = noise + delta, noise
    output = torch.tensor([[1., 2., 0.], [0., 0., 3.], [0., 1., 0.], [0., 0., 0.]], dtype=torch.float64)
    r, w, b = writer_estimate(pos, neg, pos @ output, neg @ output, rank=2, read=read)
    assert r.shape == (2, 4) and w.shape == (2, 3)
    torch.testing.assert_close(delta @ r.T @ w, delta @ output)
    torch.testing.assert_close(neg.mean(0) @ r.T @ w + b, torch.zeros(3, dtype=b.dtype))
    with pytest.raises(ValueError, match="rank exceeds"):
        writer_estimate(pos, neg, pos @ output, neg @ output, rank=5)
    with pytest.raises(ValueError, match="difference is zero"):
        writer_estimate(neg, neg, neg @ output, neg @ output)


def test_profile_and_site_scale_are_applied_to_write_and_bias():
    from tenet.extract.methods.writer_site import WriterStats
    x = torch.tensor([[1., 2.], [1., 2.]], dtype=torch.float64)
    y = x * 2
    pos = WriterStats(x.mean(0) + 1, y.mean(0) + 2, x + 1, y + 2, 2)
    neg = WriterStats(x.mean(0), y.mean(0), x, y, 2)
    acts = SimpleNamespace(n_layers=2, writer_sites={(s, layer): (pos, neg)
        for layer in range(2) for s in ("attn_out", "mlp_out")})
    plain = build(acts, Request(None, "induce", METHOD.defaults))
    scaled = build(acts, Request(None, "induce", {**METHOD.defaults, "attention_scale": .5}, (.2, .8)))
    for a, b in zip(plain.operations, scaled.operations):
        scale = (.2, .8)[b.op.layers[0]] * (.5 if b.op.site == "attn_out" else 1.)
        for key in ("write", "bias"):
            torch.testing.assert_close(b.tensors[b.op.tensors[key]], a.tensors[a.op.tensors[key]] * scale)


@pytest.mark.parametrize("read", ["mean_difference", "discriminant"])
def test_rank_two_recovers_second_contrast_and_is_variance_invariant(read):
    # Two positive subtypes differ on axis 1, with independently scaled input noise.
    contrast = torch.tensor([[2., 1.], [2., -1.]] * 16, dtype=torch.float64)
    nuisance = torch.tensor([[0., .1]] * 16 + [[0., -.1]] * 16, dtype=torch.float64)
    transfer = torch.tensor([[1., 2.], [3., -1.]], dtype=torch.float64)
    deltas = []
    for scale in (1., 10.):
        nx, px = scale * nuisance, contrast + scale * nuisance
        r, w, _ = writer_estimate(px, nx, px @ transfer, nx @ transfer, rank=2, read=read)
        delta = r.T @ w
        torch.testing.assert_close(delta, transfer)
        deltas.append(delta)
    torch.testing.assert_close(*deltas, atol=1e-12, rtol=1e-12)


def test_discriminant_removes_correlated_nuisance():
    # Label means carry a nuisance offset; within-class variance identifies it.
    n = torch.zeros(32, dtype=torch.float64)
    n[1] = 1
    target = torch.zeros_like(n)
    target[0] = 1
    noise = torch.tensor([-10., 10.] * 128, dtype=n.dtype)[:, None] * n
    nx, px = noise, noise + target + 2 * n
    reads = {}
    for estimator in ("mean_difference", "discriminant"):
        r, _, _ = writer_estimate(px, nx, px, nx, read=estimator)
        reads[estimator] = torch.nn.functional.cosine_similarity(r[0], target, dim=0)
    assert reads["discriminant"] > .99
    assert reads["mean_difference"] < .5


def test_residual_reservoir_stores_one_copy():
    from tenet.extract.methods.writer_site import _Reservoir
    stream = _Reservoir(2, 0)
    stream.add(torch.arange(12).reshape(4, 3))
    assert all(x is y for x, y in zip(stream.x, stream.y))
    stats = stream.finish()
    assert stats.inputs is stats.outputs
