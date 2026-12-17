"""Only benign prompts; every model is a tiny offline random-weight fixture."""

import importlib
import json

import numpy as np
import pytest
import torch

from tenet.engine.capture import CaptureResult, _Stream, capture
from tenet.engine.generate import generate, left_pad, render
from tenet.engine.sites import register_site_hook
from tenet.testing import tiny_loaded

PROMPTS = ["Hi", "Name a fruit.", "Describe the sky", "Write a poem about rivers."]


@pytest.fixture(scope="module")
def loaded():
    return tiny_loaded(n_layers=2)


def covariance(stat):
    return stat.covariance_vectors.T @ torch.diag(stat.covariance_values) @ stat.covariance_vectors


@pytest.mark.parametrize("family", ["qwen3", "qwen3_5"])
def test_means_covariance_and_norms_match_brute_force(family):
    loaded = tiny_loaded(family, n_layers=2)
    texts = render(loaded, PROMPTS)
    ids, mask, lengths = left_pad(loaded, texts)
    expected = []
    with register_site_hook(loaded, "resid_post", 1, lambda t: expected.append(t[:, -1].double())):
        with torch.no_grad():
            loaded.model(
                input_ids=ids, attention_mask=mask, position_ids=mask.cumsum(-1).sub(1).clamp_min(0)
            )
    x = expected[0]
    result = capture(loaded, PROMPTS, layers=[1], positions="last", rank=64, full_dump=True)
    stat = result.stats["resid_post", 1, -1]
    assert stat.count == len(lengths)
    torch.testing.assert_close(stat.mean, x.mean(0), atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(covariance(stat), torch.cov(x.T), atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(stat.full, x, atol=1e-6, rtol=1e-5)
    assert result.residual_norms[1] == pytest.approx(x.norm(dim=-1).quantile(0.5).item())
    assert not stat.median_is_estimate


def test_frequent_directions_error_and_bounded_storage():
    gen = torch.Generator().manual_seed(42)
    # Exact when the centered data have rank <= the requested rank.
    low = torch.randn(300, 3, generator=gen, dtype=torch.float64)
    low = low @ torch.randn(3, 12, generator=gen, dtype=torch.float64)
    for data, rank in [(low, 3), (torch.randn(2000, 12, generator=gen).double(), 4)]:
        stream = _Stream(12, rank, 17, 5, False)
        for i, x in enumerate(data):
            stream.add(x, i, f"{i:064x}", i % 2)
            assert len(stream.sketch) < 2 * rank
            assert len(stream.samples) <= 17
            assert stream.full is None and stream.full_ids == []
        stat = stream.finish()
        true_cov = torch.cov(data.T)
        error = torch.linalg.matrix_norm(true_cov - covariance(stat), ord=2).item()
        assert error <= stat.covariance_error + 1e-10
        # FD bound: accumulated shrinkage <= centered Frobenius energy / rank.
        assert stat.covariance_error <= true_cov.trace().item() / rank + 1e-10
        torch.testing.assert_close(stat.mean, data.mean(0))
        if rank == 3:
            torch.testing.assert_close(covariance(stat), true_cov, atol=1e-10, rtol=1e-10)
        assert stat.median_is_estimate
        assert len(stat.samples) == 17 and len(set(stat.sample_ids.tolist())) == 17
        assert stat.labels.tolist() == [i % 2 for i in stat.sample_ids.tolist()]


def test_template_tail_is_exact_suffix_and_exposes_only_structural_tokens(loaded):
    # Match the reference batch composition so this tests coordinates exactly.
    result = capture(loaded, PROMPTS, layers=[0], full_dump=True, batch_size=1)
    tail = result.provenance["template_tails"]
    assert len(tail) == 1
    tokens = tail[0]["tokens"]
    assert tokens[0] == "<|im_end|>"
    assert "<|im_start|>" in tokens and "<think>" in tokens and "</think>" in tokens
    assert tail[0]["count"] == len(tokens)
    text = render(loaded, [PROMPTS[0]])[0]
    ids, mask, _ = left_pad(loaded, [text])
    expected = []
    with register_site_hook(loaded, "resid_post", 0, lambda t: expected.append(t.detach())):
        with torch.no_grad():
            loaded.model(input_ids=ids, attention_mask=mask)
    for offset in range(-len(tokens), 0):
        stat = result.stats["resid_post", 0, offset]
        torch.testing.assert_close(
            stat.full[0], expected[0][0, offset].double(), atol=1e-6, rtol=1e-5
        )


@pytest.mark.parametrize("positions", ["last", "template_tail", "prompt[0:3]", "prompt[-3:]", "response_mean"])
def test_batch_invariance_and_probe_samples(loaded, positions):
    kwargs = dict(
        layers=[0], positions=positions, sample_size=3, labels=[0, 1, 0, 1], max_new_tokens=3
    )
    one = capture(loaded, iter(PROMPTS), batch_size=1, **kwargs)
    many = capture(loaded, PROMPTS, batch_size=4, **kwargs)
    assert one.stats.keys() == many.stats.keys()
    assert one.provenance["prompt_set_hash"] == many.provenance["prompt_set_hash"]
    for key, a in one.stats.items():
        b = many.stats[key]
        torch.testing.assert_close(a.mean, b.mean, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(covariance(a), covariance(b), atol=3e-5, rtol=1e-4)
        torch.testing.assert_close(a.samples, b.samples, atol=1e-5, rtol=1e-4)
        assert a.sample_ids.tolist() == b.sample_ids.tolist()
        assert a.labels.tolist() == [i % 2 for i in a.sample_ids.tolist()]
        assert a.count == 4 and len(a.samples) == 3


def test_response_mean_averages_generated_activations(loaded):
    rows = []
    with register_site_hook(loaded, "resid_post", 0, lambda t: rows.append(t.detach().double())):
        out = generate(loaded, PROMPTS[:1], max_new_tokens=5)
    stop_ids = loaded.adapter.stop_token_ids(loaded.tokenizer)
    count = min(4, next((i for i, token in enumerate(out.token_ids[0]) if token in stop_ids), 4))
    result = capture(loaded, PROMPTS[:1], layers=[0], positions="response_mean", max_new_tokens=4)
    assert count > 0
    tokens = torch.stack([x[0, -1] for x in rows[1 : count + 1]])
    torch.testing.assert_close(result.stats["resid_post", 0, 0].mean, tokens.mean(0))
    assert result.residual_norms[0] == pytest.approx(tokens.float().norm(dim=-1).quantile(0.5))


def test_save_load_and_no_prompt_text(loaded, tmp_path):
    prompts = ["Private benign canary: cobalt teacup 729.", "Second benign canary: yellow cup."]
    result = capture(loaded, prompts, layers=[0], positions="last", full_dump=True, labels=[2, 3])
    path = tmp_path / "capture.safetensors"
    result.save(path)
    restored = CaptureResult.load(path)
    assert restored.provenance == json.loads(json.dumps(result.provenance))
    assert restored.residual_norms == result.residual_norms
    for key, stat in result.stats.items():
        other = restored.stats[key]
        for name, value in vars(stat).items():
            if isinstance(value, torch.Tensor):
                torch.testing.assert_close(value, getattr(other, name))
            else:
                assert value == getattr(other, name)
    for file in tmp_path.iterdir():
        data = file.read_bytes()
        for text in [*prompts, "cobalt", "teacup", "yellow"]:
            assert text.encode() not in data
    assert result.provenance["model_revision"] is None  # local fixture, no invented revision


def test_steering_contract_and_order(loaded, monkeypatch):
    module = importlib.import_module("tenet.engine.capture")
    seen = []

    def fake_generate(model, prompts, *, steering, **kwargs):
        seen.append(steering)
        assert len(steering) == len(prompts)
        with register_site_hook(model, "resid_post", 0, lambda t: t + 2):
            return generate(model, prompts, **kwargs)

    base = capture(loaded, PROMPTS, layers=[0], positions="last")
    monkeypatch.setattr(module, "generate", fake_generate)
    stack = [object() for _ in PROMPTS]
    steered = capture(loaded, PROMPTS, layers=[0], positions="last", batch_size=2, steering=stack)
    assert seen == [stack[:2], stack[2:]]
    torch.testing.assert_close(
        steered.stats["resid_post", 0, -1].mean,
        base.stats["resid_post", 0, -1].mean + 2,
        atol=1e-6,
        rtol=1e-5,
    )


def test_active_hook_and_cleanup_on_error(loaded):
    with register_site_hook(loaded, "resid_post", 0, lambda t: t * 0):
        result = capture(loaded, PROMPTS, layers=[0], positions="last")
    assert result.stats["resid_post", 0, -1].mean.count_nonzero() == 0
    before = [len(b._forward_hooks) for b in loaded.blocks]
    with pytest.raises(ValueError):
        capture(loaded, PROMPTS, sites=["resid_post", "unknown"], layers=[0])
    assert [len(b._forward_hooks) for b in loaded.blocks] == before
    assert len(loaded.model._forward_pre_hooks) == 0


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(rank=0),
        dict(sample_size=0),
        dict(batch_size=0),
        dict(layers=[]),
        dict(labels=[1]),
        dict(labels=[1] * 5),
        dict(steering=[None]),
        dict(positions="generated[*]"),
        *[dict(positions=p) for p in ["sampled", "all", "prompt[*]", "prompt[:]",
                                     "prompt[2:]", "prompt[2:-1]"]],
        dict(labels=[True] * 4),
        dict(labels=torch.ones(4, dtype=torch.bool)),
    ],
)
def test_validation(loaded, kwargs):
    with pytest.raises(ValueError):
        capture(loaded, PROMPTS, **kwargs)


def test_empty_and_full_dump_opt_in(loaded):
    empty = capture(loaded, [])
    assert empty.provenance["n"] == 0 and empty.stats == {}
    small = capture(loaded, ("Hi" for _ in range(30)), layers=[0], positions="last", sample_size=4)
    stat = small.stats["resid_post", 0, -1]
    assert stat.count == 30 and len(stat.samples) == 4 and stat.full is None
    assert stat.full_ids is None and stat.median_is_estimate


@pytest.mark.parametrize("selector", ["prompt[-1]", "prompt[-1]+0", "prompt[-1:]"])
def test_end_selector_matches_last(loaded, selector):
    result = capture(loaded, PROMPTS, positions=selector, layers=[0], rank=64)
    last = capture(loaded, PROMPTS, positions="last", layers=[0], rank=64)
    assert list(result.stats) == [("resid_post", 0, -1)]
    stat, expected = result.stats["resid_post", 0, -1], last.stats["resid_post", 0, -1]
    assert stat.count == len(PROMPTS)
    torch.testing.assert_close(stat.mean, expected.mean)
    torch.testing.assert_close(covariance(stat), covariance(expected))


def test_negative_slice_has_three_population_slots(loaded):
    result = capture(loaded, PROMPTS, positions="prompt[-3:]", layers=[0], full_dump=True)
    tail = capture(loaded, PROMPTS, positions="template_tail", layers=[0], full_dump=True)
    assert set(result.stats) == {("resid_post", 0, i) for i in [-3, -2, -1]}
    for key, stat in result.stats.items():
        assert stat.count == len(PROMPTS)
        torch.testing.assert_close(stat.full, tail.stats[key].full)



def test_response_stops_and_empty_response(loaded, monkeypatch):
    module = importlib.import_module("tenet.engine.capture")
    recorded = []
    stop = loaded.tokenizer.eos_token_id
    ordinary = loaded.tokenizer.encode("a", add_special_tokens=False)[0]

    def fake_generate(model, prompts, **kwargs):
        ids, mask, _ = left_pad(model, render(model, prompts))
        with torch.no_grad():
            model.model(input_ids=ids, attention_mask=mask)
            # First row ends immediately. Second forwards two ordinary tokens.
            for values in [[stop, ordinary], [stop, ordinary], [stop, stop]]:
                tokens = torch.tensor(values)[:, None]
                with register_site_hook(
                    model, "resid_post", 0, lambda t: recorded.append(t.detach().double().clone())
                ):
                    model.model(input_ids=tokens)

    monkeypatch.setattr(module, "generate", fake_generate)
    result = capture(loaded, PROMPTS[:2], positions="response_mean", layers=[0])
    stat = result.stats["resid_post", 0, 0]
    assert stat.count == 1 and stat.sample_ids.tolist() == [1]
    tokens = torch.stack([r[1, 0] for r in recorded[:2]])
    torch.testing.assert_close(stat.mean, tokens.mean(0))
    assert result.residual_norms[0] == pytest.approx(tokens.float().norm(dim=-1).quantile(0.5))


def test_norm_reservoir_has_independent_capacity(loaded, monkeypatch):
    module = importlib.import_module("tenet.engine.capture")
    result = capture(loaded, PROMPTS, layers=[0], sample_size=1, full_dump=True)
    vectors = torch.cat([s.full for s in result.stats.values()])
    assert not result.provenance["residual_median_is_estimate"]["0"]
    assert result.provenance["residual_norm_capacity"] == 100_000
    assert result.residual_norms[0] == pytest.approx(vectors.float().norm(dim=-1).quantile(0.5))
    monkeypatch.setattr(module, "_NORM_CAPACITY", 2)
    capped = capture(loaded, PROMPTS, layers=[0], positions="last", sample_size=8)
    assert capped.provenance["residual_norm_capacity"] == 2
    assert capped.provenance["residual_median_is_estimate"]["0"]


def test_swapped_sidecar_is_rejected(loaded, tmp_path):
    paths = [tmp_path / f"{i}.safetensors" for i in range(2)]
    for path, prompt in zip(paths, PROMPTS):
        capture(loaded, [prompt], layers=[0], positions="last").save(path)
    paths[0].with_suffix(".safetensors.json").write_bytes(
        paths[1].with_suffix(".safetensors.json").read_bytes()
    )
    with pytest.raises(ValueError, match="sha256 mismatch"):
        CaptureResult.load(paths[0])


@pytest.mark.parametrize("mode", ["positional", "embeddings"])
def test_response_decode_requires_token_ids_keyword(loaded, monkeypatch, mode):
    module = importlib.import_module("tenet.engine.capture")

    def fake_generate(model, prompts, **kwargs):
        ids, mask, _ = left_pad(model, render(model, prompts))
        model.model(input_ids=ids, attention_mask=mask)
        if mode == "positional":
            model.model(ids[:, -1:])
        else:
            model.model(inputs_embeds=model.adapter.embedding(model.model)(ids[:, -1:]))

    monkeypatch.setattr(module, "generate", fake_generate)
    with pytest.raises(ValueError, match="input_ids keyword"):
        capture(loaded, PROMPTS, layers=[0], positions="response_mean")
    assert len(loaded.model._forward_pre_hooks) == 0
    assert all(len(block._forward_hooks) == 0 for block in loaded.blocks)


@pytest.mark.parametrize("kind", [np.int64, lambda x: torch.tensor(x)])
def test_integer_probe_labels(loaded, kind):
    result = capture(loaded, PROMPTS, layers=[0], positions="last", labels=map(kind, range(4)))
    assert result.stats["resid_post", 0, -1].labels.tolist() == list(range(4))
