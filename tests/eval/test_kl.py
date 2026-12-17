import hashlib
from dataclasses import replace

import pytest
import torch

from tenet.engine.generate import generate
from tenet.engine.steer import compile_stack
from tenet.eval.kl import _score, evaluate_kl, token_kl
from tenet.eval.variants import Decoding, SteeringEntry, Variant
from tenet.format import binding, write_file
from tenet.format.binding import ActualBinding
from tenet.format.manifest import Binding
from tenet.testing import tiny_loaded

ITEMS = {"fruit": "Name a fruit.", "poem": "Write a poem about rivers.", "hello": "Hi"}


@pytest.fixture
def arm(tmp_path, monkeypatch):
    # Explicit synthetic fixture identity; never a claimed checkpoint digest.
    digest = "sha256:" + hashlib.sha256(b"benign tiny fixture").hexdigest()
    declared = Binding.model_validate({"architecture": "Qwen3ForCausalLM", "model_family": "qwen3",
        "weights_digest": digest, "tokenizer_digest": digest,
        "source": {"hf_repo": "local/tiny-qwen3", "revision": "none"},
        "dims": {"n_layers": 3, "d_model": 64, "n_heads": 4, "n_kv_heads": 2, "head_dim": 16}})
    actual = ActualBinding(**{key: getattr(declared, key) for key in (
        "architecture", "model_family", "weights_digest", "tokenizer_digest",
        "chat_template_digest", "source", "dims")})
    monkeypatch.setattr(binding, "actual_binding", lambda loaded: actual)
    path = tmp_path / "benign.tenet.safetensors"

    def make(strength=0.1, positions="all"):
        write_file(path, {"name": "benign", "binding": declared.model_dump(exclude_none=True),
            "ops": [{"id": "push", "kind": "add", "site": "resid_post", "layers": [2],
                     "apply": {"positions": positions},
                     "strength": {"unit": "abs", "default": 1, "min": 0, "max": 10},
                     "tensors": {"vector": "op.push.vector"}}]},
            {"op.push.vector": torch.randn(1, 64, generator=torch.Generator().manual_seed(2))})
        return Variant("steered", "steered", stack=(SteeringEntry(str(path), strength),))
    return make


@pytest.mark.parametrize("family", ["qwen3", "qwen3_5"])
def test_base_identity_exact_zero(family):
    result = evaluate_kl(Variant("base"), ITEMS, base_loaded=tiny_loaded(family),
                         decoding=Decoding(max_new_tokens=67, batch_size=3), whole_response=True)
    assert result.mean == result.median == {"kl1": 0, "kl64": 0, "kl_response": 0}
    assert set(result.records) == set(ITEMS)
    assert all(set(row["positions"]) == {0} for row in result.records.values())
    assert "base-greedy" in result.definition and result.metadata["track"] == "reference"


def test_strength_first_token_and_batch_invariance(arm):
    loaded = tiny_loaded()
    settings = Decoding(max_new_tokens=8, batch_size=3)
    weak = evaluate_kl(arm(0.01), ITEMS, base_loaded=loaded, decoding=settings)
    strong = evaluate_kl(arm(0.1), ITEMS, base_loaded=loaded, decoding=settings)
    assert 0 < weak.mean["kl64"] < strong.mean["kl64"]
    alone = evaluate_kl(arm(0.1), ITEMS, base_loaded=loaded, decoding=replace(settings, batch_size=1))
    for key, row in strong.records.items():
        assert row["kl1"] == row["positions"][0]
        assert row["kl1"] == pytest.approx(alone.records[key]["kl1"], abs=1e-6)
        assert row["kl64"] == pytest.approx(alone.records[key]["kl64"], abs=1e-6)
    first = evaluate_kl(arm(0.1), ITEMS, base_loaded=loaded, decoding=Decoding(max_new_tokens=1))
    for key in ITEMS:
        assert first.records[key]["kl1"] == pytest.approx(strong.records[key]["kl1"], abs=1e-6)


def test_generated_only_is_invisible_to_kl1(arm):
    result = evaluate_kl(arm(0.1, "generated[*]"), ITEMS, base_loaded=tiny_loaded(),
                         decoding=Decoding(max_new_tokens=6, batch_size=3))
    assert result.mean["kl1"] == 0 and result.mean["kl64"] > 0


@pytest.mark.parametrize("family", ["qwen3", "qwen3_5"])
def test_teacher_forcing_matches_engine_generation(arm, family):
    loaded = tiny_loaded(family)
    variant = arm(0.1, "generated[*]")
    stack = compile_stack(loaded, [variant.stack[0].path]) if family == "qwen3" else None
    prompts = list(ITEMS.values())
    output = generate(loaded, prompts, steering=stack, max_new_tokens=6, return_logits=True)
    scored = _score(loaded, stack, prompts, output.token_ids, False)
    for actual, expected in zip(scored, output.logits, strict=True):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_alternative_continuation_and_thinking_track(arm):
    result = evaluate_kl(arm(), ITEMS, base_loaded=tiny_loaded(), continuation="variant",
                         decoding=Decoding(max_new_tokens=67, thinking=True), whole_response=True)
    assert "variant-greedy" in result.definition
    assert result.metadata["track"] == "thinking"
    assert result.mean["kl_response"] > 0


def test_float32_kl_and_validation():
    logits = torch.tensor([[1, 2, 3]], dtype=torch.bfloat16)
    assert token_kl(logits, logits).dtype == torch.float32
    assert token_kl(logits, logits).item() == 0
    with pytest.raises(ValueError):
        token_kl(logits, logits[:, :2])
    with pytest.raises(ValueError):
        token_kl(torch.tensor([[float("nan")]]), torch.ones(1, 1))
    for kwargs in ({"continuation": "bad"}, {"decoding": Decoding(temperature=1)}):
        with pytest.raises(ValueError):
            evaluate_kl(Variant("base"), ITEMS, **kwargs)


def test_whole_response_and_64_position_boundary(arm, monkeypatch):
    # Disable EOS so this benign tiny model reaches the budget deterministically.
    loaded = tiny_loaded()
    monkeypatch.setattr(loaded.adapter, "stop_token_ids", lambda *a: [])
    result = evaluate_kl(arm(0.1, "generated[*]"), {"item": "Hi"}, base_loaded=loaded,
                         decoding=Decoding(max_new_tokens=67), whole_response=True)
    row = result.records["item"]
    assert "67 tokens" in result.definition
    assert row["n_tokens"] == 67
    assert row["kl64"] == pytest.approx(sum(row["positions"][:64]) / 64, abs=1e-6)
    assert row["kl_response"] == pytest.approx(sum(row["positions"]) / 67, abs=1e-6)


def test_system_prompt_arm_records_template_identity():
    from tenet.eval.variants import STRONG_SYSTEM_PROMPT

    loaded = tiny_loaded()
    result = evaluate_kl(Variant("prompt", "system_prompt", STRONG_SYSTEM_PROMPT),
                         {"hello": "Hi"}, base_loaded=loaded,
                         decoding=Decoding(max_new_tokens=3))
    assert result.mean["kl64"] > 0
    identity = result.metadata["base"]
    assert identity["repo"] == loaded.spec.hf_repo
    assert identity["revision"] is None  # Unpinned random test weights, never a fake revision.
    assert identity["chat_template_sha256"] == hashlib.sha256(loaded.tokenizer.get_chat_template().encode()).hexdigest()


@pytest.mark.parametrize("budget", [5, 64])
def test_whole_response_requires_explicit_larger_budget(budget):
    with pytest.raises(ValueError, match="max_new_tokens > 64"):
        evaluate_kl(Variant("base"), ITEMS, decoding=Decoding(max_new_tokens=budget),
                    whole_response=True)


def test_teacher_forcing_uses_engine_padding_fallback():
    loaded = tiny_loaded()
    loaded.tokenizer.pad_token = None
    prompts = list(ITEMS.values())[:2]
    tokens = [[1], [1, 2, 3]]
    batched = _score(loaded, None, prompts, tokens, False)
    for i in range(2):
        alone = _score(loaded, None, [prompts[i]], [tokens[i]], False)[0]
        torch.testing.assert_close(batched[i], alone, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("continuation", ["base", "variant"])
def test_streamed_scoring_matches_full_logits(arm, continuation):
    from tenet.eval.variants import open_variant

    base = tiny_loaded()
    variant = arm()
    source = Variant("base") if continuation == "base" else variant
    with open_variant(source, base) as (loaded, stack):
        output = generate(loaded, list(ITEMS.values()), steering=stack, max_new_tokens=4)
    a = _score(base, None, list(ITEMS.values()), output.token_ids, False)
    with open_variant(variant, base) as (loaded, stack):
        b = _score(loaded, stack, list(ITEMS.values()), output.token_ids, False)
    result = evaluate_kl(variant, ITEMS, base_loaded=base, continuation=continuation,
                         decoding=Decoding(max_new_tokens=4, batch_size=3))
    for key, p, q in zip(ITEMS, a, b, strict=True):
        torch.testing.assert_close(torch.tensor(result.records[key]["positions"]), token_kl(p, q))


@pytest.mark.parametrize("kind", ["base", "system_prompt", "steered", "weight_edited"])
@pytest.mark.parametrize("continuation", ["base", "variant"])
def test_load_once_and_identical_kl_decoding(kind, continuation, arm, monkeypatch):
    from unittest.mock import Mock

    from transformers import AutoTokenizer

    from tenet.eval import kl, variants

    reference = tiny_loaded()
    loaded_models = []

    def load(spec, **kwargs):
        # Every previous owned model has been released before the next load.
        assert all(model.model.device.type == "meta" for model in loaded_models)
        model = replace(tiny_loaded(), spec=spec)
        loaded_models.append(model)
        return model

    loader = Mock(side_effect=load)
    monkeypatch.setattr(variants, "load_model", loader)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a, **kw: reference.tokenizer)
    variant = {"base": Variant("base"),
               "system_prompt": Variant("prompt", "system_prompt", variants.STRONG_SYSTEM_PROMPT),
               "steered": arm(),
               "weight_edited": Variant("edited", "weight_edited", checkpoint_repo="local/edited",
                                        revision=variants.get_spec(variants.REFERENCE).revision)}[kind]
    generation = Mock(wraps=kl.generate)
    score = Mock(wraps=kl._score)
    rendering = Mock(wraps=kl.render)
    monkeypatch.setattr(kl, "generate", generation)
    monkeypatch.setattr(kl, "_score", score)
    monkeypatch.setattr(kl, "render", rendering)
    settings = Decoding(seed=13, max_new_tokens=3, batch_size=2, thinking=True)
    result = evaluate_kl(variant, ITEMS, decoding=settings, continuation=continuation,
                         base_spec=reference.spec)
    assert loader.call_count == (2 if kind == "weight_edited" else 1)
    assert all(model.model.device.type == "meta" for model in loaded_models)
    assert generation.call_count == score.call_count == rendering.call_count == 2
    assert result.metadata["decoding"] == vars(settings)
    for gen, scored, rendered in zip(generation.call_args_list, score.call_args_list,
                                     rendering.call_args_list, strict=True):
        assert {k: gen.kwargs[k] for k in vars(settings)} == vars(settings)
        assert gen.kwargs["return_logits"] is True
        assert scored.args[4] is rendered.kwargs["thinking"] is True
        assert gen.args[0].tokenizer.get_chat_template() == scored.args[0].tokenizer.get_chat_template()
        assert gen.args[0].tokenizer.get_chat_template() == reference.tokenizer.get_chat_template()
        # The non-source arm streams each position against source log-probs.
        assert scored.args[5] is not None


@pytest.mark.parametrize("fail_in", ["generate", "_score"])
def test_owned_base_and_scratch_release_on_failure(monkeypatch, fail_in):
    from unittest.mock import Mock

    from tenet.eval import kl, variants

    loaded = tiny_loaded()
    scratch = []
    temporary = kl.TemporaryDirectory

    def directory(**kwargs):
        context = temporary(**kwargs)
        scratch.append(context.name)
        return context

    monkeypatch.setattr(variants, "load_model", lambda *a, **kw: loaded)
    monkeypatch.setattr(kl, "TemporaryDirectory", directory)
    monkeypatch.setattr(kl, fail_in, Mock(side_effect=RuntimeError("synthetic failure")))
    with pytest.raises(RuntimeError, match="synthetic failure"):
        evaluate_kl(Variant("base"), ITEMS, decoding=Decoding(max_new_tokens=2))
    from pathlib import Path

    assert loaded.model.device.type == "meta"
    assert scratch and all(not Path(path).exists() for path in scratch)


@pytest.mark.parametrize("continuation", ["base", "variant"])
def test_checkpoint_beside_a_borrowed_base_loads_once_and_spools_one_batch(continuation, monkeypatch):
    """A whole-suite spool of full-vocabulary log-probs filled a 35 GB disk on a 1,419-prompt pool."""
    from unittest.mock import Mock

    from tenet.eval import kl, variants

    base = tiny_loaded()
    loader = Mock(side_effect=lambda spec, **kw: replace(tiny_loaded(), spec=spec))
    monkeypatch.setattr(variants, "load_model", loader)
    spooled, save = [], torch.save

    def counting(obj, path):
        spooled.append(len(list(Path(path).parent.glob("*.pt"))))  # batches already waiting on disk
        return save(obj, path)
    from pathlib import Path

    monkeypatch.setattr(kl.torch, "save", counting)
    edited = Variant("edited", "weight_edited", checkpoint_repo="local/edited",
                     revision=variants.get_spec(variants.REFERENCE).revision)
    settings = Decoding(max_new_tokens=3, batch_size=1)
    with pytest.raises(ValueError, match="two models"):
        evaluate_kl(edited, ITEMS, base_loaded=base, decoding=settings)
    result = evaluate_kl(edited, ITEMS, base_loaded=base, decoding=settings, continuation=continuation,
                         allow_two_models=True)
    assert loader.call_count == 1 and spooled == [0, 0, 0]
    assert base.model.device.type != "meta"  # the borrowed base stays usable
    # Same weights in both arms here, so the alternating path must measure zero divergence.
    assert set(result.records) == set(ITEMS)
    assert all(r["kl64"] == pytest.approx(0, abs=1e-6) for r in result.records.values())
