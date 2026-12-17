import pytest
import torch

from tenet.engine.generate import generate, left_pad, render
from tenet.engine.sites import register_site_hook
from tenet.testing import tiny_loaded

PROMPTS = ["Name a fruit.", "Write a short poem about rivers and stones.", "Hi"]


@pytest.mark.parametrize("family", ["qwen3", "qwen3_5"])
def test_greedy_is_deterministic_and_batch_invariant(family):
    loaded = tiny_loaded(family)
    together = generate(loaded, PROMPTS, max_new_tokens=6, return_logits=True)
    again = generate(loaded, PROMPTS, max_new_tokens=6, return_logits=True)
    alone = generate(loaded, PROMPTS, max_new_tokens=6, return_logits=True, batch_size=1)
    assert together.token_ids == again.token_ids == alone.token_ids
    assert (together.batch_size, alone.batch_size) == (len(PROMPTS), 1)
    assert together.text == alone.text and together.prompt_lengths == alone.prompt_lengths
    stops = set(loaded.adapter.stop_token_ids(loaded.tokenizer))
    for ids, a, b in zip(together.token_ids, together.logits, alone.logits):
        assert a.dtype == torch.float32 and a.shape == (len(ids), 272) and 1 <= len(ids) <= 6
        assert a.argmax(-1).tolist() == ids and not stops & set(ids[:-1])
        torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-4)


def test_sampling_is_reproducible_for_a_seed():
    loaded = tiny_loaded()
    a, b, c = (generate(loaded, PROMPTS, max_new_tokens=8, temperature=1.5, seed=s) for s in (7, 7, 8))
    assert a.token_ids == b.token_ids != c.token_ids


def test_hooks_apply_during_generation():
    loaded = tiny_loaded()
    base = generate(loaded, PROMPTS, max_new_tokens=6)
    with register_site_hook(loaded, "resid_post", 1, lambda t: t + 3.0):
        steered = generate(loaded, PROMPTS, max_new_tokens=6)
    assert steered.token_ids != base.token_ids
    assert generate(loaded, PROMPTS, max_new_tokens=6).token_ids == base.token_ids


def test_render_and_left_pad():
    loaded = tiny_loaded()
    texts = render(loaded, ["a", "bcd"], system="sys", thinking=False)
    assert all(t.startswith("<|im_start|>system\nsys") for t in texts)
    assert render(loaded, ["raw text"], raw=True) == ["raw text"]
    with pytest.raises(TypeError):
        render(loaded, [[{"role": "user", "content": "x"}]], raw=True)
    ids, mask, lengths = left_pad(loaded, ["ab", "abcd"])
    assert lengths == [2, 4] and mask.tolist() == [[0, 0, 1, 1], [1, 1, 1, 1]]
    assert ids[0, 0].item() == loaded.tokenizer.pad_token_id


def test_argument_checks_and_empty_input():
    loaded = tiny_loaded()
    for bad in ({"temperature": -1}, {"max_new_tokens": 0}, {"batch_size": 0}):
        with pytest.raises(ValueError):
            generate(loaded, ["x"], **bad)
    assert generate(loaded, [], return_logits=True).logits == []


def test_greedy_ignores_checkpoint_sampling_defaults_without_warning():
    loaded = tiny_loaded()
    shipped = loaded.model.generation_config  # Qwen checkpoints ship sampling defaults like these
    shipped.do_sample, shipped.temperature, shipped.top_p, shipped.top_k = True, .6, .95, 20
    configs, real = [], loaded.model.generate

    def spy(*args, generation_config, **kwargs):
        configs.append(loaded.model._prepare_generation_config(generation_config)[0])
        return real(*args, generation_config=generation_config, **kwargs)

    loaded.model.generate = spy
    generate(loaded, ["Name a fruit."], max_new_tokens=2)
    configs[0].validate(strict=True)  # raises on the ignored-flags warning's conditions
    assert configs[0].do_sample is False
