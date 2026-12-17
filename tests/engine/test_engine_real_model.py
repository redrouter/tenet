"""Smoke test on real weights: the smallest Qwen3 chat model at its pinned revision."""

import os

import pytest
import torch

from tenet.engine.generate import generate, left_pad
from tenet.engine.load import load_model
from tenet.engine.sites import SITES, register_site_hook

pytestmark = [
    pytest.mark.model,
    pytest.mark.skipif(os.environ.get("TENET_RUN_MODEL_TESTS") != "1", reason="model test"),
]


@pytest.fixture(scope="module")
def loaded():
    return load_model("qwen3-0.6b", device=os.environ.get("TENET_TEST_DEVICE", "auto"))


def test_markers_template_and_generation(loaded):
    tok, adapter = loaded.tokenizer, loaded.adapter
    markers = adapter.markers(tok)
    names = tok.convert_ids_to_tokens([markers.think_open, markers.tool_call_open, markers.turn_open])
    assert names == ["<think>", "<tool_call>", "<|im_start|>"]
    text = adapter.chat_text(tok, "Hi", system="Be brief.", thinking=False)
    assert text.startswith("<|im_start|>system\nBe brief.<|im_end|>")
    assert text.endswith("<think>\n\n</think>\n\n")
    prompts = ["What is the capital of France? Answer in one word.", "Say hello."]
    a = generate(loaded, prompts, max_new_tokens=12, return_logits=True)
    assert a.token_ids == generate(loaded, prompts, max_new_tokens=12).token_ids
    assert "Paris" in a.text[0]
    assert a.logits[0].shape == (len(a.token_ids[0]), loaded.model.config.vocab_size)


def test_sites_on_real_weights(loaded):
    ids, mask, _ = left_pad(loaded, [loaded.adapter.chat_text(loaded.tokenizer, "Hello there")])
    seen, layer = {}, loaded.spec.n_layers // 2
    handles = [
        register_site_hook(loaded, kind, layer, lambda t, k=kind: seen.setdefault(k, t.float()))
        for kind in SITES
    ]
    with torch.no_grad():
        loaded.model(input_ids=ids, attention_mask=mask)
    for h in handles:
        h.remove()
    # bf16 rounds each residual to about 3 significant digits, so the identity
    # holds to rounding relative to the residual's own size.
    update = seen["resid_post"] - seen["resid_pre"]
    err = (update - seen["attn_out"] - seen["mlp_out"]).norm() / seen["resid_post"].norm()
    assert err < (1e-5 if loaded.dtype == torch.float32 else 1e-2)
    assert seen["attn_heads"].shape[-1] == loaded.spec.n_heads * loaded.spec.head_dim
    base = generate(loaded, ["Say hello."], max_new_tokens=8)
    with register_site_hook(loaded, "resid_post", layer, lambda t: t * 0):
        assert generate(loaded, ["Say hello."], max_new_tokens=8).token_ids != base.token_ids
