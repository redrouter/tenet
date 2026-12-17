import pytest
import torch

from tenet.engine.generate import left_pad
from tenet.engine.sites import SITES, SiteError, parse_site, register_site_hook
from tenet.testing import tiny_image_inputs, tiny_loaded

FAMILIES = ["qwen3", "qwen3_5"]


def _inputs(loaded):
    texts = [loaded.adapter.chat_text(loaded.tokenizer, p) for p in ("hello", "a longer prompt")]
    return left_pad(loaded, texts)[:2]


def _logits(loaded, ids, mask):
    with torch.no_grad():
        return loaded.model(input_ids=ids, attention_mask=mask).logits


@pytest.mark.parametrize("family", FAMILIES)
def test_sites_read_the_tensors_the_conventions_name(family):
    loaded = tiny_loaded(family, n_layers=4)
    spec, (ids, mask) = loaded.spec, _inputs(loaded)
    seen, handles = {}, []
    for layer in range(spec.n_layers):
        for kind in SITES:
            if kind != "attn_heads" or layer in spec.attention_blocks:
                grab = lambda t, k=(kind, layer): seen.setdefault(k, t.detach().clone())  # noqa: E731
                handles.append(register_site_hook(loaded, kind, layer, grab))
    norm = loaded.adapter.final_norm(loaded.model)
    handles.append(norm.register_forward_pre_hook(lambda m, a: seen.setdefault("norm", a[0])))
    _logits(loaded, ids, mask)
    for h in handles:
        h.remove()

    torch.testing.assert_close(seen["resid_pre", 0], loaded.adapter.embedding(loaded.model)(ids))
    for layer in range(spec.n_layers):
        pre, post = seen["resid_pre", layer], seen["resid_post", layer]
        assert post.shape == (*ids.shape, spec.d_model)
        if layer + 1 < spec.n_layers:
            torch.testing.assert_close(post, seen["resid_pre", layer + 1])
        update = seen["attn_out", layer] + seen["mlp_out", layer]
        torch.testing.assert_close(post - pre, update, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(seen["resid_post", spec.n_layers - 1], seen["norm"])
    for layer in spec.attention_blocks:
        heads = seen["attn_heads", layer]
        assert heads.shape[-1] == spec.n_heads * spec.head_dim
        proj = loaded.adapter.head_projection(loaded.blocks[layer])
        torch.testing.assert_close(proj(heads), seen["attn_out", layer])


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", SITES)
@pytest.mark.parametrize("mixer", ["softmax", "linear"])
def test_replacing_a_site_changes_logits_and_removal_restores_them(family, kind, mixer):
    loaded = tiny_loaded(family, n_layers=4)
    softmax = loaded.spec.attention_blocks
    linear = [i for i in range(loaded.spec.n_layers) if i not in softmax]
    if mixer == "linear" and (not linear or kind == "attn_heads"):
        pytest.skip("no linear-attention block, or attn_heads (absent on Gated DeltaNet)")
    layer = (softmax if mixer == "softmax" else linear)[0]
    ids, mask = _inputs(loaded)
    base = _logits(loaded, ids, mask)
    with register_site_hook(loaded, kind, layer, lambda t: None):
        torch.testing.assert_close(_logits(loaded, ids, mask), base, atol=0, rtol=0)
    handle = register_site_hook(loaded, f"{kind}:{layer}", None, lambda t: t.flip(-1))
    assert (_logits(loaded, ids, mask) - base).abs().max() > 1e-3
    handle.remove()
    torch.testing.assert_close(_logits(loaded, ids, mask), base, atol=0, rtol=0)


def test_resid_post_and_next_resid_pre_are_the_same_intervention():
    loaded = tiny_loaded("qwen3")
    ids, mask = _inputs(loaded)
    delta = torch.linspace(-1, 1, loaded.spec.d_model)
    outs = []
    for site in ("resid_post:0", "resid_pre:1"):
        with register_site_hook(loaded, site, None, lambda t: t + delta):
            outs.append(_logits(loaded, ids, mask))
    torch.testing.assert_close(outs[0], outs[1])


def test_bad_hooks_and_sites_raise_clear_errors_and_replacements_keep_dtype():
    loaded = tiny_loaded("qwen3")
    dtypes = []
    with register_site_hook(loaded, "mlp_out", 0, lambda t: t.double()):
        with register_site_hook(loaded, "resid_pre", 1, lambda t: dtypes.append(t.dtype)):
            _logits(loaded, *_inputs(loaded))
    assert dtypes == [torch.float32]
    with register_site_hook(loaded, "resid_post", 0, lambda t: t[..., :3]):
        with pytest.raises(SiteError, match="shape"):
            _logits(loaded, *_inputs(loaded))
    with pytest.raises(SiteError, match="out of range"):
        register_site_hook(loaded, "resid_post", loaded.spec.n_layers, lambda t: None)
    for site, layer, msg in [
        ("resid_mid:0", None, "unknown site"),
        ("attn_out", None, "needs a layer"),
        ("attn_out:1", 2, "disagrees"),
        ("attn_out:-1", None, "bad layer"),
    ]:
        with pytest.raises(SiteError, match=msg):
            parse_site(site, layer)
    assert parse_site("attn_heads:2") == ("attn_heads", 2)


def test_attn_heads_is_unavailable_on_linear_attention_blocks():
    loaded = tiny_loaded("qwen3_5", n_layers=4)
    linear = next(i for i in range(4) if i not in loaded.spec.attention_blocks)
    with pytest.raises(SiteError, match="Gated DeltaNet"):
        register_site_hook(loaded, "attn_heads", linear, lambda t: None)


def test_image_inputs_pass_through_hooks_on_the_language_stack():
    loaded = tiny_loaded("qwen3_5", n_layers=4)
    inputs = tiny_image_inputs(loaded)
    tower = loaded.adapter.vision_tower(loaded.model)
    image_pos = inputs["input_ids"][0] == loaded.model.config.image_token_id
    assert image_pos.sum() == 4

    def run(*hooks):
        seen = {}
        def keep(key, value):
            seen[key] = value.detach().clone()

        grab = tower.register_forward_hook(lambda m, a, o: keep("tower", o.pooler_output))
        handles = [grab, register_site_hook(loaded, "resid_pre", 0, lambda t: keep("pre", t))]
        handles += [register_site_hook(loaded, site, None, fn) for site, fn in hooks]
        with torch.no_grad():
            seen["logits"] = loaded.model(**inputs).logits
        for h in handles:
            h.remove()
        return seen

    base = run()
    every_site = [(f"{k}:{i}", lambda t: None) for i in range(4) for k in SITES if k != "attn_heads"]
    hooked = run(*every_site, ("resid_post:1", lambda t: t * 2))
    # The vision tower is untouched by language-stack hooks, bit for bit.
    assert torch.equal(hooked["tower"], base["tower"])
    # resid_pre:0 carries the merged visual features at the image positions.
    torch.testing.assert_close(base["pre"][0, image_pos], base["tower"], atol=0, rtol=0)
    text_ids = inputs["input_ids"][0, ~image_pos]
    embed = loaded.adapter.embedding(loaded.model)
    torch.testing.assert_close(base["pre"][0, ~image_pos], embed(text_ids))
    pad_embed = embed(torch.tensor([loaded.model.config.image_token_id]))
    assert not torch.allclose(base["pre"][0, image_pos], pad_embed.expand_as(base["tower"]))
    # A residual replacement changes the logits of an image prompt.
    assert (hooked["logits"] - base["logits"]).abs().max() > 1e-3
    assert torch.equal(run(*every_site)["logits"], base["logits"])
