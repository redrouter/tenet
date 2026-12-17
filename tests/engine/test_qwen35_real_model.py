"""The reference base, Qwen3.5-4B, on real weights: hybrid sites, generation, thinking phases,
image input, capture, base binding and fingerprints.

TENET_RUN_MODEL_TESTS=1 pytest tests/engine/test_qwen35_real_model.py
Needs CUDA, the pinned snapshots of Qwen3.5-4B and Qwen3-1.7B, and Hugging Face API access
for the repository-metadata binding. Benign prompts and a synthetic image only.
"""

import pytest
import torch
from qwen35_helpers import DEVICE, MARKS, PROMPTS, binding_dict, record, rel, release

from tenet.engine.capture import capture
from tenet.engine.generate import generate, left_pad
from tenet.engine.load import load_model
from tenet.engine.sites import SiteError, register_site_hook
from tenet.engine.steer import compile_stack, steering
from tenet.format.binding import actual_binding, binding_from_repository
from tenet.format.build import FileBuilder, additive
from tenet.format.fingerprint import build_fingerprint, verify_fingerprint
from tenet.format.io import read_file, write_file
from tenet.ops.phases import Phase

pytestmark = MARKS
# Gated DeltaNet and softmax-attention blocks, including the first and the last.
LAYERS = (0, 2, 3, 14, 15, 30, 31)


@pytest.fixture(scope="module")
def loaded():
    loaded = load_model("qwen3.5-4b", device=DEVICE)
    yield loaded
    release(loaded)


def _forward_sites(loaded, kinds, layers, **inputs):
    seen, handles = {}, []
    for layer in layers:
        for kind in kinds:
            def grab(t, key=(kind, layer)):
                seen[key] = t.detach().float().clone()
            handles.append(register_site_hook(loaded, kind, layer, grab))
    try:
        with torch.no_grad():
            out = loaded.model(**inputs, use_cache=False)
    finally:
        for h in handles:
            h.remove()
    return seen, out


def test_block_types_match_the_spec(loaded):
    blocks = loaded.blocks
    softmax = tuple(i for i, b in enumerate(blocks) if getattr(b, "self_attn", None) is not None)
    assert softmax == loaded.spec.attention_blocks
    assert all(getattr(blocks[i], "linear_attn", None) is not None
               for i in range(len(blocks)) if i not in softmax)


def test_site_identities_on_both_block_types(loaded):
    ids, mask, _ = left_pad(loaded, [loaded.adapter.chat_text(loaded.tokenizer, PROMPTS[1])])
    n = loaded.spec.n_layers
    layers = sorted({*LAYERS, *(x + 1 for x in LAYERS if x + 1 < n)})
    seen, _ = _forward_sites(loaded, ("resid_pre", "resid_post", "attn_out", "mlp_out"), layers,
                             input_ids=ids, attention_mask=mask)
    embed = loaded.adapter.embedding(loaded.model)(ids).float()
    assert torch.equal(seen["resid_pre", 0], embed)
    errors = {}
    for layer in LAYERS:
        if layer + 1 < n:
            assert torch.equal(seen["resid_post", layer], seen["resid_pre", layer + 1])
        update = seen["resid_post", layer] - seen["resid_pre", layer]
        parts = seen["attn_out", layer] + seen["mlp_out", layer]
        errors[layer] = float((update - parts).norm() / seen["resid_post", layer].norm())
    record("qwen35_site_identities", layers=list(LAYERS), dtype=str(loaded.dtype),
           update_error_relative_to_residual=errors)
    # bf16 rounds each residual add; the identity holds to that rounding.
    assert max(errors.values()) < 1e-2


def test_attn_heads_only_on_softmax_blocks(loaded):
    attention = set(loaded.spec.attention_blocks)
    for layer in range(loaded.spec.n_layers):
        if layer not in attention:
            with pytest.raises(SiteError, match="Gated DeltaNet"):
                register_site_hook(loaded, "attn_heads", layer, lambda t: None)
    ids, mask, _ = left_pad(loaded, [loaded.adapter.chat_text(loaded.tokenizer, PROMPTS[2])])
    layers = sorted(attention)[:2] + [max(attention)]
    seen, _ = _forward_sites(loaded, ("attn_heads", "attn_out"), layers, input_ids=ids,
                             attention_mask=mask)
    errors = {}
    for layer in layers:
        heads = seen["attn_heads", layer]
        assert heads.shape[-1] == loaded.spec.n_heads * loaded.spec.head_dim
        # The site is the o_proj input: projecting it reproduces the mixer output.
        proj = loaded.adapter.head_projection(loaded.blocks[layer])
        with torch.no_grad():
            projected = proj(heads.to(loaded.dtype)).float()
        errors[layer] = rel(projected, seen["attn_out", layer])
    record("qwen35_attn_heads", layers=layers, o_proj_reconstruction_error=errors)
    assert max(errors.values()) < 1e-2


def test_generation_is_deterministic_and_batch_invariant(loaded):
    a = generate(loaded, PROMPTS, max_new_tokens=24, return_logits=True)
    b = generate(loaded, PROMPTS, max_new_tokens=24)
    assert a.token_ids == b.token_ids
    solo = [generate(loaded, [p], max_new_tokens=24, return_logits=True) for p in PROMPTS]
    agree = [s.token_ids[0] == a.token_ids[i] for i, s in enumerate(solo)]
    first = [rel(s.logits[0][0], a.logits[i][0]) for i, s in enumerate(solo)]
    record("qwen35_generation", prompts=len(PROMPTS), max_new_tokens=24, repeat_identical=True,
           solo_vs_batched_identical_tokens=agree, first_step_logit_error=first,
           answers_paris="Paris" in a.text[0])
    assert "Paris" in a.text[0]
    assert all(agree)


@pytest.mark.parametrize("thinking", [False, True])
def test_thinking_phases_follow_the_template(loaded, thinking):
    tok, markers = loaded.tokenizer, loaded.adapter.markers(loaded.tokenizer)
    text = loaded.adapter.chat_text(tok, "What is 2 + 3? Reply with just the number.",
                                    thinking=thinking)
    prompt = tok.encode(text, add_special_tokens=False)
    tail = [markers.think_open] if thinking else [markers.think_open, markers.think_close]
    assert [t for t in prompt[-6:] if t in (markers.think_open, markers.think_close)] == tail
    stack = compile_stack(loaded, [])  # no ops: only the request session runs
    phases = []

    def grab(_):
        phases.extend(loaded.model._tenet_steering.current[0].phases[False])

    with register_site_hook(loaded, "resid_pre", 0, grab):
        out = generate(loaded, ["What is 2 + 3? Reply with just the number."], thinking=thinking,
                       max_new_tokens=2048, steering=stack)
    new = out.token_ids[0]
    # Every token but the last generated one is forwarded once.
    assert len(phases) == len(prompt) + len(new) - 1
    assert set(phases[: len(prompt)]) == {int(Phase.prompt)}
    generated = phases[len(prompt):]
    if thinking:
        assert markers.think_close in new, "thinking did not close within the budget"
        close = new.index(markers.think_close)
        expected = [int(Phase.thinking)] * close + [int(Phase.answer)] * (len(new) - 1 - close)
    else:
        assert markers.think_close not in new
        expected = [int(Phase.answer)] * (len(new) - 1)
    assert generated == expected
    record(f"qwen35_phases_thinking_{'on' if thinking else 'off'}", prompt_tokens=len(prompt),
           generated_tokens=len(new), thinking_tokens=generated.count(int(Phase.thinking)),
           answer_tokens=generated.count(int(Phase.answer)), answer_is_5="5" in out.text[0])


def _additive_file(loaded, path, layer, strength, **binding):
    """A benign random direction, dosed in units of the measured residual norm."""
    stats = capture(loaded, PROMPTS, sites=("resid_post",), layers=range(loaded.spec.n_layers),
                    positions="last", rank=1)
    medians = torch.tensor([stats.residual_norms[i] for i in range(loaded.spec.n_layers)])
    vector = torch.randn(1, loaded.spec.d_model, generator=torch.Generator().manual_seed(3))
    builder = FileBuilder("benign-random-push", {**binding_dict(actual_binding(loaded)), **binding},
                          resid_norm_median=medians)
    builder.add(additive("push", [layer], vector,
                         strength={"default": strength, "min": 0.0, "max": strength}))
    builder.save(path)
    return path


def test_image_input_steers_the_language_stack_only(loaded, tmp_path):
    try:
        import torchvision  # noqa: F401
    except ImportError:
        pytest.fail("Image validation requires torchvision; install with uv pip install torchvision pillow")
    from PIL import Image
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(loaded.spec.hf_repo, revision=loaded.spec.revision)
    image = Image.new("RGB", (64, 64), (200, 30, 30))  # synthetic, one flat colour
    messages = [{"role": "user", "content": [{"type": "image"},
                                             {"type": "text", "text": "What colour is this?"}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False)
    inputs = processor(text=[text], images=[image], return_tensors="pt").to(loaded.device)
    image_id = loaded.tokenizer.convert_tokens_to_ids(processor.image_token)
    is_image = inputs["input_ids"][0] == image_id
    assert is_image.sum() > 0
    path = _additive_file(loaded, tmp_path / "p.tenet.safetensors", 12, 0.5)
    stack = compile_stack(loaded, [path])
    file = read_file(path)
    op = file.manifest.ops[0]
    unit = file.tensor(op.tensors["vector"])[0].float().to(loaded.device)
    unit /= unit.norm()
    expected = 0.5 * file.tensor("info.resid_norm_median")[12].item() * unit

    vision = []
    tower = loaded.adapter.vision_tower(loaded.model)
    hook = tower.register_forward_hook(
        lambda m, a, o: vision.append((o if isinstance(o, torch.Tensor) else o[0]).float().clone()))
    try:
        plain, plain_out = _forward_sites(loaded, ("resid_pre", "resid_post"), (0, 12, 13), **inputs)
        with steering(loaded, stack):
            steered, steered_out = _forward_sites(loaded, ("resid_pre", "resid_post"), (0, 12, 13), **inputs)
    finally:
        hook.remove()
    embed = loaded.adapter.embedding(loaded.model)(inputs["input_ids"]).float()
    h0 = plain["resid_pre", 0][0]
    # Image features merge in before block 0; text positions keep their token embeddings.
    assert torch.equal(h0[~is_image], embed[0][~is_image])
    assert rel(h0[is_image], embed[0][is_image]) > 0.5
    # Steering never reaches the tower or the merged input, only the decoder blocks after it.
    assert len(vision) == 2 and torch.equal(vision[0], vision[1])
    assert torch.equal(plain["resid_pre", 0], steered["resid_pre", 0])
    assert torch.equal(plain["resid_pre", 12], steered["resid_pre", 12])
    assert torch.equal(steered["resid_post", 12], steered["resid_pre", 13])
    before = plain["resid_post", 12][0]
    after = steered["resid_post", 12][0]
    errors = {}
    for name, mask in (("image", is_image), ("text", ~is_image)):
        delta = after[mask] - before[mask]
        # Each bf16 output element rounds by at most half an ULP.
        bound = torch.finfo(loaded.dtype).eps * (before[mask].abs() + expected.abs())
        assert torch.all((delta - expected).abs() <= bound + 1e-5)
        errors[name] = rel(delta, expected.expand_as(delta))
    shift = rel(steered_out.logits[0, -1], plain_out.logits[0, -1])
    assert shift > 1e-3
    with steering(loaded, stack), torch.no_grad():
        tokens = loaded.model.generate(**inputs, max_new_tokens=16, do_sample=False)
    assert tokens.shape[1] > inputs["input_ids"].shape[1]
    record("qwen35_image_input", image_tokens=int(is_image.sum()), pixel_rows=int(
        inputs["pixel_values"].shape[0]), steered_layer=12, last_logit_shift=shift,
        tower_identical_under_steering=True, steered_cached_generation_ran=True,
        layer12_push_relative_error=errors)


def test_capture_statistics(loaded):
    prompts = PROMPTS + ["Describe a sunny day.", "Count to five.", "Name a fruit.", "Say thanks."]
    kw = dict(sites=("resid_post", "attn_out"), layers=(3, 14), positions="last", rank=4)
    a = capture(loaded, prompts, batch_size=3, **kw)
    b = capture(loaded, prompts, batch_size=1, **kw)
    assert set(a.stats) == {(s, layer, -1) for s in kw["sites"] for layer in kw["layers"]}
    manual = []
    for p in prompts:
        ids, mask, _ = left_pad(loaded, [loaded.adapter.chat_text(loaded.tokenizer, p)])
        seen, _ = _forward_sites(loaded, ("resid_post",), (14,), input_ids=ids, attention_mask=mask)
        manual.append(seen["resid_post", 14][0, -1].double().cpu())
    manual = torch.stack(manual)
    out = {}
    for key, stat in a.stats.items():
        assert stat.count == len(prompts) and stat.mean.isfinite().all()
        assert (stat.covariance_values >= 0).all() and stat.median_norm > 0
        out[":".join(map(str, key))] = dict(
            batch_size_error=rel(stat.mean, b.stats[key].mean), median_norm=stat.median_norm)
    mean_error = rel(a.stats["resid_post", 14, -1].mean, manual.mean(0))
    median_error = abs(a.residual_norms[14] - float(manual.norm(dim=-1).median())) / a.residual_norms[14]
    response = capture(loaded, prompts[:2], sites=("resid_post",), layers=(14,),
                       positions="response_mean", max_new_tokens=4, rank=1)
    record("qwen35_capture", prompts=len(prompts), stats=out, manual_mean_error=mean_error,
           residual_norms=a.residual_norms, response_mean_count=response.stats[
               "resid_post", 14, 0].count)
    assert mean_error < 1e-2 and max(v["batch_size_error"] for v in out.values()) < 1e-2
    assert median_error < 2e-2
    assert response.stats["resid_post", 14, 0].count == 2


def test_binding_digests_match_repository_metadata(loaded):
    local = actual_binding(loaded)
    remote = binding_from_repository(loaded.spec.hf_repo, loaded.spec.revision)
    fields = ("weights_digest", "tokenizer_digest", "chat_template_digest", "dims",
              "architecture", "model_family", "quantized")
    record("qwen35_binding", **{k: getattr(local, k) for k in fields if k != "dims"},
           dims=local.dims.model_dump(), source=local.source.model_dump(),
           matches_repository={k: getattr(local, k) == getattr(remote, k) for k in fields})
    for key in fields:
        assert getattr(local, key) == getattr(remote, key), key
    assert local.source.revision == remote.source.revision == loaded.spec.revision


def test_fingerprint_passes_on_same_weights_and_fails_on_qwen3(loaded, tmp_path):
    tolerance = {"rel": 0.02, "sign_agree": 0.95}
    path = _additive_file(loaded, tmp_path / "fp.tenet.safetensors", 14, 0.3,
                          derivatives={"policy": "fingerprint", "tolerance": tolerance})
    file = read_file(path)
    tensors = {name: file.tensor(name) for name in file.raw}
    tensors.update(build_fingerprint(loaded, file))
    write_file(path, file.manifest, tensors)
    file = read_file(path)
    same = verify_fingerprint(loaded, file)
    weight = loaded.blocks[14].post_attention_layernorm.weight
    saved = weight.detach().clone()
    try:
        with torch.no_grad():
            weight.add_(1.0)
        perturbed = verify_fingerprint(loaded, file)
    finally:
        with torch.no_grad():
            weight.copy_(saved)
    assert any(f.code == "fingerprint_relative_mismatch" for f in perturbed)
    assert all(f.code != "fingerprint_tokenizer_mismatch" for f in perturbed)
    assert verify_fingerprint(loaded, file) == []
    other = load_model("qwen3-1.7b", device=DEVICE)
    try:
        foreign = verify_fingerprint(other, file)
    finally:
        release(other)
    record("qwen35_fingerprint", same_weights_findings=[f.code for f in same],
           same_tokenizer_perturbation={"layer": 14, "post_attention_layernorm_weight_add": 1.0},
           same_tokenizer_perturbed_findings=[f.code for f in perturbed],
           qwen3_1_7b_findings=[f.code for f in foreign])
    assert same == []
    assert foreign and all(f.severity == "error" for f in foreign)
