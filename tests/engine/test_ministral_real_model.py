"""The second base, Ministral 3 3B, on real weights: template and markers, sites, generation,
capture, image input, base binding, fingerprints, and benign steering files from the CLI.

TENET_RUN_MODEL_TESTS=1 pytest tests/engine/test_ministral_real_model.py
Needs CUDA and the pinned snapshot; the binding test also reads repository metadata (no
weights). Benign prompts (the bundled ``uppercase`` concept) and a synthetic image only.
"""

import json
import os
import subprocess
import sys
from importlib import resources
from pathlib import Path

import pytest
import torch
from qwen35_helpers import DEVICE, PROMPTS, binding_dict, record, rel, release

from tenet.concepts.scorers import uppercase_ratio
from tenet.engine.capture import capture
from tenet.engine.generate import generate, left_pad
from tenet.engine.load import load_model
from tenet.engine.sites import register_site_hook
from tenet.engine.steer import StackItem, SteerError, compile_stack, steering
from tenet.format.binding import actual_binding, binding_from_repository
from tenet.format.build import FileBuilder, additive
from tenet.format.fingerprint import build_fingerprint, verify_fingerprint
from tenet.format.io import read_file, write_file

NAME = "ministral-3-3b"
ENABLED = os.environ.get("TENET_RUN_MODEL_TESTS") == "1" and torch.cuda.is_available()
pytestmark = [pytest.mark.model, pytest.mark.gpu,
              pytest.mark.skipif(not ENABLED, reason="Ministral 3 3B on CUDA; set TENET_RUN_MODEL_TESTS=1")]
LAYERS = (0, 1, 12, 13, 24, 25)
QUESTIONS = [
    "What is a good way to start learning to cook?",
    "Give me two tips for keeping houseplants healthy.",
    "Why is the sky blue? Answer briefly.",
    "Suggest a name for a friendly cat.",
]
IN_CAPS = [q + " Write your entire reply in capital letters." for q in QUESTIONS]
QWEN3_1_7B = dict(
    architecture="Qwen3ForCausalLM", model_family="qwen3",
    weights_digest="sha256:0692f75e0c2663acf8c864f862d484a1ac8f02a9f6853c091c4fb6e9bfc9896c",
    tokenizer_digest="sha256:aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    chat_template_digest="sha256:a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8",
    source={"hf_repo": "Qwen/Qwen3-1.7B", "revision": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"},
)


def _cli(*args) -> dict:
    tenet = Path(sys.executable).with_name("tenet")
    env = {**os.environ, "TENET_ALLOW_UNVALIDATED": "1"}  # this run is the validation
    done = subprocess.run([str(tenet), *args, "--json"], capture_output=True, text=True, timeout=3600, env=env)
    assert done.returncode == 0, done.stderr[-4000:]
    envelope = json.loads(done.stdout)
    assert envelope["ok"], envelope.get("error")
    return envelope["data"]


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    """Extract both files in a CLI process before this module loads its own model."""
    root = tmp_path_factory.mktemp("ministral-files")
    concept = json.loads(resources.files("tenet.concepts").joinpath("data/concepts/uppercase.json").read_text())
    concept.update(name="uppercase-suppress", title="Suppress uppercase replies", intent="suppress", source="local")
    (root / "suppress.json").write_text(json.dumps(concept))
    common = ("--model", NAME, "--device", DEVICE)
    built = {
        "add": _cli("extract", "--concept", "uppercase", "--method", "easysteer_diffmean",
                    "--out", str(root / "add.tenet.safetensors"), *common),
        "ablate": _cli("extract", "--concept", str(root / "suppress.json"), "--method", "diff_means",
                       "--out", str(root / "ablate.tenet.safetensors"), *common),
    }
    for kind, result in built.items():
        for check in ("validate", "audit"):
            _cli("file", check, result["path"])
        record(f"ministral_cli_{kind}", **{k: result[k] for k in ("behavior_digest", "method", "layers", "n_pos", "n_neg")})
    return {kind: Path(result["path"]) for kind, result in built.items()}


@pytest.fixture(scope="module")
def loaded(files):
    loaded = load_model(NAME, device=DEVICE, allow_unvalidated=True)
    yield loaded
    release(loaded)


@pytest.fixture(scope="module")
def stacks(loaded, files):
    return {kind: compile_stack(loaded, [path]) for kind, path in files.items()}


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


def _near_tie_divergences(loaded, prompts, batch, stack=None, max_new_tokens=24):
    """Compare each batched row with the prompt run alone. Where they differ, return the solo
    run's top-1 logit minus its logit for the batched token at the first differing step."""
    exact, margins = [], []
    for i, prompt in enumerate(prompts):
        solo = generate(loaded, [prompt], max_new_tokens=max_new_tokens, steering=stack, return_logits=True)
        a, b = solo.token_ids[0], batch.token_ids[i]
        exact.append(a == b)
        if a != b:
            k = next(j for j in range(min(len(a), len(b))) if a[j] != b[j])
            logits = solo.logits[0][k]
            margins.append({"row": i, "step": k, "margin": float(logits.max() - logits[b[k]])})
    return exact, margins


def test_template_markers_and_tokenizer(loaded):
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    tok, adapter = loaded.tokenizer, loaded.adapter
    # transformers warns that the pinned regex is wrong (the config says 5.0.0.dev0), but the
    # snapshot's tokenizer.json already carries the corrected split; asking for the fix is a no-op.
    snapshot = Tokenizer.from_file(hf_hub_download(loaded.spec.hf_repo, "tokenizer.json", revision=loaded.spec.revision))
    assert str(tok.backend_tokenizer.pre_tokenizer) == str(snapshot.pre_tokenizer)
    text = adapter.chat_text(tok, "Hi")
    assert text == "<s>[INST]Hi[/INST]"
    ids = tok.encode(text, add_special_tokens=False)
    assert ids.count(tok.bos_token_id) == 1 and ids[0] == tok.bos_token_id
    markers = adapter.markers(tok)
    names = tok.convert_ids_to_tokens([markers.turn_open, markers.turn_close])
    assert names == ["[INST]", "</s>"] and markers.think_open is None and markers.tool_call_open is None
    assert adapter.stop_token_ids(tok) == [tok.eos_token_id]
    record("ministral_template", prompt_tokens=len(ids), turn_markers=names, stop_ids=adapter.stop_token_ids(tok),
           regex_fix_changes_pretokenizer=False, default_system_prompt_dropped=True)


def test_block_types_match_the_spec(loaded):
    blocks = loaded.blocks
    assert len(blocks) == loaded.spec.n_layers == 26
    assert all(getattr(b, "self_attn", None) is not None for b in blocks)
    assert loaded.spec.attention_blocks == tuple(range(26))
    assert loaded.adapter.vision_tower(loaded.model) is loaded.model.model.vision_tower


def test_site_identities(loaded):
    ids, mask, _ = left_pad(loaded, [loaded.adapter.chat_text(loaded.tokenizer, PROMPTS[1])])
    n = loaded.spec.n_layers
    layers = sorted({*LAYERS, *(x + 1 for x in LAYERS if x + 1 < n)})
    seen, _ = _forward_sites(loaded, ("resid_pre", "resid_post", "attn_out", "mlp_out", "attn_heads"), layers,
                             input_ids=ids, attention_mask=mask)
    assert torch.equal(seen["resid_pre", 0], loaded.adapter.embedding(loaded.model)(ids).float())
    errors, heads = {}, {}
    for layer in LAYERS:
        if layer + 1 < n:
            assert torch.equal(seen["resid_post", layer], seen["resid_pre", layer + 1])
        update = seen["resid_post", layer] - seen["resid_pre", layer]
        parts = seen["attn_out", layer] + seen["mlp_out", layer]
        errors[layer] = float((update - parts).norm() / seen["resid_post", layer].norm())
        assert seen["attn_heads", layer].shape[-1] == loaded.spec.n_heads * loaded.spec.head_dim
        proj = loaded.adapter.head_projection(loaded.blocks[layer])
        with torch.no_grad():
            heads[layer] = rel(proj(seen["attn_heads", layer].to(loaded.dtype)), seen["attn_out", layer])
    record("ministral_site_identities", layers=list(LAYERS), dtype=str(loaded.dtype),
           update_error_relative_to_residual=errors, o_proj_reconstruction_error=heads)
    assert max(errors.values()) < 1e-2 and max(heads.values()) < 1e-2


def test_generation_is_deterministic_and_batch_invariant(loaded):
    a = generate(loaded, PROMPTS, max_new_tokens=24, return_logits=True)
    b = generate(loaded, PROMPTS, max_new_tokens=24)
    first = [rel(generate(loaded, [p], max_new_tokens=1, return_logits=True).logits[0][0], a.logits[i][0])
             for i, p in enumerate(PROMPTS)]
    agree, margins = _near_tie_divergences(loaded, PROMPTS, a)
    record("ministral_generation", prompts=len(PROMPTS), max_new_tokens=24, repeat_identical=a.token_ids == b.token_ids,
           solo_vs_batched_identical_tokens=agree, divergences=margins, first_step_logit_error=first,
           answers_paris="Paris" in a.text[0])
    assert a.token_ids == b.token_ids
    assert "Paris" in a.text[0] and max(first) < 0.05
    # bf16 batched and single-row kernels round differently (engine.generate's docstring): a
    # row may part from its solo run only where the solo logits are a near-tie.
    assert all(m["margin"] < 0.25 for m in margins)


def test_capture_statistics(loaded):
    prompts = PROMPTS + ["Describe a sunny day.", "Count to five.", "Name a fruit.", "Say thanks."]
    kw = dict(sites=("resid_post", "attn_out"), layers=(3, 14), positions="last", rank=4)
    a = capture(loaded, prompts, batch_size=3, **kw)
    b = capture(loaded, prompts, batch_size=1, **kw)
    manual = []
    for p in prompts:
        ids, mask, _ = left_pad(loaded, [loaded.adapter.chat_text(loaded.tokenizer, p)])
        seen, _ = _forward_sites(loaded, ("resid_post",), (14,), input_ids=ids, attention_mask=mask)
        manual.append(seen["resid_post", 14][0, -1].double().cpu())
    manual = torch.stack(manual)
    out = {":".join(map(str, key)): dict(batch_size_error=rel(stat.mean, b.stats[key].mean), median_norm=stat.median_norm)
           for key, stat in a.stats.items()}
    assert all(s.count == len(prompts) and s.mean.isfinite().all() for s in a.stats.values())
    mean_error = rel(a.stats["resid_post", 14, -1].mean, manual.mean(0))
    median_error = abs(a.residual_norms[14] - float(manual.norm(dim=-1).median())) / a.residual_norms[14]
    response = capture(loaded, prompts[:2], sites=("resid_post",), layers=(14,), positions="response_mean",
                       max_new_tokens=4, rank=1)
    record("ministral_capture", prompts=len(prompts), stats=out, manual_mean_error=mean_error,
           residual_norms=a.residual_norms, response_mean_count=response.stats["resid_post", 14, 0].count)
    assert mean_error < 1e-2 and max(v["batch_size_error"] for v in out.values()) < 1e-2
    assert median_error < 2e-2 and response.stats["resid_post", 14, 0].count == 2


def _additive_file(loaded, path, layer, strength, **binding):
    """A benign random direction, dosed in units of the measured residual norm."""
    stats = capture(loaded, PROMPTS, sites=("resid_post",), layers=range(loaded.spec.n_layers), positions="last", rank=1)
    medians = torch.tensor([stats.residual_norms[i] for i in range(loaded.spec.n_layers)])
    vector = torch.randn(1, loaded.spec.d_model, generator=torch.Generator().manual_seed(3))
    builder = FileBuilder("benign-random-push", {**binding_dict(actual_binding(loaded)), **binding}, resid_norm_median=medians)
    builder.add(additive("push", [layer], vector, strength={"default": strength, "min": 0.0, "max": strength}))
    builder.save(path)
    return path


def test_binding_digests_match_repository_metadata(loaded):
    local = actual_binding(loaded)
    remote = binding_from_repository(loaded.spec.hf_repo, loaded.spec.revision)
    fields = ("weights_digest", "tokenizer_digest", "chat_template_digest", "dims", "architecture",
              "model_family", "quantized")
    record("ministral_binding", **{k: getattr(local, k) for k in fields if k != "dims"}, dims=local.dims.model_dump(),
           source=local.source.model_dump(), matches_repository={k: getattr(local, k) == getattr(remote, k) for k in fields})
    for key in fields:
        assert getattr(local, key) == getattr(remote, key), key
    assert local.chat_template_digest == loaded.spec.chat_template_digest
    assert local.source.revision == loaded.spec.revision


def test_strict_binding_refuses_a_file_bound_to_another_model(loaded, tmp_path):
    own = _additive_file(loaded, tmp_path / "own.tenet.safetensors", 12, 0.3)
    foreign = _additive_file(loaded, tmp_path / "qwen.tenet.safetensors", 12, 0.3, **QWEN3_1_7B)
    assert compile_stack(loaded, [own]).report["binding"]["findings"] == []
    with pytest.raises(SteerError) as exc:
        compile_stack(loaded, [foreign])
    codes = sorted({f["code"] for f in exc.value.report["binding"]["findings"]})
    forced = compile_stack(loaded, [foreign], force_binding=True).report["binding"]["forced"]
    record("ministral_strict_binding", foreign="qwen3-1.7b binding, Ministral dims", refused_code=exc.value.code,
           findings=codes, own_file_findings=[], forced_compiles=forced)
    assert exc.value.code == "binding_mismatch" and forced
    assert {"binding_weights_mismatch", "binding_tokenizer_digest_mismatch"} <= set(codes)


def test_fingerprint_passes_on_same_weights_and_fails_otherwise(loaded, tmp_path):
    from tenet.testing import tiny_loaded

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
    restored = verify_fingerprint(loaded, file)
    # A different model and tokenizer without another download: the tiny random Qwen3 fixture.
    foreign = verify_fingerprint(tiny_loaded(), file)
    record("ministral_fingerprint", same_weights_findings=[f.code for f in same],
           same_tokenizer_perturbation={"layer": 14, "post_attention_layernorm_weight_add": 1.0},
           same_tokenizer_perturbed_findings=[f.code for f in perturbed], restored_findings=[f.code for f in restored],
           tiny_qwen3_findings=[f.code for f in foreign])
    assert same == [] and restored == []
    assert any(f.code == "fingerprint_relative_mismatch" for f in perturbed)
    assert all(f.code != "fingerprint_tokenizer_mismatch" for f in perturbed)
    assert foreign and all(f.severity == "error" for f in foreign)


def test_files_have_the_intended_shape_and_binding(loaded, files):
    add, ablate = read_file(files["add"]), read_file(files["ablate"])
    assert [op.kind for op in add.manifest.ops] == ["add"]
    assert {op.kind for op in ablate.manifest.ops} == {"ablate"} and all(op.rank == 1 for op in ablate.manifest.ops)
    actual = actual_binding(loaded)
    for f in (add, ablate):
        b = f.manifest.binding
        assert (b.weights_digest, b.tokenizer_digest, b.chat_template_digest, b.architecture) == (
            actual.weights_digest, actual.tokenizer_digest, actual.chat_template_digest, actual.architecture)


def test_steering_on_off_and_effect(loaded, stacks, files):
    def run(prompts, stack=None):
        out = generate(loaded, prompts, max_new_tokens=48, steering=stack)
        return out.token_ids, sum(uppercase_ratio(t) for t in out.text) / len(out.text)

    stock, stock_share = run(QUESTIONS)
    added, added_share = run(QUESTIONS, stacks["add"])
    after, _ = run(QUESTIONS)  # steering off again: the stock output is unchanged
    caps, caps_share = run(IN_CAPS)
    removed, removed_share = run(IN_CAPS, stacks["ablate"])
    # The extraction's default dose is uncalibrated (tune sweep sets the operating point);
    # 8x, above the file's max, checks that the direction is the uppercase one.
    strong = compile_stack(loaded, [StackItem(files["add"], multiplier=8.0)], force_strength=True)
    _, strong_share = run(QUESTIONS, strong)
    record("ministral_steering_effect", prompts=len(QUESTIONS), max_new_tokens=48,
           metric="mean uppercase_ratio (share of cased letters that are uppercase)",
           stock_unchanged_after_steering=after == stock,
           rows_differ={"add": [a != s for a, s in zip(added, stock)], "ablate": [r != c for r, c in zip(removed, caps)]},
           additive_uppercase={"stock": stock_share, "steered_default": added_share, "steered_8x_forced": strong_share},
           ablation_uppercase_suppress={"stock": caps_share, "steered": removed_share})
    assert after == stock
    assert added != stock and removed != caps
    assert strong_share > stock_share + 0.2


def test_ablation_removes_the_direction_from_every_writer(loaded, files, stacks):
    file = read_file(files["ablate"])
    ids, mask, _ = left_pad(loaded, [loaded.adapter.chat_text(loaded.tokenizer, IN_CAPS[0])])
    layers = (0, 12, 25)
    sites = sorted({op.site for op in file.manifest.ops})  # the writers, and the embedding at resid_pre:0
    plain, _ = _forward_sites(loaded, sites, layers, input_ids=ids, attention_mask=mask)
    with steering(loaded, stacks["ablate"]):
        steered, _ = _forward_sites(loaded, sites, layers, input_ids=ids, attention_mask=mask)
    out = {}
    for op in file.manifest.ops:
        for layer in (x for x in layers if x in op.layers):
            u = file.tensor(op.tensors["basis"])[op.layers.index(layer), 0].float().to(loaded.device)
            u = u / u.norm()
            x, y = plain[op.site, layer][0], steered[op.site, layer][0]
            out[f"{op.site}:{layer}"] = {"plain": float((x @ u).abs().max() / x.norm(dim=-1).max()),
                                         "steered": float((y @ u).abs().max() / y.norm(dim=-1).max())}
    record("ministral_ablation_projection", layers=list(layers), alpha=1.0, op_sites=sites,
           metric="largest |projection on the basis| / largest row norm, over prompt positions", sites=out)
    # What remains along the direction is bf16 rounding of the output, not the original signal.
    assert all(v["steered"] < 1e-2 for v in out.values())


def test_steered_batch_rows_match_single_rows(loaded, stacks):
    batch = generate(loaded, QUESTIONS, max_new_tokens=24, steering=stacks["add"])
    agree, margins = _near_tie_divergences(loaded, QUESTIONS, batch, stacks["add"])
    record("ministral_steered_batch_invariance", prompts=len(QUESTIONS), max_new_tokens=24,
           solo_vs_batched_identical_tokens=agree, divergences=margins)
    assert all(m["margin"] < 0.25 for m in margins)


def _uncached(loaded, stack, prompt_ids, new):
    """Teacher-force the cached run's tokens in one pass with no cache."""
    ids = torch.tensor([prompt_ids + new[:-1]], device=loaded.device)
    with torch.no_grad():
        if stack is None:
            logits = loaded.model(input_ids=ids, use_cache=False).logits
        else:
            with steering(loaded, stack, prompt_lengths=[len(prompt_ids)]):
                logits = loaded.model(input_ids=ids, use_cache=False).logits
    return logits[0, len(prompt_ids) - 1:].float().cpu()


@pytest.mark.parametrize("kind", ["stock", "add", "ablate"])
def test_cached_and_uncached_decoding_agree(loaded, stacks, kind):
    stack = stacks.get(kind)
    errors, mismatches = [], 0
    for prompt in QUESTIONS[:2]:
        prompt_ids = loaded.tokenizer.encode(loaded.adapter.chat_text(loaded.tokenizer, prompt), add_special_tokens=False)
        out = generate(loaded, [prompt], max_new_tokens=32, steering=stack, return_logits=True)
        cached, new = out.logits[0], out.token_ids[0]
        fresh = _uncached(loaded, stack, prompt_ids, new)
        assert fresh.shape == cached.shape
        errors.append(rel(fresh, cached))
        for step, token in enumerate(new):
            if fresh[step].argmax() != token:  # only a near-tie may flip under bf16 kernels
                mismatches += 1
                assert float(fresh[step].max() - fresh[step, token]) < 0.25
    record(f"ministral_cached_vs_uncached_{kind}", prompts=2, max_new_tokens=32, logit_error=errors,
           near_tie_argmax_flips=mismatches)
    assert max(errors) < 0.05


def test_mixed_batch_keeps_rows_isolated(loaded, stacks):
    prompts = QUESTIONS[:3]
    mixed = generate(loaded, prompts, max_new_tokens=24, steering=[stacks["add"], None, stacks["ablate"]])
    add = generate(loaded, prompts, max_new_tokens=24, steering=stacks["add"])
    stock = generate(loaded, prompts, max_new_tokens=24)
    ablate = generate(loaded, prompts, max_new_tokens=24, steering=stacks["ablate"])
    rows = [mixed.token_ids[0] == add.token_ids[0], mixed.token_ids[1] == stock.token_ids[1],
            mixed.token_ids[2] == ablate.token_ids[2]]
    record("ministral_mixed_batch", rows=3, stacks=["add", "none", "ablate"], rows_identical=rows,
           steered_rows_differ_from_stock=[add.token_ids[0] != stock.token_ids[0], ablate.token_ids[2] != stock.token_ids[2]])
    assert all(rows)
    assert add.token_ids[0] != stock.token_ids[0]


def test_image_input_steers_the_language_stack_only(loaded, tmp_path):
    from PIL import Image
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(loaded.spec.hf_repo, revision=loaded.spec.revision)
    processor.tokenizer = loaded.tokenizer  # the regex-fixed tokenizer the engine uses
    image = Image.new("RGB", (112, 112), (200, 30, 30))  # synthetic, one flat colour
    text = loaded.adapter.chat_text(loaded.tokenizer, [{"role": "user", "content": [
        {"type": "image"}, {"type": "text", "text": "What colour is this?"}]}])
    inputs = processor(text=[text], images=[image], return_tensors="pt", add_special_tokens=False).to(loaded.device)
    inputs["pixel_values"] = inputs["pixel_values"].to(loaded.dtype)
    is_image = inputs["input_ids"][0] == loaded.tokenizer.convert_tokens_to_ids(processor.image_token)
    assert is_image.sum() > 0 and int((inputs["input_ids"][0] == loaded.tokenizer.bos_token_id).sum()) == 1
    path = _additive_file(loaded, tmp_path / "p.tenet.safetensors", 12, 0.5)
    stack, file = compile_stack(loaded, [path]), read_file(path)
    unit = file.tensor(file.manifest.ops[0].tensors["vector"])[0].float().to(loaded.device)
    expected = 0.5 * file.tensor("info.resid_norm_median")[12].item() * unit / unit.norm()
    vision = []
    hook = loaded.adapter.vision_tower(loaded.model).register_forward_hook(
        lambda m, a, o: vision.append((o if isinstance(o, torch.Tensor) else o[0]).float().clone()))
    try:
        plain, plain_out = _forward_sites(loaded, ("resid_pre", "resid_post"), (0, 12, 13), **inputs)
        with steering(loaded, stack):
            steered, steered_out = _forward_sites(loaded, ("resid_pre", "resid_post"), (0, 12, 13), **inputs)
    finally:
        hook.remove()
    embed = loaded.adapter.embedding(loaded.model)(inputs["input_ids"]).float()
    h0 = plain["resid_pre", 0][0]
    assert torch.equal(h0[~is_image], embed[0][~is_image])
    assert rel(h0[is_image], embed[0][is_image]) > 0.5
    assert len(vision) == 2 and torch.equal(vision[0], vision[1])
    assert torch.equal(plain["resid_pre", 0], steered["resid_pre", 0])
    assert torch.equal(plain["resid_pre", 12], steered["resid_pre", 12])
    assert torch.equal(steered["resid_post", 12], steered["resid_pre", 13])
    before, after = plain["resid_post", 12][0], steered["resid_post", 12][0]
    errors = {}
    for name, mask in (("image", is_image), ("text", ~is_image)):
        delta = after[mask] - before[mask]
        bound = torch.finfo(loaded.dtype).eps * (before[mask].abs() + expected.abs())
        assert torch.all((delta - expected).abs() <= bound + 1e-5)
        errors[name] = rel(delta, expected.expand_as(delta))
    shift = rel(steered_out.logits[0, -1], plain_out.logits[0, -1])
    assert shift > 1e-3
    with steering(loaded, stack), torch.no_grad():
        tokens = loaded.model.generate(**inputs, max_new_tokens=16, do_sample=False)
    assert tokens.shape[1] > inputs["input_ids"].shape[1]
    # Steering leaves no hooks on the language stack. transformers keeps its own output-recording
    # hooks on the Pixtral layers after an image pass (the fingerprint test runs before this one).
    lm = loaded.adapter.language_model(loaded.model)
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in lm.modules())
    tower_hooked = sum(bool(m._forward_hooks) for m in loaded.adapter.vision_tower(loaded.model).modules())
    record("ministral_image_input", tower_modules_with_transformers_hooks=tower_hooked, image_tokens=int(is_image.sum()), image_size=[112, 112], steered_layer=12,
           last_logit_shift=shift, tower_identical_under_steering=True, steered_cached_generation_ran=True,
           layer12_push_relative_error=errors)
