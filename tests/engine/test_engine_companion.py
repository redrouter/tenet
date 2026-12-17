"""Companion adapters on the tiny CPU model: applied per row before steering, never merged."""

import pytest
import torch

from tenet.engine.generate import generate, left_pad, render
from tenet.engine.steer import SteerError, compile_stack, steering
from tenet.export.base import ExportError, targets
from tenet.format import read_file, write_file
from tenet.format.binding import binding_from_snapshot
from tenet.format.build import FileBuilder, directional_ablation
from tenet.serve.vllm.tables import check_file
from tenet.testing import tiny_loaded
from tests.format.format_helpers import write_lora

TARGET = "model.layers.1.mlp.down_proj"  # 128 -> 64
PROMPTS = ["Name a fruit.", "Write a short poem about rivers.", "Hi"]


def factors(seed, rank=2):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(rank, 128, generator=g) * 0.2, torch.randn(64, rank, generator=g) * 0.2


@pytest.fixture
def base(tmp_path):
    loaded = tiny_loaded()
    snapshot = tmp_path / "base"
    loaded.model.save_pretrained(snapshot)
    loaded.tokenizer.save_pretrained(snapshot)
    actual = binding_from_snapshot(snapshot, cache_path=tmp_path / "binding.sqlite")
    binding = {k: getattr(actual, k) for k in ("weights_digest", "tokenizer_digest", "chat_template_digest",
                                               "dims", "source", "architecture", "model_family")}
    return loaded, actual, binding


def make(tmp_path, binding, name, seed=None):
    """A benign file ablating one direction at mlp_out 1, optionally with a companion on its writer."""
    root, binding = tmp_path / name, dict(binding)
    if seed is not None:
        entry = write_lora(root / "companion" / "adapter_model.safetensors", {TARGET: factors(seed)})
        binding["adapters"] = [{**entry, "base_weights_digest": binding["weights_digest"]}]
    u = torch.nn.functional.normalize(torch.randn(1, 64, generator=torch.Generator().manual_seed(5)), dim=-1)
    root.mkdir(exist_ok=True)
    path = root / f"{name}.tenet.safetensors"
    FileBuilder(name, binding).add(directional_ablation("cut", [1], u, site="mlp_out")).save(path)
    return path


def logits(loaded, compiled, texts):
    ids, mask, _ = left_pad(loaded, render(loaded, texts))
    with steering(loaded, compiled) if compiled is not None else torch.no_grad():
        return loaded.model(input_ids=ids, attention_mask=mask).logits


@torch.no_grad()
def merged(loaded, compiled, texts, seed):
    """Reference: the same ops on a base whose weight really holds W + (alpha/r) B A."""
    A, B = factors(seed)
    weight = loaded.model.get_submodule(TARGET).weight
    original = weight.detach().clone()
    weight.copy_(original + 2 * (B @ A))  # write_lora sets alpha = 2 * rank
    try:
        return logits(loaded, compiled, texts)
    finally:
        weight.copy_(original)


@torch.no_grad()
def test_companion_matches_merged_weights_and_leaves_base_untouched(base, tmp_path):
    loaded, actual, binding = base
    before = {k: v.clone() for k, v in loaded.model.state_dict().items()}
    plain = compile_stack(loaded, [make(tmp_path, binding, "plain")], actual=actual)
    repaired = compile_stack(loaded, [make(tmp_path, binding, "repaired", seed=1)], actual=actual)
    assert repaired.report["files"][0]["companions"] and not plain.companions
    got = logits(loaded, repaired, PROMPTS)
    torch.testing.assert_close(got, merged(loaded, plain, PROMPTS, seed=1), rtol=1e-5, atol=1e-5)
    assert not torch.allclose(got, logits(loaded, plain, PROMPTS), atol=1e-3)
    for key, value in loaded.model.state_dict().items():
        assert torch.equal(value, before[key])
    assert not any(m._forward_hooks for m in loaded.model.modules())


def test_two_files_with_different_companions_share_one_session(base, tmp_path):
    loaded, actual, binding = base
    one = compile_stack(loaded, [make(tmp_path, binding, "one", seed=1)], actual=actual)
    two = compile_stack(loaded, [make(tmp_path, binding, "two", seed=2)], actual=actual)
    batch = generate(loaded, PROMPTS, steering=[one, two, None], max_new_tokens=3, return_logits=True)
    for i, stack in enumerate([one, two, None]):
        alone = generate(loaded, [PROMPTS[i]], steering=stack, max_new_tokens=3, return_logits=True)
        assert batch.token_ids[i] == alone.token_ids[0]
        torch.testing.assert_close(batch.logits[i], alone.logits[0], rtol=1e-4, atol=1e-4)
    assert batch.logits[0][0].ne(batch.logits[1][0]).any()


def test_missing_or_changed_companion_refuses_to_load(base, tmp_path):
    loaded, actual, binding = base
    path = make(tmp_path, binding, "f", seed=1)
    adapter = path.parent / "companion" / "adapter_model.safetensors"
    original = adapter.read_bytes()
    write_lora(adapter, {TARGET: factors(3)})
    with pytest.raises(SteerError) as err:
        compile_stack(loaded, [path], actual=actual)
    assert err.value.code == "adapter_digest_mismatch"
    adapter.unlink()
    with pytest.raises(SteerError) as err:
        compile_stack(loaded, [path], actual=actual)
    assert err.value.code == "adapter_missing"
    adapter.write_bytes(original)
    assert compile_stack(loaded, [path], actual=actual).companions


def test_stack_members_must_agree_and_targets_must_fit(base, tmp_path):
    loaded, actual, binding = base
    one, two = make(tmp_path, binding, "one", seed=1), make(tmp_path, binding, "two", seed=2)
    for stack in ([one, two], [make(tmp_path, binding, "plain"), one]):
        with pytest.raises(SteerError) as err:
            compile_stack(loaded, stack, actual=actual)
        assert err.value.code == "companion_conflict"
    assert len(compile_stack(loaded, [one, one], actual=actual).companions) == 1
    A = factors(1)[0][:, :64]
    for i, (target, out) in enumerate([("model.norm", 64), ("lm_head", 272), ("model.layers.1.mlp.up_proj", 64)]):
        wrong = tmp_path / f"wrong{i}"
        entry = write_lora(wrong / "companion" / "adapter_model.safetensors", {target: (A, torch.ones(out, 2))})
        path = wrong / "wrong.tenet.safetensors"
        adapters = [{**entry, "base_weights_digest": binding["weights_digest"]}]
        FileBuilder("wrong", {**binding, "adapters": adapters}).add(
            directional_ablation("cut", [1], torch.eye(64)[:1], site="mlp_out")).save(path)
        with pytest.raises(SteerError) as err:  # not a linear; outside the blocks; wrong widths
            compile_stack(loaded, [path], actual=actual)
        assert err.value.code == "adapter_target_mismatch", target


def test_exports_and_vllm_refuse_by_name(base, tmp_path):
    _, _, binding = base
    path = make(tmp_path, binding, "f", seed=1)
    for name, module in targets().items():
        with pytest.raises(ExportError) as err:
            module.export(path, tmp_path / "out" / name)
        assert err.value.code == "unsupported_companion_adapter", name
    with pytest.raises(SteerError) as err:
        check_file(read_file(path))
    assert err.value.code == "unsupported_companion_adapter"


@pytest.mark.parametrize("field,value", [("alpha", 40.0), ("id", "other"), ("rank", 3),
                                         ("target_modules", ["model.layers.0.mlp.down_proj"])])
def test_stack_checks_all_companion_behavior_fields(base, tmp_path, field, value):
    loaded, actual, binding = base
    one, two = make(tmp_path, binding, "one", seed=1), make(tmp_path, binding, "two", seed=1)
    file = read_file(two)
    obj = file.manifest.to_json_obj()
    obj["binding"]["adapters"][0][field] = value
    write_file(two, obj, {k: file.tensor(k) for k in file.raw})
    with pytest.raises(SteerError) as err:
        compile_stack(loaded, [one, two], actual=actual)
    assert err.value.code == "companion_conflict"


def test_stack_verifies_each_files_own_companion(base, tmp_path):
    loaded, actual, binding = base
    one, two = make(tmp_path, binding, "one", seed=1), make(tmp_path, binding, "two", seed=1)
    assert len(compile_stack(loaded, [one, two], actual=actual).companions) == 1
    adapter = two.parent / "companion/adapter_model.safetensors"
    write_lora(adapter, {TARGET: factors(2)})
    with pytest.raises(SteerError) as err:
        compile_stack(loaded, [one, two], actual=actual)
    assert err.value.code == "adapter_digest_mismatch"
    adapter.unlink()
    with pytest.raises(SteerError) as err:
        compile_stack(loaded, [one, two], actual=actual)
    assert err.value.code == "adapter_missing"
