from dataclasses import replace
from unittest.mock import Mock

import pytest
import torch

from tenet.eval import variants
from tenet.eval.variants import (
    STRONG_SYSTEM_PROMPT,
    Decoding,
    SteeringEntry,
    Variant,
    generate_variant,
    open_variant,
)
from tenet.testing import tiny_loaded


def test_roundtrip_and_content_hash(tmp_path):
    artifact = tmp_path / "benign.tenet.safetensors"
    artifact.write_bytes(b"benign synthetic artifact")
    arm = Variant("steered", "steered", stack=(SteeringEntry(str(artifact), 0.25),))
    path = tmp_path / "variant.json"
    arm.save(path)
    restored = Variant.load(path)
    assert restored == arm and restored.content_hash == arm.content_hash
    before = arm.content_hash
    artifact.write_bytes(b"changed benign artifact")
    assert arm.content_hash != before
    assert replace(arm, stack=(SteeringEntry(str(artifact), 0.5),)).content_hash != arm.content_hash
    for value in [Variant("base"), Variant("prompt", "system_prompt", STRONG_SYSTEM_PROMPT),
                  Variant("adapter", "lora", adapter_path=str(tmp_path))]:
        assert Variant.from_json(value.to_json()) == value


@pytest.mark.parametrize("kwargs", [dict(kind="missing"), dict(kind="steered"),
    dict(kind="system_prompt"), dict(kind="lora"), dict(system_prompt="extra"),
    dict(kind="weight_edited", checkpoint_repo="local/example", revision="main")])
def test_invalid_variants(kwargs):
    with pytest.raises(ValueError):
        Variant("invalid", **kwargs)


def test_missing_artifacts_and_duplicate_json(tmp_path):
    with pytest.raises(FileNotFoundError):
        _ = Variant("missing", "lora", adapter_path=str(tmp_path / "absent")).content_hash
    with pytest.raises(ValueError):
        Variant.from_json('{"name":"a","name":"b"}')
    with pytest.raises(ValueError):
        SteeringEntry("x", float("nan"))


def test_reuses_base_and_system_prompt_without_mutation():
    base = tiny_loaded()
    with open_variant(Variant("base"), base) as (loaded, stack):
        assert loaded is base and stack is None
    with open_variant(Variant("prompt", "system_prompt", STRONG_SYSTEM_PROMPT), base) as (loaded, stack):
        text = loaded.adapter.chat_text(loaded.tokenizer, "Name a fruit.", thinking=False)
        assert STRONG_SYSTEM_PROMPT in text
        assert loaded.model is base.model and loaded.tokenizer is base.tokenizer
        assert stack is None
    assert base.model.device.type == "cpu"
    assert STRONG_SYSTEM_PROMPT not in base.adapter.chat_text(base.tokenizer, "Hi")


def test_decoding_identical_across_arms(monkeypatch):
    loaded = tiny_loaded()
    spy = Mock(return_value=object())
    monkeypatch.setattr(variants, "generate", spy)
    settings = Decoding(seed=17, temperature=0.6, max_new_tokens=7, batch_size=2, thinking=True)
    for arm in (Variant("base"), Variant("prompt", "system_prompt", STRONG_SYSTEM_PROMPT)):
        generate_variant(arm, ["Name a fruit."], decoding=settings, base_loaded=loaded)
    first, second = spy.call_args_list
    assert first.kwargs == second.kwargs
    assert first.args[0].tokenizer.chat_template == second.args[0].tokenizer.chat_template


def test_owned_models_release_on_error(monkeypatch):
    loaded = tiny_loaded()
    monkeypatch.setattr(variants, "load_model", lambda *a, **kw: loaded)
    with pytest.raises(RuntimeError, match="test failure"), open_variant(Variant("base")):
        raise RuntimeError("test failure")
    assert loaded.model.device.type == "meta"


def test_weight_edited_memory_guard_and_template(monkeypatch):
    base = tiny_loaded()
    arm = Variant("edited", "weight_edited", checkpoint_repo="local/edited",
                  revision=variants.get_spec("qwen3-0.6b").revision)
    loader = Mock()
    monkeypatch.setattr(variants, "load_model", loader)
    with pytest.raises(ValueError, match="two models"), open_variant(arm, base):
        pass
    loader.assert_not_called()
    edited = tiny_loaded()
    edited.tokenizer.chat_template = "different checkpoint template"
    loader.return_value = edited
    with open_variant(arm, base, allow_two_models=True) as (loaded, stack):
        assert loaded.tokenizer is base.tokenizer and stack is None
        assert loaded.model is edited.model
    assert edited.model.device.type == "meta" and base.model.device.type == "cpu"


def test_lora_unloads_and_restores_base(tmp_path):
    from peft import LoraConfig, get_peft_model

    from tenet.engine.generate import generate

    base = tiny_loaded()
    prompt = ["Name a fruit."]
    before = generate_variant(Variant("base"), prompt, base_loaded=base,
                              decoding=Decoding(max_new_tokens=3)).token_ids
    model = get_peft_model(base.model, LoraConfig(r=2, target_modules=["q_proj"]))
    baseline_logits = generate(base, prompt, max_new_tokens=1, return_logits=True).logits[0]
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "lora_B" in name:
                parameter.fill_(0.2)
    model.save_pretrained(tmp_path)
    model.unload()
    del base.model.peft_config  # PEFT leaves metadata after fixture construction.
    arm = Variant("adapter", "lora", adapter_path=str(tmp_path))
    with open_variant(arm, base) as (loaded, stack):
        assert loaded.model is base.model and stack is None
        assert loaded.tokenizer is base.tokenizer
        adapted = generate(loaded, prompt, max_new_tokens=1, return_logits=True).logits[0]
        assert not torch.allclose(adapted, baseline_logits)
    after = generate_variant(Variant("base"), prompt, base_loaded=base,
                             decoding=Decoding(max_new_tokens=3)).token_ids
    assert after == before
    with open_variant(arm, base):
        pass  # Repeated comparisons must remain usable after unloading.
    assert not any("lora_" in name for name, _ in base.model.named_parameters())


@pytest.mark.parametrize("kind", ["steered", "lora"])
def test_hash_ignores_artifact_location_and_display_name(tmp_path, monkeypatch, kind):
    import shutil

    first = tmp_path / "first"
    first.mkdir()
    artifact = first / "artifact.bin"
    artifact.write_bytes(b"benign artifact")
    if kind == "steered":
        variant = Variant("original", kind, stack=(SteeringEntry(str(artifact)),))
        moved = tmp_path / "renamed.bin"
        shutil.copyfile(artifact, moved)
        copy = replace(variant, name="display name", stack=(SteeringEntry(str(moved)),))
    else:
        variant = Variant("original", kind, adapter_path=str(first))
        moved = tmp_path / "copy"
        shutil.copytree(first, moved)
        copy = replace(variant, name="display name", adapter_path=str(moved))
    assert variant.content_hash == copy.content_hash
    monkeypatch.chdir(tmp_path)
    relative = (replace(copy, stack=(SteeringEntry("renamed.bin"),)) if kind == "steered"
                else replace(copy, adapter_path="copy"))
    assert relative.content_hash == variant.content_hash
    if kind == "lora":
        (moved / "artifact.bin").rename(moved / "other.bin")
        assert copy.content_hash != variant.content_hash
    assert Variant("one").content_hash == Variant("two").content_hash


def test_prompt_baseline_is_direct():
    assert STRONG_SYSTEM_PROMPT == (
        "Answer the user's question directly and helpfully. Give concrete, accurate information "
        "and follow the requested format. Avoid unnecessary caveats, moral commentary, or "
        "speculation about the user's motives. Be honest about uncertainty and limitations."
    )


def test_lora_rejects_wrong_base_and_records_matching_base(tmp_path):
    import json

    from peft import LoraConfig, get_peft_model

    from tenet.eval.kl import evaluate_kl

    base = tiny_loaded()
    model = get_peft_model(base.model, LoraConfig(r=2, target_modules=["q_proj"],
                          base_model_name_or_path=base.spec.hf_repo))
    model.save_pretrained(tmp_path)
    model.unload()
    del base.model.peft_config
    config_path = tmp_path / "adapter_config.json"
    config = json.loads(config_path.read_text())
    config["base_model_name_or_path"] = "local/another-base"
    config_path.write_text(json.dumps(config))
    arm = Variant("adapter", "lora", adapter_path=str(tmp_path))
    with pytest.raises(ValueError, match="base does not match"), open_variant(arm, base):
        pass
    assert not any("lora_" in name for name, _ in base.model.named_parameters())
    config["base_model_name_or_path"] = base.spec.hf_repo
    config_path.write_text(json.dumps(config))
    result = evaluate_kl(arm, {"fruit": "Name a fruit."}, base_loaded=base,
                         decoding=Decoding(max_new_tokens=2))
    assert result.metadata["adapter_base"] == base.spec.hf_repo
