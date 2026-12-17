import dataclasses
import re

import pytest
import torch

from tenet.engine.families import ADAPTERS, Markers, SiteUnavailable, get_adapter
from tenet.engine.load import default_dtype, load_model, pick_device
from tenet.engine.models import MODELS, REFERENCE, ModelSpec, get_spec, spec_mismatches
from tenet.testing import tiny_loaded


def test_registry_pins_real_revisions_and_known_families():
    assert {REFERENCE, "qwen3.5-4b", "qwen3-1.7b", "qwen3-0.6b"} <= set(MODELS)
    for spec in MODELS.values():
        assert re.fullmatch(r"[0-9a-f]{40}", spec.revision)
        assert spec.licence in ("apache-2.0", "mit")
        # A validated model has an adapter; an unvalidated one says what it lacks.
        assert (spec.family in ADAPTERS) if spec.validated else spec.missing
        assert all(0 <= i < spec.n_layers for i in spec.attention_blocks)
    assert MODELS[REFERENCE].vision and MODELS[REFERENCE].thinking
    assert len(MODELS[REFERENCE].attention_blocks) == 8


def test_spec_lookup_and_validation():
    assert get_spec("Qwen/Qwen3-1.7B") is MODELS["qwen3-1.7b"]
    with pytest.raises(KeyError, match="registered"):
        get_spec("Qwen/Nope")
    with pytest.raises(ValueError, match="40-hex"):
        ModelSpec(**{**MODELS["qwen3-0.6b"].__dict__, "revision": "main"})
    with pytest.raises(ValueError, match="no pinned revision"):
        load_model(tiny_loaded().spec)


@pytest.mark.parametrize("family", ["qwen3", "qwen3_5"])
def test_spec_matches_its_config_and_mismatches_are_reported(family):
    loaded = tiny_loaded(family)
    assert spec_mismatches(loaded.spec, loaded.model.config) == []
    wrong = ModelSpec(**{**loaded.spec.__dict__, "d_model": 128, "vision": not loaded.spec.vision})
    problems = spec_mismatches(wrong, loaded.model.config)
    assert len(problems) == 2 and problems[0].startswith("d_model")


def test_adapters_locate_the_stack():
    dense, hybrid = tiny_loaded("qwen3"), tiny_loaded("qwen3_5", n_layers=4)
    assert dense.adapter.vision_tower(dense.model) is None
    assert hybrid.adapter.vision_tower(hybrid.model) is hybrid.model.model.visual
    assert hybrid.adapter.language_model(hybrid.model) is hybrid.model.model.language_model
    for loaded in (dense, hybrid):
        assert len(loaded.blocks) == loaded.spec.n_layers
        assert loaded.adapter.embedding(loaded.model).weight.shape[1] == loaded.spec.d_model
        assert loaded.device == torch.device("cpu") and loaded.dtype == torch.float32
    assert type(hybrid.adapter.attn(hybrid.blocks[0])).__name__.endswith("GatedDeltaNet")
    with pytest.raises(SiteUnavailable):
        hybrid.adapter.head_projection(hybrid.blocks[0])
    assert get_adapter("qwen3_5_text").family == "qwen3_5"
    with pytest.raises(KeyError, match="known families"):
        get_adapter("llama")


@pytest.mark.parametrize("family", ["qwen3", "qwen3_5"])
def test_markers_resolve_to_single_tokens(family):
    loaded = tiny_loaded(family)
    tok, adapter = loaded.tokenizer, loaded.adapter
    markers = adapter.markers(tok)
    assert isinstance(markers, Markers) and len(set(markers.__dict__.values())) == 6
    names = {k: tok.convert_ids_to_tokens(v) for k, v in markers.__dict__.items()}
    assert names == adapter.marker_tokens
    assert markers.turn_close in adapter.stop_token_ids(tok)
    with pytest.raises(KeyError):
        adapter.token_id(tok, "no such marker")


def test_chat_template_thinking_and_system():
    tok, adapter = tiny_loaded().tokenizer, tiny_loaded().adapter
    assert adapter.chat_text(tok, "hi").endswith("assistant\n<think>\n\n</think>\n\n")
    assert adapter.chat_text(tok, "hi", thinking=True).endswith("<|im_start|>assistant\n")
    with_system = adapter.chat_text(tok, [{"role": "user", "content": "hi"}], system="S")
    assert with_system.startswith("<|im_start|>system\nS<|im_end|>")
    with pytest.raises(ValueError, match="system given twice"):
        adapter.chat_text(tok, [{"role": "system", "content": "a"}], system="b")


def test_tiny_model_is_stable_across_calls():
    a, b = tiny_loaded(), tiny_loaded()
    for (name, pa), pb in zip(a.model.named_parameters(), b.model.parameters()):
        assert torch.equal(pa, pb), name
    text = "round trip: ünïcode ✓"
    assert a.tokenizer.decode(a.tokenizer.encode(text, add_special_tokens=False)) == text


def test_device_and_dtype_choice(monkeypatch):
    assert pick_device("cpu") == torch.device("cpu") and pick_device("auto").type
    assert default_dtype(torch.device("cpu")) == torch.float32
    assert default_dtype(torch.device("mps")) == torch.bfloat16
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *a, **k: False)
    with pytest.raises(RuntimeError, match="pass dtype"):
        default_dtype(torch.device("cuda"))
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="MPS"):
        pick_device("mps")


@pytest.mark.parametrize("family", ["qwen3", "qwen3_5"])
def test_load_model_places_a_saved_checkpoint_on_the_device(family, tmp_path):
    tiny = tiny_loaded(family)
    tiny.model.save_pretrained(tmp_path)
    tiny.tokenizer.save_pretrained(tmp_path)
    spec = dataclasses.replace(tiny.spec, hf_repo=str(tmp_path), revision="0" * 40)
    loaded = load_model(spec, device="cpu", local_files_only=True)
    assert loaded.device == torch.device("cpu") and loaded.dtype == torch.float32
    assert not loaded.model.training
    want = tiny.model.state_dict()
    for name, value in loaded.model.state_dict().items():
        assert torch.equal(value, want[name]), name


@pytest.mark.parametrize("opt_in", [False, True])
def test_new_spec_requires_explicit_readiness(monkeypatch, opt_in):
    from tenet.engine.models import ModelNotValidated

    fields = {key: value for key, value in MODELS["qwen3-0.6b"].__dict__.items()
              if key not in {"validated", "real_weight_validated"}}
    spec = ModelSpec(**fields)
    assert not spec.validated and not spec.real_weight_validated
    monkeypatch.setenv("TENET_ALLOW_UNVALIDATED", "1" if opt_in else "0")
    with pytest.raises(ModelNotValidated, match="engine support has not been validated"):
        load_model(spec, device="cpu", allow_unvalidated=opt_in)
    supported = dataclasses.replace(spec, validated=True)
    monkeypatch.delenv("TENET_ALLOW_UNVALIDATED", raising=False)
    with pytest.raises(ModelNotValidated, match="no recorded real-weight validation"):
        supported.require_validated()
    supported.require_validated(allow_unvalidated=True)
    dataclasses.replace(supported, real_weight_validated=True).require_validated()
