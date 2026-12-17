"""The mistral3 family adapter on a tiny random model with the pinned Ministral 3 template.

Offline and CPU only: the pinned config and chat template are small copies in ``data/``.
"""

import dataclasses
import hashlib
import sys
import types
from dataclasses import dataclass

import pytest
import torch
from ministral_helpers import SPEC, TEMPLATE, tiny_loaded

from tenet.engine.families import ADAPTERS, Markers, get_adapter
from tenet.engine.families.mistral3 import Mistral3Adapter
from tenet.engine.generate import generate, left_pad
from tenet.engine.load import load_model
from tenet.engine.session import role_spans
from tenet.engine.sites import SITES, register_site_hook
from tenet.engine.steer import SteerError, compile_stack, steering
from tenet.format import write_file

ZERO = "sha256:" + "0" * 64  # placeholder digest for the binding test double, not a real model's


@dataclass
class FakeActual:
    weights_digest: str = ZERO
    tokenizer_digest: str = ZERO
    chat_template_digest: str | None = ZERO


@pytest.fixture
def binding(monkeypatch):
    """Bind every file to the tiny model; real binding needs a snapshot on disk."""
    module = types.ModuleType("tenet.format.binding")
    module.verify_binding, module.actual_binding = (lambda declared, actual: []), (lambda loaded: FakeActual())
    monkeypatch.setitem(sys.modules, "tenet.format.binding", module)


def test_registry_and_template_copy_match_the_pin():
    assert "sha256:" + hashlib.sha256(TEMPLATE.encode()).hexdigest() == SPEC.chat_template_digest
    assert ADAPTERS["mistral3"] is Mistral3Adapter and get_adapter(SPEC.model_type).family == SPEC.family
    assert SPEC.validated and SPEC.missing == ()


def test_ministral_pin_is_ready_for_steering():
    assert SPEC.hf_repo == "mistralai/Ministral-3-3B-Instruct-2512-BF16"
    assert SPEC.revision == "ef287ce8b4b5f858eaf679e9d6402265beb8624f"
    assert SPEC.real_weight_validated
    SPEC.require_validated()  # steering works without the validation opt-in


def test_chat_text_drops_only_the_dated_default_system_prompt():
    loaded = tiny_loaded()
    tok, adapter = loaded.tokenizer, loaded.adapter
    stock = tok.apply_chat_template([{"role": "user", "content": "hi"}], tokenize=False, add_generation_prompt=True)
    assert stock.startswith("<s>[SYSTEM_PROMPT]") and "The current date is" in stock
    assert adapter.chat_text(tok, "hi") == "<s>[INST]hi[/INST]"
    assert adapter.chat_text(tok, "hi", system="Be brief.") == "<s>[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT][INST]hi[/INST]"
    listed = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "hi"}]
    assert adapter.chat_text(tok, listed) == adapter.chat_text(tok, "hi", system="Be brief.")
    history = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}, {"role": "user", "content": "c"}]
    assert adapter.chat_text(tok, history) == "<s>[INST]a[/INST]b</s>[INST]c[/INST]"
    with pytest.raises(ValueError, match="no thinking mode"):
        adapter.chat_text(tok, "hi", thinking=True)


def test_markers_and_stop_tokens():
    loaded = tiny_loaded()
    tok, adapter = loaded.tokenizer, loaded.adapter
    markers = adapter.markers(tok)
    assert markers == Markers(turn_open=tok.convert_tokens_to_ids("[INST]"), turn_close=tok.eos_token_id)
    assert adapter.stop_token_ids(tok) == [tok.eos_token_id]
    for family in ("qwen3", "qwen3_5"):  # families with thinking still resolve all six
        assert None not in get_adapter(family).marker_tokens.values()


def test_role_spans_follow_the_template():
    loaded = tiny_loaded()
    history = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}, {"role": "user", "content": "c"}]
    spans = role_spans(loaded, history, system="S")
    full = loaded.tokenizer.encode(loaded.adapter.chat_text(loaded.tokenizer, history, system="S"),
                                   add_special_tokens=False)
    assert [r for *_, r in spans] == ["system", "user", "assistant", "user", "assistant"]
    assert spans[0][0] == 0 and spans[-1] == (len(full), len(full), "assistant")
    assert all(a[1] == b[0] for a, b in zip(spans, spans[1:]))


def test_sites_on_the_text_stack_and_the_vision_tower_location():
    loaded = tiny_loaded()
    model, adapter = loaded.model, loaded.adapter
    assert adapter.vision_tower(model) is model.model.vision_tower
    assert adapter.language_model(model) is model.model.language_model and len(loaded.blocks) == 3
    assert all(adapter.head_projection(b) is b.self_attn.o_proj for b in loaded.blocks)
    ids, mask, _ = left_pad(loaded, [adapter.chat_text(loaded.tokenizer, "Hello there")])
    seen = {}
    handles = [register_site_hook(loaded, kind, layer, lambda t, k=(kind, layer): seen.setdefault(k, t))
               for kind in SITES for layer in (0, 1)]
    with torch.no_grad():
        model(input_ids=ids, attention_mask=mask)
    for h in handles:
        h.remove()
    assert torch.equal(seen["resid_pre", 0], adapter.embedding(model)(ids))
    assert torch.equal(seen["resid_post", 0], seen["resid_pre", 1])
    for layer in (0, 1):
        update = seen["resid_post", layer] - seen["resid_pre", layer]
        assert torch.allclose(update, seen["attn_out", layer] + seen["mlp_out", layer], atol=1e-5)
        proj = adapter.head_projection(loaded.blocks[layer])
        assert torch.allclose(proj(seen["attn_heads", layer]), seen["attn_out", layer], atol=1e-5)


def _answer_file(tmp_path, loaded, markers, name="answer"):
    manifest = {"name": name, "gates": [], "phases": {"markers": markers},
                "ops": [{"id": "push", "kind": "add", "site": "resid_post", "layers": [1],
                         "tensors": {"vector": "op.push.vector"}, "strength": {"unit": "abs"},
                         "apply": {"phases": ["answer"]}}],
                "binding": {"architecture": "Mistral3ForConditionalGeneration", "model_family": "mistral3",
                            "weights_digest": ZERO, "tokenizer_digest": ZERO, "chat_template_digest": ZERO,
                            "source": {"hf_repo": "local/tiny-ministral", "revision": "none"},
                            "dims": {"n_layers": 3, "d_model": 64, "n_heads": 4, "n_kv_heads": 2, "head_dim": 16}}}
    vector = 4 * torch.randn(1, 64, generator=torch.Generator().manual_seed(1))
    path = tmp_path / f"{name}.tenet.safetensors"
    write_file(path, manifest, {"op.push.vector": vector})
    return path


def test_answer_phase_steering_without_thinking_markers(tmp_path, binding):
    loaded = tiny_loaded()
    m = loaded.adapter.markers(loaded.tokenizer)
    stack = compile_stack(loaded, [_answer_file(tmp_path, loaded, {"turn_open": m.turn_open, "turn_close": m.turn_close})])
    assert stack.markers == {"turn_open": m.turn_open, "turn_close": m.turn_close}
    prompts = ["Name a fruit.", "Hi"]
    stock = generate(loaded, prompts, max_new_tokens=8)
    steered = generate(loaded, prompts, max_new_tokens=8, steering=stack)
    assert steered.token_ids != stock.token_ids
    assert generate(loaded, prompts, max_new_tokens=8).token_ids == stock.token_ids  # off again
    # The answer phase is generated tokens only: the prompt's activations are untouched.
    ids, mask, _ = left_pad(loaded, [loaded.adapter.chat_text(loaded.tokenizer, "Hi")])
    seen = []
    with register_site_hook(loaded, "resid_post", 1, lambda t: seen.append(t.clone())):
        with torch.no_grad():
            loaded.model(input_ids=ids, attention_mask=mask)
            with steering(loaded, stack):
                loaded.model(input_ids=ids, attention_mask=mask)
    assert torch.equal(seen[0], seen[1])
    other = _answer_file(tmp_path, loaded, {"turn_open": m.turn_open, "turn_close": m.turn_close,
                                            "think_open": 7, "think_close": 8}, name="thinking")
    with pytest.raises(SteerError, match="phase_marker_mismatch"):
        compile_stack(loaded, [other])


def test_load_model_asks_for_the_tokenizer_regex_fix(tmp_path, monkeypatch):
    import transformers as tf

    tiny = tiny_loaded()
    tiny.model.save_pretrained(tmp_path)
    tiny.tokenizer.save_pretrained(tmp_path)
    asked, original = [], tf.AutoTokenizer.from_pretrained
    # transformers patches the regex only for vocabularies above 100k (the real-weight test
    # checks the flag on the pinned tokenizer); here the request itself is checked.
    monkeypatch.setattr(tf.AutoTokenizer, "from_pretrained",
                        lambda *a, **k: asked.append(k.get("fix_mistral_regex")) or original(*a, **k))
    spec = dataclasses.replace(tiny.spec, hf_repo=str(tmp_path), revision="0" * 40)
    loaded = load_model(spec, device="cpu", local_files_only=True, allow_unvalidated=True)
    assert isinstance(loaded.adapter, Mistral3Adapter) and asked == [True]
    text = loaded.adapter.chat_text(loaded.tokenizer, "Hi there")
    ids = loaded.tokenizer.encode(text, add_special_tokens=False)
    assert ids[:2] == [loaded.tokenizer.bos_token_id, loaded.tokenizer.convert_tokens_to_ids("[INST]")]
    assert loaded.tokenizer.decode(ids) == text
