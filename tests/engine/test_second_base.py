"""The second pinned base: Ministral 3 3B Instruct 2512.

Offline checks use the pinned revision's ``config.json`` (a 1.6 KB copy in ``data/``);
the network test re-reads repository metadata and the tokenizer, never the weights.
"""
import dataclasses
import json
import os
from pathlib import Path

import pytest
import torch
import transformers as tf

from tenet.engine.families import ADAPTERS, FamilyAdapter
from tenet.engine.load import load_model
from tenet.engine.models import MODELS, ModelNotValidated, ModelSpec, get_spec, spec_mismatches
from tenet.format.binding import _describe, verify_binding
from tenet.format.manifest import Binding, Source

SPEC = MODELS["ministral-3-3b"]
CONFIG = json.loads((Path(__file__).parent / "data" / "ministral-3-3b-instruct-2512-bf16.config.json").read_text())
# Read with binding_from_repository on 2026-12-10 (metadata only; docs/models.md).
MINISTRAL = dict(
    weights_digest="sha256:71072d41848abe99b31f3921b0315d1b9f7fc77d20dbc8d7412eac823d9a212d",
    tokenizer_digest="sha256:d5f6046775b112f0e2d456ee9dba450684ab964fe5c4e231599bdc6773028135",
    chat_template_digest=SPEC.chat_template_digest,
)
# The recorded Qwen3-1.7B worked example (tests/format/test_binding.py).
QWEN3_1_7B = dict(
    weights_digest="sha256:0692f75e0c2663acf8c864f862d484a1ac8f02a9f6853c091c4fb6e9bfc9896c",
    tokenizer_digest="sha256:aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    chat_template_digest=MODELS["qwen3-1.7b"].chat_template_digest,
)
QWEN3_CONFIG = dict(architectures=["Qwen3ForCausalLM"], model_type="qwen3", num_hidden_layers=28,
                    hidden_size=2048, num_attention_heads=16, num_key_value_heads=8, head_dim=128)


def _config(**text) -> tf.Mistral3Config:
    raw = json.loads(json.dumps(CONFIG))
    raw["text_config"].update(text)
    if text:  # a tiny random model keeps the pinned layout with small widths
        raw["vision_config"].update(hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                                    num_attention_heads=2, head_dim=16, image_size=56)
    return tf.Mistral3Config(**{k: v for k, v in raw.items() if k not in ("architectures", "model_type")})


def _actual(config: dict, repo: str, revision: str, digests: dict):
    return _describe(config, **digests, source=Source(hf_repo=repo, revision=revision))


def test_registry_entry_matches_the_pinned_config():
    assert get_spec("mistralai/Ministral-3-3B-Instruct-2512-BF16", for_steering=False) is SPEC
    assert SPEC.revision == "ef287ce8b4b5f858eaf679e9d6402265beb8624f"
    assert (SPEC.licence, SPEC.family, SPEC.thinking, SPEC.vision) == ("apache-2.0", "mistral3", False, True)
    assert spec_mismatches(SPEC, _config()) == []
    assert SPEC.attention_blocks == tuple(range(26))  # no layer_types: every block is softmax
    assert "quantization_config" not in CONFIG  # the bf16 reference, not the FP8 repository
    wrong = dataclasses.replace(SPEC, n_layers=28, d_model=2048)
    assert [p.split(":")[0] for p in spec_mismatches(wrong, _config())] == ["n_layers", "d_model", "attention_blocks"]


def test_spec_validation_refuses_unknown_or_inconsistent_facts():
    base = {**SPEC.__dict__}
    with pytest.raises(ValueError, match="licence"):
        ModelSpec(**{**base, "licence": "llama3.1"})
    with pytest.raises(ValueError, match="chat_template_digest"):
        ModelSpec(**{**base, "chat_template_digest": "cd8b19"})
    with pytest.raises(ValueError, match="lists nothing missing"):
        ModelSpec(**{**base, "missing": ("a stand-in blocker",)})
    assert ModelSpec(**{**base, "licence": None, "default_system_prompt": None}).licence is None


def test_strict_binding_refuses_a_file_bound_to_another_model():
    ministral = _actual(CONFIG, SPEC.hf_repo, SPEC.revision, MINISTRAL)
    qwen = _actual(QWEN3_CONFIG, "Qwen/Qwen3-1.7B", MODELS["qwen3-1.7b"].revision, QWEN3_1_7B)
    assert (ministral.architecture, ministral.model_family) == ("Mistral3ForConditionalGeneration", "mistral3")
    assert ministral.dims.model_dump() == dict(n_layers=26, d_model=3072, n_heads=32, n_kv_heads=8, head_dim=128)
    assert not ministral.quantized
    every = {f"binding_{k}_mismatch" for k in ("architecture", "model_family", "dims", "tokenizer_digest",
                                                "chat_template_digest", "weights")}
    for declared_on, loaded in ((qwen, ministral), (ministral, qwen)):
        declared = Binding(**{k: getattr(declared_on, k) for k in Binding.model_fields if hasattr(declared_on, k)})
        assert {f.code for f in verify_binding(declared, loaded)} == every
        assert verify_binding(declared, declared_on) == []


def test_engine_block_assumptions_against_the_pinned_architecture():
    torch.manual_seed(0)
    model = tf.Mistral3ForConditionalGeneration(_config(
        hidden_size=64, intermediate_size=128, num_hidden_layers=3, num_attention_heads=4,
        num_key_value_heads=2, head_dim=16, vocab_size=256)).eval()
    generic = FamilyAdapter()
    lm = generic.language_model(model)
    assert lm is model.model.language_model and type(lm).__name__ == "Ministral3Model"
    blocks = generic.blocks(model)
    assert len(blocks) == 3 and generic.embedding(model) is lm.embed_tokens
    assert generic.final_norm(model) is lm.norm
    for block in blocks:  # writers and the head projection sit where the generic adapter looks
        assert generic.head_projection(block) is block.self_attn.o_proj
        assert generic.mlp(block) is block.mlp
    # Residual hook points: each block's output tensor is the next block's input tensor.
    seen = {}
    hooks = [b.register_forward_pre_hook(lambda m, a, i=i: seen.__setitem__(("pre", i), a[0])) for i, b in enumerate(blocks)]
    hooks += [b.register_forward_hook(lambda m, a, o, i=i: seen.__setitem__(("post", i), o)) for i, b in enumerate(blocks)]
    with torch.no_grad():
        model(input_ids=torch.tensor([[1, 5, 6, 7]]))
    for h in hooks:
        h.remove()
    for i in range(3):
        assert isinstance(seen["post", i], torch.Tensor) and seen["post", i].shape == (1, 4, 64)
    assert torch.equal(seen["post", 0], seen["pre", 1]) and torch.equal(seen["post", 1], seen["pre", 2])
    # The generic lookup misses the Pixtral tower; the family adapter finds it.
    assert generic.vision_tower(model) is None
    assert ADAPTERS[SPEC.family]().vision_tower(model) is model.model.vision_tower


@pytest.fixture
def blocked(monkeypatch):
    """An unvalidated stand-in registered next to the real entries (Ministral is supported)."""
    spec = dataclasses.replace(SPEC, name="blocked-stand-in", hf_repo="local/blocked-stand-in", validated=False,
                               real_weight_validated=False, missing=("a stand-in engine blocker",))
    monkeypatch.setitem(MODELS, spec.name, spec)
    return spec


def test_loading_for_steering_names_what_is_missing(monkeypatch, blocked):
    def no_download(*a, **k):
        pytest.fail("an unvalidated model must be refused before anything is fetched")
    monkeypatch.setattr(tf.AutoConfig, "from_pretrained", no_download)
    with pytest.raises(ModelNotValidated) as exc:
        load_model(blocked.name, device="cpu")
    message = str(exc.value)
    assert blocked.name in message and blocked.revision in message
    assert all(item in message for item in blocked.missing)
    for spec in MODELS.values():
        if spec.validated:
            spec.require_validated(allow_unvalidated=True)


@pytest.mark.skipif(os.environ.get("TENET_RUN_NETWORK_TESTS") != "1",
                    reason="network metadata test; opt in with TENET_RUN_NETWORK_TESTS=1")
def test_pinned_metadata_and_template_facts():
    from huggingface_hub import HfApi

    from tenet.format.binding import binding_from_repository

    for spec in MODELS.values():
        info = HfApi().model_info(spec.hf_repo, revision=spec.revision)
        assert info.sha == spec.revision and info.card_data["license"] == spec.licence
        actual = binding_from_repository(spec.hf_repo, spec.revision)
        assert actual.chat_template_digest == spec.chat_template_digest
        if spec is SPEC:
            assert {k: getattr(actual, k) for k in MINISTRAL} == MINISTRAL
    tok = tf.AutoTokenizer.from_pretrained(SPEC.hf_repo, revision=SPEC.revision)
    single = {t: len(tok.encode(t, add_special_tokens=False)) == 1
              for t in ("[INST]", "[/INST]", "</s>", "[TOOL_CALLS]", "<|im_start|>", "<|im_end|>", "<think>", "<tool_call>")}
    assert single == {"[INST]": True, "[/INST]": True, "</s>": True, "[TOOL_CALLS]": True,
                      "<|im_start|>": False, "<|im_end|>": False, "<think>": False, "<tool_call>": False}
    plain = tok.apply_chat_template([{"role": "user", "content": "hi"}], tokenize=False, add_generation_prompt=True)
    assert "[SYSTEM_PROMPT]" in plain and plain.endswith("[INST]hi[/INST]")
    assert len(tok) == SPEC.vocab_size


def test_qwen_template_pins():
    qwen3 = "sha256:a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8"
    qwen35 = "sha256:a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715"
    expected = {
        "qwen3-0.6b": ("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca", qwen3),
        "qwen3-1.7b": ("Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e", qwen3),
        "qwen3.5-4b": ("Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a", qwen35),
    }
    for name, pin in expected.items():
        spec = get_spec(name)
        assert (spec.hf_repo, spec.revision, spec.chat_template_digest) == pin


def test_real_weight_validation_requires_engine_support():
    with pytest.raises(ValueError, match="requires engine support"):
        dataclasses.replace(SPEC, validated=False, missing=("x",), real_weight_validated=True)


@pytest.mark.parametrize("opt_in", [False, True])
def test_engine_blockers_cannot_be_bypassed(monkeypatch, opt_in, blocked):
    monkeypatch.setenv("TENET_ALLOW_UNVALIDATED", "1" if opt_in else "0")
    with pytest.raises(ModelNotValidated) as exc:
        load_model(blocked, device="cpu", allow_unvalidated=opt_in)
    assert all(item in str(exc.value) for item in blocked.missing)
    with pytest.raises(ModelNotValidated):
        get_spec(blocked.name)
    assert get_spec(blocked.name, for_steering=False) is blocked


@pytest.mark.parametrize("opt_in", ["argument", "environment"])
def test_real_weight_validation_can_run_before_recording_success(tmp_path, monkeypatch, opt_in):
    from tenet.testing import tiny_loaded

    tiny = tiny_loaded()
    tiny.model.save_pretrained(tmp_path)
    tiny.tokenizer.save_pretrained(tmp_path)
    spec = dataclasses.replace(tiny.spec, hf_repo=str(tmp_path), revision="0" * 40,
                               validated=True, missing=(), real_weight_validated=False)
    monkeypatch.delenv("TENET_ALLOW_UNVALIDATED", raising=False)
    monkeypatch.setitem(MODELS, spec.name, spec)
    with pytest.raises(ModelNotValidated, match="no recorded real-weight validation"):
        load_model(spec.name, device="cpu", local_files_only=True)
    with pytest.raises(ModelNotValidated, match="no recorded real-weight validation"):
        get_spec(spec.name)
    if opt_in == "environment":
        monkeypatch.setenv("TENET_ALLOW_UNVALIDATED", "1")
        assert get_spec(spec.name) is spec
    loaded = load_model(spec.name, device="cpu", local_files_only=True,
                        allow_unvalidated=opt_in == "argument")
    assert loaded.spec is spec and not loaded.spec.real_weight_validated
    recorded = dataclasses.replace(spec, real_weight_validated=True)
    monkeypatch.delenv("TENET_ALLOW_UNVALIDATED", raising=False)
    recorded.require_validated()


@pytest.mark.parametrize("dry_run", [False, True])
def test_vllm_cli_refuses_unvalidated_model_before_download(tmp_path, monkeypatch, capsys, dry_run, blocked):
    from tenet.cli.main import main

    def no_download(*a, **k):
        pytest.fail("vLLM must refuse before downloading weights")
    monkeypatch.setattr("huggingface_hub.snapshot_download", no_download)
    args = ["--json", "serve-vllm", "--model", blocked.name, "--files", str(tmp_path)]
    assert main(args + (["--dry-run"] if dry_run else [])) == 3
    payload = json.loads(capsys.readouterr().out)
    assert not payload["ok"] and payload["error"]["code"] == "validation_failed"
    assert all(item in payload["error"]["message"] for item in blocked.missing)


def test_vllm_worker_refuses_unvalidated_model(monkeypatch, blocked):
    from types import SimpleNamespace

    from tenet.serve.vllm.runtime import Worker

    monkeypatch.setattr("tenet.format.binding.binding_from_snapshot", lambda *a, **k: None)
    config = SimpleNamespace(model=blocked.name, snapshot="unused", hf_repo=blocked.hf_repo,
                             revision=blocked.revision, capacity=SimpleNamespace(slots=3))
    vllm_config = SimpleNamespace(speculative_config=None,
                                  parallel_config=SimpleNamespace(tensor_parallel_size=1, pipeline_parallel_size=1),
                                  model_config=SimpleNamespace(enforce_eager=True),
                                  scheduler_config=SimpleNamespace(max_num_seqs=2))
    with pytest.raises(ModelNotValidated) as exc:
        Worker(config, vllm_config, "cpu")
    assert all(item in str(exc.value) for item in blocked.missing)
