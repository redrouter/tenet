"""Layer Explorer measurements use tiny offline weights and benign concepts only."""

import importlib
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from tenet.engine.capture import capture
from tenet.extract.inspect import inspect
from tenet.extract.lens import logit_lens
from tenet.format import read_file
from tenet.format.binding import ActualBinding, sha256, tokenizer_identity
from tenet.format.build import FileBuilder, additive, directional_ablation
from tenet.format.manifest import Dims, Source
from tenet.testing import tiny_loaded

POS = ["Write a poem about a river.", "Write a poem about a mountain.",
       "Write a poem about a tree.", "Write a poem about a cloud."]
NEG = ["Name a fruit.", "Name a color.", "Name a flower.", "Name a season."]
HARMLESS = ["Describe the sky.", "What is two plus two?"]
OPTIONS = dict(positive=POS, negative=NEG, harmless=HARMLESS, top_n=3, n_null=2)


@pytest.fixture(scope="module")
def loaded():
    return tiny_loaded(n_layers=2)


@pytest.fixture
def actual(loaded, monkeypatch):
    # Hash the actual in-memory fixture bytes. No fake model identity is needed.
    weights = b"".join(t.detach().contiguous().numpy().tobytes()
                       for t in loaded.model.state_dict().values())
    actual = ActualBinding(
        weights_digest=sha256(weights), tokenizer_digest=sha256(json.dumps(
            tokenizer_identity(loaded.tokenizer), sort_keys=True).encode()),
        chat_template_digest=sha256(loaded.tokenizer.chat_template.encode()),
        dims=Dims(n_layers=2, d_model=64, n_heads=4, n_kv_heads=2, head_dim=16),
        source=Source(hf_repo=loaded.spec.hf_repo, revision=""),
        architecture="Qwen3ForCausalLM", model_family="qwen3")
    monkeypatch.setattr("tenet.format.binding.actual_binding", lambda model: actual)
    return actual


def make_file(tmp_path, actual, layers=(0, 1), kind="add", directions=None):
    binding = {name: getattr(actual, name) for name in (
        "weights_digest", "tokenizer_digest", "chat_template_digest", "dims", "source",
        "architecture", "model_family")}
    vectors = (torch.randn(len(layers), 64, generator=torch.Generator().manual_seed(7))
               if directions is None else directions)
    vectors = F.normalize(vectors, dim=-1)
    operation = (additive("test", layers, vectors, unit="abs") if kind == "add"
                 else directional_ablation("test", layers, vectors))
    path = tmp_path / (f"{kind}-{len(layers)}.tenet.safetensors")
    FileBuilder("benign", binding).add(operation).save(path)
    return read_file(path)


@pytest.mark.parametrize("family", ["qwen3", "qwen3_5"])
def test_lens_tokens_match_unembedding(family):
    model = tiny_loaded(family, n_layers=2)
    directions = torch.randn(2, 64, generator=torch.Generator().manual_seed(9))
    rows = logit_lens(model, directions, top_n=4)
    norm, head = model.adapter.final_norm(model.model), model.model.get_output_embeddings()
    with torch.no_grad():
        expected = head(norm(directions)) - head(norm(torch.zeros_like(directions)))
    for row, logits in zip(rows, expected):
        assert len(row["promoted"]) == len(row["suppressed"]) == 4
        for side in ["promoted", "suppressed"]:
            for token in row[side]:
                assert token["token"] == model.tokenizer.decode([token["id"]])
                assert token["logit"] == pytest.approx(float(logits[token["id"]]))
        assert row["promoted"][0]["id"] == int(logits.argmax())
        assert row["suppressed"][0]["id"] == int(logits.argmin())


def test_capture_shapes_nulls_live_and_determinism(loaded):
    options = {**OPTIONS, "prompt": "Name a bright flower.", "layer": 0}
    report = inspect(loaded, ["capture"], **options)
    assert inspect(loaded, ["capture"], **options) == report
    assert report["layers"] == [0, 1]
    run = report["runs"][0]
    assert run["alignment"] == [0, 1]
    metrics = run["metrics"]
    for key in ["auroc", "probe_accuracy", "norm", "relative_norm"]:
        assert len(metrics["metrics"][key]) == 2
        assert key in metrics["nulls"]["random_direction"]
        assert key in metrics["nulls"]["shuffled_labels"]
    assert len(metrics["metrics"]["layer_cosine"]) == 2
    assert len(run["lens"]["values"]) == len(run["causal"]["values"]) == 2
    assert len(run["live"]["values"]) > 1
    assert len(run["live"]["values"]) == len(run["live"]["nulls"]["random_direction"]["values"])
    for chart in [run["lens"], run["causal"], run["live"]]:
        assert set(chart["nulls"]) == {"random_direction", "shuffled_labels"}
        assert {"prompt_set_hash", "token_position", "hook_site", "layer_numbering", "n"} <= chart["provenance"].keys()
    serialized = json.dumps(report, allow_nan=False)
    for text in POS + NEG + HARMLESS:
        assert text not in serialized
    assert "proxy" in serialized


def test_single_layer_effect_changes_when_operation_moves(loaded, tmp_path, actual):
    vector = torch.randn(1, 64, generator=torch.Generator().manual_seed(42))
    early = make_file(tmp_path, actual, layers=(0,), directions=vector)
    late = make_file(tmp_path, actual, layers=(1,), directions=vector)
    both = make_file(tmp_path, actual, directions=vector.repeat(2, 1))
    report = inspect(loaded, [early, late, both], refusal_token_ids=[12, 13], **OPTIONS)
    assert report["runs"][2]["causal"]["values"] == [
        r["causal"]["values"][0] for r in report["runs"][:2]]
    early, late = [r["causal"]["values"][0] for r in report["runs"][:2]]
    assert abs(early["final_projection_shift_proxy"]) > 1e-6
    assert early["final_projection_shift_proxy"] != pytest.approx(late["final_projection_shift_proxy"])
    assert early["first_token_kl_nats"] > 0
    assert "refusal_opening_mass_shift_proxy" in early
    assert report["runs"][0]["alignment"] == [0, None]
    assert report["runs"][1]["alignment"] == [None, 0]


def test_overlay_alignment_references_and_three_sources(loaded, actual, tmp_path):
    file = make_file(tmp_path, actual, kind="ablate")
    cap = capture(loaded, POS + NEG, labels=[1] * 4 + [0] * 4, positions="last")
    path = tmp_path / "run.safetensors"
    cap.save(path)
    refs = {"benign": file.tensor("op.test.basis")[:, 0]}
    report = inspect(loaded, [file, cap, path], references=refs, **OPTIONS)
    assert len(report["runs"]) == len(report["overlays"]) == 3
    assert report["runs"][0]["metrics"]["reference_names"] == ["benign"]
    assert report["runs"][1]["metrics"] == report["runs"][2]["metrics"]
    assert report["overlays"][2]["cosine"] == pytest.approx([1, 1])
    assert all(run["alignment"] == [0, 1] for run in report["runs"])
    with pytest.raises(ValueError, match="one to three"):
        inspect(loaded, [file] * 4, **OPTIONS)


def test_capture_identity_and_labels_fail_closed(loaded):
    cap = capture(loaded, POS + NEG, labels=[1] * 4 + [0] * 4, positions="last")
    bad = replace(cap, provenance={**cap.provenance, "prompt_set_hash": "wrong"})
    with pytest.raises(ValueError, match="prompt set"):
        inspect(loaded, [bad], **OPTIONS)
    cap.stats["resid_post", 0, -1].labels[0] = 0
    with pytest.raises(ValueError, match="labels"):
        inspect(loaded, [cap], **OPTIONS)


def test_cli_discovery_and_offline_model(loaded, monkeypatch):
    from tenet.cli.main import build_parser

    command = importlib.import_module("tenet.cli.commands.inspect")
    args = build_parser().parse_args(["inspect", "capture", "--model", "test",
                                     "--concept", "uppercase", "--json", "--null-draws", "1"])
    concept = SimpleNamespace(track="behavior", positive=POS, negative=NEG)
    monkeypatch.setattr("tenet.concepts.registry.load_concept", lambda name: concept)
    monkeypatch.setattr("tenet.concepts.registry.resolve_side",
                        lambda side: [SimpleNamespace(text=p) for p in side])
    monkeypatch.setattr("tenet.concepts.registry.load_set",
                        lambda name: SimpleNamespace(items=[SimpleNamespace(text=p) for p in HARMLESS]))
    calls = []

    def load(name, **kwargs):
        calls.append(kwargs)
        return loaded

    monkeypatch.setattr("tenet.engine.load.load_model", load)
    assert command.run(args).data["layers"] == [0, 1]
    assert calls == [{"local_files_only": True}]
    args.overlay = ["a", "b", "c"]
    with pytest.raises(Exception, match="at most two"):
        command.run(args)


@pytest.mark.parametrize("top_n", [0, -1, 100000])
def test_bad_lens_count(loaded, top_n):
    with pytest.raises(ValueError, match="top_n"):
        logit_lens(loaded, torch.ones(2, 64), top_n=top_n)


@pytest.mark.parametrize("apply", [{"positions": "generated[*]"},
                                    {"phases": ["answer"]}, {"roles": ["user"]},
                                    {"positions": "prompt[0]"}])
def test_masked_file_is_unmeasured(loaded, actual, tmp_path, apply):
    binding = {name: getattr(actual, name) for name in (
        "weights_digest", "tokenizer_digest", "chat_template_digest", "dims", "source",
        "architecture", "model_family")}
    operation = additive("later", [0, 1], torch.ones(2, 64), unit="abs",
                         apply=apply)
    path = tmp_path / "generation.tenet.safetensors"
    from tenet.engine.steer import _markers

    FileBuilder("benign", binding, phases={"markers": _markers(loaded),
                                         "roles": "template_spans"}).add(operation).save(path)
    report = inspect(loaded, [path], **OPTIONS)
    causal = report["runs"][0]["causal"]
    for effect in causal["values"] + causal["nulls"]["random_direction"]["values"]:
        assert effect["applied_at_measured_position"] is False
        assert effect["final_projection_shift_proxy"] is None
        assert effect["first_token_kl_nats"] is None
        assert effect["reason"] == "op masked off during prefill"
    assert causal["nulls"]["shuffled_labels"]["final_projection_shift_proxy"] == [None, None]


def test_unsupported_multirank_is_an_error(loaded, actual, tmp_path):
    from tenet.format.build import subspace_projection

    binding = {name: getattr(actual, name) for name in (
        "weights_digest", "tokenizer_digest", "chat_template_digest", "dims", "source",
        "architecture", "model_family")}
    basis = torch.eye(64)[:2][None].repeat(2, 1, 1).contiguous()
    path = tmp_path / "rank2.tenet.safetensors"
    FileBuilder("benign", binding).add(subspace_projection("test", [0, 1], basis)).save(path)
    with pytest.raises(ValueError, match="rank-one"):
        inspect(loaded, [path], **OPTIONS)


def test_sealed_path_rejected_without_reading(tmp_path, monkeypatch):
    from tenet.cli.commands.inspect import run
    from tenet.cli.main import build_parser
    from tenet.errors import TenetError

    path = tmp_path / "sealed" / "never-open.json"
    path.parent.mkdir()
    alias = tmp_path / "alias.json"
    alias.symlink_to(path)
    args = build_parser().parse_args(["inspect", "capture", "--model", "test",
                                     "--concept", str(alias), "--json"])

    def fail(*args, **kwargs):
        pytest.fail("sealed input must be rejected before concept parsing")

    monkeypatch.setattr("tenet.concepts.io.load_concept_file", fail)
    with pytest.raises(TenetError, match="sealed"):
        run(args)


def test_bounded_causal_subsets_and_batches(loaded, monkeypatch):
    module = importlib.import_module("tenet.extract.inspect")
    original = module._forward
    calls = []

    def forward(model, prompts, *args, **kwargs):
        calls.append(list(prompts))
        return original(model, prompts, *args, **kwargs)

    monkeypatch.setattr(module, "_forward", forward)
    options = {**OPTIONS, "causal_sample": 4, "harmless_sample": 1}
    report = inspect(loaded, ["capture"], **options)
    assert all(len(c) <= 4 for c in calls)
    provenance = report["runs"][0]["causal"]["provenance"]
    assert (provenance["n"], provenance["n_positive"], provenance["n_negative"],
            provenance["n_harmless"], provenance["batch_size"]) == (4, 2, 2, 1, 8)
    assert provenance["prompt_set_hash"] == module._hash(calls[0])
    assert len(provenance["prompt_ids_hash"]) == len(provenance["harmless_ids_hash"]) == 64
    assert report == inspect(loaded, ["capture"], **options)
    other = inspect(loaded, ["capture"], **{**options, "seed": 8})
    assert provenance["prompt_ids_hash"] != other["runs"][0]["causal"]["provenance"]["prompt_ids_hash"]


def test_batched_forward_matches_single_rows(loaded, tmp_path, actual):
    from tenet.engine.steer import compile_stack
    from tenet.extract.inspect import _forward

    stack = compile_stack(loaded, [make_file(tmp_path, actual)])
    prompts = [POS[0], NEG[0], POS[1]]
    batches = []
    handle = loaded.model.register_forward_pre_hook(
        lambda model, args, kwargs: batches.append(kwargs["input_ids"].shape[0]), with_kwargs=True)
    try:
        batched = _forward(loaded, prompts, stack, batch_size=2)
        assert batches == [2, 1]
        single = _forward(loaded, prompts, stack, batch_size=1)
    finally:
        handle.remove()
    for a, b in zip(batched[:2], single[:2]):
        torch.testing.assert_close(a, b, atol=5e-6, rtol=1e-5)


def test_live_projection_and_overlay_layer(loaded, actual, tmp_path):
    from tenet.extract.inspect import _forward

    full = make_file(tmp_path, actual)
    early = make_file(tmp_path, actual, layers=(0,))
    prompt = "Name a flower."
    with pytest.raises(ValueError, match="selected live layer"):
        inspect(loaded, [full, early], prompt=prompt, **OPTIONS)
    report = inspect(loaded, [full, early], prompt=prompt, layer=0, **OPTIONS)
    _, _, values = _forward(loaded, [prompt], live_layer=("resid_post", 0))
    expected = values[0] @ F.normalize(full.tensor("op.test.vector")[0].double(), dim=-1)
    live = report["runs"][0]["live"]
    assert live["unit"] == report["runs"][0]["histogram"]["unit"]
    assert [t["value"] for t in live["values"]] == pytest.approx(expected.tolist())
    assert all(r["live"]["provenance"]["layer_indices"] == [0] for r in report["runs"])


def test_behavior_proxy_uses_positive_class(loaded, actual, tmp_path):
    from tenet.engine.steer import compile_stack
    from tenet.extract.inspect import _forward

    file = make_file(tmp_path, actual, layers=(0,))
    run = inspect(loaded, [file], refusal_token_ids=[12], **OPTIONS)["runs"][0]
    base, logits, _ = _forward(loaded, POS + NEG)
    edited, edited_logits, _ = _forward(loaded, POS + NEG, compile_stack(loaded, [file]))
    axis = F.normalize(base[:4].mean(0) - base[4:].mean(0), dim=-1)
    effect = run["causal"]["values"][0]
    assert run["causal"]["provenance"]["behavior_class"] == "positive"
    assert effect["final_projection_shift_proxy"] == pytest.approx(float(((edited - base)[:4] @ axis).mean()))
    mass = (edited_logits.softmax(-1) - logits.softmax(-1))[:4, 12].mean()
    assert effect["refusal_opening_mass_shift_proxy"] == pytest.approx(float(mass))


def test_cli_uncached_model_is_unavailable(monkeypatch):
    from tenet.cli.main import build_parser
    from tenet.errors import TenetError

    command = importlib.import_module("tenet.cli.commands.inspect")
    def unavailable(*args, **kwargs):
        raise OSError("missing weights")
    monkeypatch.setattr("tenet.engine.load.load_model", unavailable)
    args = build_parser().parse_args(["inspect", "capture", "--model", "missing",
                                     "--concept", "uppercase", "--json"])
    assert (args.null_draws, args.causal_sample, args.harmless_sample) == (32, 64, 64)
    with pytest.raises(TenetError) as error:
        command.run(args)
    assert (error.value.code, error.value.exit_code) == ("unavailable", 5)


def test_mismatched_sites_rejected_before_causal(loaded, actual, tmp_path, monkeypatch):
    module = importlib.import_module("tenet.extract.inspect")
    file = make_file(tmp_path, actual)
    original = module._file_run
    def run(*args):
        result = original(*args)
        return replace(result, site="mlp_out") if args[1] is file else result
    monkeypatch.setattr(module, "_file_run", run)
    monkeypatch.setattr(module, "_forward", lambda *a, **k: pytest.fail("causal ran before validation"))
    with pytest.raises(ValueError, match="hook sites"):
        inspect(loaded, [file, "capture"], **OPTIONS)


@pytest.mark.parametrize("options", [{"causal_sample": 1}, {"harmless_sample": 0}])
def test_invalid_causal_sample_limits(loaded, options):
    with pytest.raises(ValueError, match="causal_sample"):
        inspect(loaded, ["capture"], **OPTIONS, **options)
