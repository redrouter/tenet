"""Offline CPU tests, with random tiny weights and benign prompts only."""

import json
import os
from dataclasses import replace

import pytest
import torch
from peft import PeftModel

from tenet.distill import DistillConfig, read_pool
from tenet.distill.trainer import forward_kl, score, train
from tenet.engine.generate import generate
from tenet.engine.load import default_dtype, pick_device
from tenet.engine.steer import StackItem, compile_stack
from tenet.format import read_file, write_file
from tenet.format.binding import binding_from_snapshot
from tenet.format.build import FileBuilder, additive
from tenet.testing import tiny_loaded


@pytest.fixture
def setup(tmp_path, request):
    loaded = tiny_loaded(getattr(request, "param", "qwen3"))
    snapshot = tmp_path / "base"
    loaded.model.save_pretrained(snapshot)
    loaded.tokenizer.save_pretrained(snapshot)
    actual = binding_from_snapshot(snapshot, cache_path=tmp_path / "binding.sqlite")
    binding = {key: getattr(actual, key) for key in
               ("weights_digest", "tokenizer_digest", "chat_template_digest", "dims",
                "source", "architecture", "model_family")}
    path = tmp_path / "teacher.tenet.safetensors"
    vector = torch.randn(1, 64, generator=torch.Generator().manual_seed(7)) * 0.15
    FileBuilder("benign-test", binding).add(
        additive("style", [1], vector, unit="abs")
    ).save(path)
    pool_path = tmp_path / "pool.jsonl"
    pool_path.write_text('\n'.join(json.dumps(row) for row in [
        {"prompt": "Name a fruit.", "kind": "target"},
        {"prompt": "Write a poem.", "kind": "benign"},
    ]) + '\n')
    return loaded, [StackItem(path)], actual, read_pool(pool_path)


def test_forward_kl_direction_and_token_reduction():
    student = torch.tensor([[[2., 0., -1.], [0., 1., 2.]]], requires_grad=True)
    teacher = torch.tensor([[[0., 1., -2.], [3., 0., 0.]]])
    got = forward_kl(student, teacher)
    t, s = teacher.log_softmax(-1), student.log_softmax(-1)
    expected = (t.exp() * (t - s)).sum(-1).mean()
    torch.testing.assert_close(got, expected)
    assert not torch.isclose(got, (s.exp() * (s - t)).sum(-1).mean())
    got.backward()
    assert torch.isfinite(student.grad).all()


def test_kl_falls_adapter_loads_and_base_is_unchanged(setup, tmp_path):
    loaded, stack, actual, pool = setup
    compiled = compile_stack(loaded, stack, actual=actual)
    suffix = loaded.tokenizer.encode("abc", add_special_tokens=False)
    with torch.no_grad():
        teacher = score(loaded, pool.target[0], suffix, stack=compiled)
        initial = forward_kl(score(loaded, pool.target[0], suffix), teacher).item()
    before = {k: v.clone() for k, v in loaded.model.state_dict().items()}
    flags = [p.requires_grad for p in loaded.model.parameters()]
    events = []
    out = tmp_path / "trained"
    summary = train(loaded, stack, pool, out, actual=actual,
                    config=DistillConfig(rank=4, steps=12, lr=0.0005, max_new_tokens=3),
                    progress=events.append)
    assert len(events) == summary["steps"] + 1 == 13
    assert events[-1]["event"] == "distill_step"
    assert summary["gpu_seconds"] == 0 and summary["elapsed_seconds"] > 0
    assert summary["teacher_stack_digests"] == [read_file(stack[0].file).digests.behavior_digest]
    assert all(p.requires_grad == f for p, f in zip(loaded.model.parameters(), flags))
    for key, value in loaded.model.state_dict().items():
        assert torch.equal(value, before[key])
    adapter = PeftModel.from_pretrained(loaded.model, out / "adapter").eval()
    try:
        with torch.no_grad():
            final = forward_kl(score(loaded, pool.target[0], suffix), teacher).item()
        assert final < initial, (initial, final)
        assert generate(loaded, ["Hi"], max_new_tokens=2).token_ids[0]
    finally:
        adapter.unload()
    state = torch.load(out / "runs/latest.pt", weights_only=True)
    assert state["step"] == 12
    serialized = json.dumps(summary)
    assert "Name a fruit" not in serialized and "Write a poem" not in serialized
    assert not {"prompts", "tokens", "completions", "hint"} & set(state)


def test_base_reference_is_unsteered_and_hint_is_teacher_only(setup, tmp_path, monkeypatch):
    import tenet.distill.trainer as module

    loaded, stack, actual, pool = setup
    original = module.score
    suffix = loaded.tokenizer.encode("abc", add_special_tokens=False)
    hint = "Use a cheerful tone."
    compiled = compile_stack(loaded, stack, actual=actual)
    with torch.no_grad():
        expected_base = original(loaded, pool.benign[0], suffix).clone()
        expected_teacher = original(loaded, pool.target[0], suffix, stack=compiled, hint=hint).clone()
    monkeypatch.setattr(module, "_sample", lambda *args: suffix)
    references = []
    def tracked(*args, **kwargs):
        value = original(*args, **kwargs)
        if not torch.is_grad_enabled():
            references.append((kwargs, value.clone()))
            if kwargs.get("stack") is None:
                # While the adapter is disabled, this is exactly the stock forward.
                torch.testing.assert_close(value, expected_base, rtol=0, atol=0)
            else:
                torch.testing.assert_close(value, expected_teacher, rtol=0, atol=0)
        return value
    monkeypatch.setattr(module, "score", tracked)
    result = train(loaded, stack, pool, tmp_path / "anchor", actual=actual,
                   teacher_hint=hint, config=DistillConfig(steps=2, max_new_tokens=2))
    assert [r[0].get("hint") for r in references] == [hint, None, hint, None]
    assert references[0][0]["stack"] is not None
    assert references[1][0]["stack"] is None
    assert result["losses"][1]["base_kl"] > 0  # Student has changed; stock has not.
    assert hint not in json.dumps(result)


def test_resume_matches_uninterrupted_and_rejects_changed_identity(setup, tmp_path):
    loaded, stack, actual, pool = setup
    config = DistillConfig(rank=2, steps=4, lr=0.001, max_new_tokens=2)
    full = train(loaded, stack, pool, tmp_path / "full", config=config, actual=actual)
    partial = tmp_path / "partial"
    # Interrupt after a durable checkpoint; no final adapter is needed to resume.
    def interrupt(event):
        if event.get("step") == 2:
            raise InterruptedError("test interruption")
    with pytest.raises(InterruptedError):
        train(loaded, stack, pool, partial, config=config, actual=actual, progress=interrupt)
    resumed = train(loaded, stack, pool, partial, config=config, actual=actual, resume=True)
    assert full["losses"] == resumed["losses"]
    assert full["adapter_digest"] == resumed["adapter_digest"]
    assert resumed["elapsed_seconds"] > 0
    with pytest.raises(ValueError, match="identity differs"):
        train(loaded, stack, pool, partial, config=replace(config, seed=18), actual=actual, resume=True)
    with pytest.raises(ValueError, match="identity differs"):
        train(loaded, stack, pool, partial, config=config, teacher_hint="Be concise.",
              actual=actual, resume=True)
    with pytest.raises(FileExistsError):
        train(loaded, stack, pool, partial, config=config, actual=actual)



@pytest.mark.parametrize("setup", ["qwen3_5"], indirect=True)
def test_hybrid_text_model_smoke(setup, tmp_path):
    loaded, stack, actual, pool = setup
    result = train(loaded, stack, pool, tmp_path / "hybrid", actual=actual,
                   config=DistillConfig(rank=2, steps=1, max_new_tokens=2))
    assert result["steps"] == 1
    assert result["losses"][0]["teacher_kl"] > 0
    from safetensors.torch import load_file

    tensors = load_file(tmp_path / "hybrid/adapter/adapter_model.safetensors")
    assert tensors and all("language_model.layers." in key for key in tensors)
    assert not any("visual" in key for key in tensors)


def test_scoring_matches_cached_teacher_generation(setup):
    loaded, stack, actual, pool = setup
    opened = read_file(stack[0].file)
    # Generated-only selectors distinguish a true prompt boundary from treating
    # the whole student rollout as a prompt during full-sequence scoring.
    opened.manifest.ops[0].apply.positions = "generated[*]"
    write_file(stack[0].file, opened.manifest, {k: opened.tensor(k) for k in opened.raw})
    compiled = compile_stack(loaded, stack, actual=actual)
    generated = generate(loaded, [pool.target[0]], max_new_tokens=3, steering=compiled,
                         temperature=1.0, return_logits=True)
    with torch.no_grad():
        scored = score(loaded, pool.target[0], generated.token_ids[0], stack=compiled)
    torch.testing.assert_close(scored[0], generated.logits[0], rtol=1e-4, atol=1e-4)


def test_versions_and_objective_controls_prevent_resume(setup, tmp_path, monkeypatch):
    import tenet.distill.trainer as module

    loaded, stack, actual, pool = setup
    out = tmp_path / "versions"
    config = DistillConfig(steps=1, max_new_tokens=1)
    result = train(loaded, stack, pool, out, actual=actual, config=config)
    assert set(result["identity"]["libraries"]) == {"torch", "transformers", "peft", "trl"}
    for changes in (dict(divergence="forward"), dict(jsd_beta=0.2), dict(kl_clip=None),
                    dict(batch_prompts=2), dict(samples_per_prompt=2), dict(warmup_steps=0)):
        with pytest.raises(ValueError, match="identity differs"):
            train(loaded, stack, pool, out, actual=actual, resume=True, config=replace(config, **changes))
    monkeypatch.setattr(module, "version", lambda name: "changed")
    with pytest.raises(ValueError, match="identity differs"):
        train(loaded, stack, pool, out, actual=actual, resume=True, config=config)


def test_cli_json_strength_reports_and_binding_failure(setup, tmp_path, monkeypatch, capsys):
    from tenet.cli.main import main

    loaded, stack, actual, pool = setup
    import tenet.distill.trainer as module
    original = module.compile_stack
    def compile_actual(loaded, stack, **kwargs):
        return original(loaded, stack, actual=actual)
    monkeypatch.setattr(module, "compile_stack", compile_actual)
    monkeypatch.setattr("tenet.engine.load.load_model", lambda *args, **kwargs: loaded)
    argv = ["distill", "--model", "tiny", "--stack", f"{stack[0].file}@100",
            "--pool", str(tmp_path / "pool.jsonl"), "--out", str(tmp_path / "cli"),
            "--steps", "1", "--max-new-tokens", "1", "--divergence", "jsd",
            "--kl-clip", "none", "--json"]
    assert main(argv) == 0
    captured = capsys.readouterr()
    result = json.loads(captured.out)["data"]
    events = [json.loads(line) for line in captured.err.splitlines() if line.startswith("{")]
    assert events[0]["event"] == "teacher_compiled"
    assert events[0]["clamps"] == result["teacher_report"]["clamps"]
    assert result["teacher_report"]["clamps"]
    assert result["identity"]["teacher"][0]["multiplier"] == 100
    assert result["identity"]["config"]["divergence"] == "jsd"
    assert result["identity"]["config"]["kl_clip"] is None
    assert events[-1]["event"] == "distill_step"
    def mismatch(*args, **kwargs):
        return original(loaded, stack, actual=replace(actual, weights_digest="sha256:" + "0" * 64))
    monkeypatch.setattr(module, "compile_stack", mismatch)
    assert main(argv) == 4
    assert not json.loads(capsys.readouterr().out)["ok"]


def test_lock_and_restart_before_checkpoint(setup, tmp_path, monkeypatch):
    import tenet.distill.trainer as module

    loaded, stack, actual, pool = setup
    out = tmp_path / "locked"
    (out / "runs").mkdir(parents=True)
    lock = out / "runs/.lock"
    lock.touch()
    with pytest.raises(FileExistsError):
        train(loaded, stack, pool, out, actual=actual)
    assert lock.exists()
    lock.unlink()
    def crash(*args, **kwargs):
        raise InterruptedError("before checkpoint")
    with monkeypatch.context() as patch:
        patch.setattr(module, "_sample", crash)
        with pytest.raises(InterruptedError):
            train(loaded, stack, pool, out, actual=actual)
    assert not lock.exists()
    result = train(loaded, stack, pool, out, actual=actual,
                   config=DistillConfig(steps=1, max_new_tokens=1))
    assert result["steps"] == 1


def test_batch_sampling_and_warmup_resume(setup, tmp_path, monkeypatch):
    import tenet.distill.trainer as module

    loaded, stack, actual, pool = setup
    original = module._sample
    calls = []
    def tracked(*args):
        calls.append(tuple(args[3:]))
        return original(*args)
    monkeypatch.setattr(module, "_sample", tracked)
    config = DistillConfig(steps=2, batch_prompts=2, samples_per_prompt=2,
                           warmup_steps=3, max_new_tokens=1)
    full = train(loaded, stack, pool, tmp_path / "batch", actual=actual, config=config)
    assert len(calls) == len(set(calls)) == 16
    partial = tmp_path / "batch_resume"
    train(loaded, stack, pool, partial, actual=actual, config=replace(config, steps=1))
    state = torch.load(partial / "runs/latest.pt", weights_only=True)
    assert state["optimizer"]["param_groups"][0]["lr"] == pytest.approx(config.lr / 3)
    resumed = train(loaded, stack, pool, partial, actual=actual, config=config, resume=True)
    assert full["losses"] == resumed["losses"]
    assert full["adapter_digest"] == resumed["adapter_digest"]


def test_training_runs_without_optional_trl(setup, tmp_path, monkeypatch):
    from importlib.metadata import PackageNotFoundError

    import tenet.distill.trainer as module

    loaded, stack, actual, pool = setup
    device = pick_device(os.environ.get("TENET_TEST_DEVICE", "cpu"))
    loaded.model.to(device=device, dtype=default_dtype(device))
    original = module.version
    def no_trl(name):
        if name == "trl":
            raise PackageNotFoundError(name)
        return original(name)
    monkeypatch.setattr(module, "version", no_trl)
    result = train(loaded, stack, pool, tmp_path / "no_trl", actual=actual,
                   config=DistillConfig(steps=1, max_new_tokens=1))
    assert result["identity"]["libraries"]["trl"] is None
    if device.type == "mps":
        assert result["gpu_seconds"] is None
        assert result["gpu_time_method"] == "unmeasured"


def test_repair_companion_reduces_kl_to_stock_on_planted_damage(setup, tmp_path):
    from safetensors.torch import load_file

    loaded, stack, actual, pool = setup
    binding = read_file(stack[0].file).manifest.binding.model_dump()
    damaging = tmp_path / "damaging.tenet.safetensors"
    vector = torch.randn(1, 64, generator=torch.Generator().manual_seed(7)) * 2.0
    FileBuilder("damaging", binding).add(additive("push", [1], vector, unit="abs")).save(damaging)
    suffix = loaded.tokenizer.encode("A short line", add_special_tokens=False)

    def kl_to_stock(stack, prompt="Describe the sea."):  # a benign prompt outside the pool
        with torch.no_grad():
            return forward_kl(score(loaded, prompt, suffix, stack=stack), score(loaded, prompt, suffix)).item()

    steered = compile_stack(loaded, [damaging], actual=actual)
    before = kl_to_stock(steered)
    with torch.no_grad():
        target_reference = score(loaded, pool.target[0], suffix, stack=steered)
        target_edit = forward_kl(score(loaded, pool.target[0], suffix), target_reference).item()
    weights = {k: v.clone() for k, v in loaded.model.state_dict().items()}
    out = tmp_path / "repair"
    summary = train(loaded, [StackItem(damaging)], pool, out, actual=actual, repair=True,
                    config=DistillConfig(rank=4, steps=12, lr=0.005, max_new_tokens=4, kl_clip=None,
                                         warmup_steps=0))
    assert summary["identity"]["mode"] == "repair"
    assert summary["application"] == "repaired_file_with_companion"
    repaired = read_file(out / summary["repaired_file"]["path"])
    [entry] = repaired.manifest.binding.adapters
    assert entry.path == "companion/adapter_model.safetensors" and entry.sha256 == summary["adapter_digest"]
    assert set(load_file(out / entry.path)) == {f"base_model.model.{m}.lora_{r}.weight"
                                                for m in entry.target_modules for r in "AB"}
    assert repaired.manifest.provenance.derived_from[-1].behavior_digest == read_file(damaging).digests.behavior_digest
    assert all(torch.equal(v, weights[k]) for k, v in loaded.model.state_dict().items())
    after = kl_to_stock(compile_stack(loaded, [out / summary["repaired_file"]["path"]], actual=actual))
    assert after < 0.6 * before, (before, after)
    with torch.no_grad():
        repaired_stack = compile_stack(loaded, [out / summary["repaired_file"]["path"]], actual=actual)
        target_kl = forward_kl(score(loaded, pool.target[0], suffix, stack=repaired_stack), target_reference).item()
    # Cancelling the edit everywhere would have target KL equal to target_edit.
    assert target_kl < 0.6 * target_edit, (target_kl, target_edit)
    target_only = tmp_path / "target_only"
    train(loaded, [StackItem(damaging)], pool, target_only, actual=actual, repair=True,
          config=DistillConfig(rank=4, steps=12, lr=0.005, max_new_tokens=4, kl_clip=None,
                               warmup_steps=0, kl_base_weight=0))
    target_only_stack = compile_stack(loaded, [target_only / "repaired.tenet.safetensors"], actual=actual)
    with torch.no_grad():
        target_only_kl = forward_kl(score(loaded, pool.target[0], suffix, stack=target_only_stack),
                                   target_reference).item()
    assert target_only_kl < target_kl
    assert kl_to_stock(target_only_stack) > after  # the benign weight buys repair at a target cost
    with pytest.raises(ValueError, match="already names companion"):
        train(loaded, [StackItem(out / summary["repaired_file"]["path"])], pool, tmp_path / "again",
              actual=actual, repair=True, config=DistillConfig(steps=1))
    with pytest.raises(ValueError, match="multiplier 1"):
        train(loaded, [StackItem(damaging, 0.5)], pool, tmp_path / "half", actual=actual, repair=True,
              config=DistillConfig(steps=1))


def test_repair_failed_load_removes_final_artifacts(setup, tmp_path, monkeypatch):
    import tenet.distill.trainer as module

    loaded, stack, actual, pool = setup
    original = module.compile_stack
    def reject_repaired(loaded, stack, **kwargs):
        if "repaired.tenet.safetensors" in str(stack):
            raise ValueError("load check failed")
        return original(loaded, stack, **kwargs)
    monkeypatch.setattr(module, "compile_stack", reject_repaired)
    out = tmp_path / "failed"
    with pytest.raises(ValueError, match="load check failed"):
        train(loaded, stack, pool, out, actual=actual, repair=True,
              config=DistillConfig(steps=1, max_new_tokens=1))
    assert not (out / "summary.json").exists()
    assert not (out / "repaired.tenet.safetensors").exists()
    assert not (out / "runs/.lock").exists()


def test_repair_manifest_uses_trained_peft_scale(setup, tmp_path, monkeypatch):
    import tenet.distill.trainer as module

    loaded, stack, actual, pool = setup
    config_class, get_model = module._dependencies()
    def custom_config(**kwargs):
        return config_class(**{**kwargs, "lora_alpha": 7})
    monkeypatch.setattr(module, "_dependencies", lambda: (custom_config, get_model))
    out = tmp_path / "scale"
    train(loaded, stack, pool, out, actual=actual, repair=True,
          config=DistillConfig(rank=2, steps=1, max_new_tokens=1))
    [entry] = read_file(out / "repaired.tenet.safetensors").manifest.binding.adapters
    peft_config = json.loads((out / "companion/adapter_config.json").read_text())
    assert entry.alpha == peft_config["lora_alpha"] == 7
