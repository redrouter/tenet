"""Pool and CLI contracts run even when TRL is not installed."""

import json

import pytest

from tenet.cli.main import main
from tenet.distill import DistillConfig, read_pool


@pytest.mark.parametrize("row", [
    '{broken', '{"prompt":"private example","kind":"other"}',
    '{"prompt":"private example","kind":"target","completion":"unused"}',
    '{"prompt":"private example","kind":[]}',
])
def test_invalid_pool_never_echoes_text(tmp_path, row):
    path = tmp_path / "input.jsonl"
    path.write_text(row)
    with pytest.raises(ValueError) as error:
        read_pool(path)
    assert "private example" not in str(error.value)
    assert "row 1" in str(error.value)


def test_partitions_and_missing_partition(tmp_path):
    path = tmp_path / "input.jsonl"
    path.write_text('{"prompt":"Hi","kind":"benign"}\n')
    with pytest.raises(ValueError, match="both"):
        read_pool(path)
    with path.open("a") as stream:
        stream.write('{"prompt":"Hello","kind":"target"}\n')
    pool = read_pool(path)
    assert pool.benign == ("Hi",) and pool.target == ("Hello",)
    assert "Hi" not in repr(pool)
    assert pool.digest.startswith("sha256:")


@pytest.mark.parametrize("kw", [dict(lr=float("nan")), dict(rank=0), dict(steps=-1),
                                    dict(kl_base_weight=-1), dict(max_new_tokens=0), dict(seed=-1)])
def test_invalid_controls(kw):
    with pytest.raises(ValueError):
        DistillConfig(**kw)


def test_unavailable_before_pool_or_model_load(capsys):
    status = main(["distill", "--model", "unused", "--stack", "missing@1", "--pool", "missing",
                   "--out", "unused", "--json", "--backend", "tinker"])
    result = json.loads(capsys.readouterr().out)
    assert status == 5 and not result["ok"]
    assert "credentials" in result["error"]["message"]


@pytest.mark.parametrize("option", [["--stack", "other@1"], ["--teacher-hint", "Be brief."]])
def test_repair_takes_one_file_without_hint_before_model_load(capsys, option):
    status = main(["distill", "--model", "unused", "--stack", "missing@1", "--pool", "missing",
                   "--out", "unused", "--json", "--repair", *option])
    result = json.loads(capsys.readouterr().out)
    assert status == 2 and "exactly one --stack" in result["error"]["message"]


def test_command_is_discovered(capsys):
    assert main(["commands", "--json"]) == 0
    assert "distill" in capsys.readouterr().out


@pytest.mark.parametrize("kw", [dict(divergence="invalid"), dict(jsd_beta=0), dict(jsd_beta=1),
                                    dict(kl_clip=0), dict(kl_clip=float("nan")),
                                    dict(batch_prompts=0), dict(samples_per_prompt=0), dict(warmup_steps=-1)])
def test_invalid_objective_and_sampling_controls(kw):
    with pytest.raises(ValueError):
        DistillConfig(**kw)


@pytest.mark.parametrize("direction", ["forward", "reverse", "jsd"])
def test_divergence_direction_reduction_clipping_and_gradients(direction):
    import torch

    from tenet.distill.trainer import divergence_loss

    student = torch.tensor([[[2., 0., -1.], [0., 1., 2.]]], requires_grad=True)
    teacher = torch.tensor([[[0., 1., -2.], [3., 0., 0.]]], requires_grad=True)
    s, t = student.log_softmax(-1), teacher.log_softmax(-1)
    forward = (t.exp() * (t - s)).sum(-1)
    reverse = (s.exp() * (s - t)).sum(-1)
    beta = 0.3
    mixture = (beta * s.exp() + (1 - beta) * t.exp()).log()
    jsd = (beta * s.exp() * (s - mixture) + (1 - beta) * t.exp() * (t - mixture)).sum(-1)
    expected = dict(forward=forward, reverse=reverse, jsd=jsd)[direction]
    for clip in (None, 0.05):
        got = divergence_loss(student, teacher, divergence=direction, jsd_beta=beta, kl_clip=clip)
        torch.testing.assert_close(got, (expected if clip is None else expected.clamp(max=clip)).mean())
    got.backward()
    assert torch.isfinite(student.grad).all() and teacher.grad is None
    assert not torch.isclose(forward.mean(), reverse.mean())


@pytest.mark.parametrize("companions", [False, True])
def test_repair_preconditions_before_pool_or_model_load(tmp_path, capsys, monkeypatch, companions):
    from tenet.format import write_file
    from tests.format.format_helpers import ZERO, full

    def unexpected(*args, **kwargs):
        pytest.fail("model must not load for invalid repair settings")
    monkeypatch.setattr("tenet.engine.load.load_model", unexpected)
    m, tensors = full()
    if companions:
        m["binding"]["adapters"] = [dict(id="c", kind="lora", path="a.safetensors", sha256=ZERO,
            rank=1, alpha=1.0, target_modules=["m"], base_weights_digest=ZERO)]
    path = tmp_path / "source.tenet.safetensors"
    write_file(path, m, tensors)
    status = main(["distill", "--model", "unused", "--stack", f"{path}@{1 if companions else 0.5}",
                   "--pool", "missing", "--out", "unused", "--json", "--repair"])
    result = json.loads(capsys.readouterr().out)
    assert status == 2 and result["error"]["code"] == "usage"
    assert ("already names companion" if companions else "multiplier 1") in result["error"]["message"]
