import runpy
from pathlib import Path

import pytest
import torch

from tenet.format import TenetFormatError, read_file
from tenet.format.build import (
    FileBuilder,
    Profile,
    additive,
    affine,
    attention_head,
    clamp,
    conditional_gate,
    directional_ablation,
    learned_low_rank,
    subspace_projection,
)
from tenet.ops import math
from tenet.ops.gates import gate_value, linear_probe_score
from tests.format.format_helpers import manifest, orth


def operations():
    g = torch.Generator().manual_seed(35)
    vector = torch.randn(2, 8, generator=g)
    basis = orth(2)
    A = torch.randn(2, 2, 8, generator=g)
    c = torch.randn(2, 2, generator=g)
    return [additive("add", [1, 2], vector, unit="abs"),
            directional_ablation("direction", [1, 2], basis[:, 0]),
            subspace_projection("subspace", [1, 2], basis, ref_mean=vector),
            affine("affine", [1, 2], basis, A, c),
            learned_low_rank("learned", [1, 2], basis, A, c),
            clamp("clamp", [1, 2], basis, -torch.ones(2, 2), torch.ones(2, 2)),
            attention_head("head", [1, 2], vector[:, :4].reshape(2, 2, 2),
                           torch.tensor([[1, 0], [0, 1]], dtype=torch.uint8)),
            conditional_gate(additive("gated", [1, 2], vector, unit="abs"), "probe", vector[0],
                             threshold=0.2, function="sigmoid", sharpness=2.0),
            clamp("one-sided", [1, 2], vector[:, None], torch.full((2, 1), -float("inf")),
                  torch.ones(2, 1), write=(vector * 0.5)[:, None])]


@pytest.mark.parametrize("operation", operations(), ids=lambda o: o.op.id)
@pytest.mark.parametrize("gated", [False, True])
def test_roundtrip_and_math(operation, gated, tmp_path):
    if gated and operation.op.gate is None:
        heads = operation.op.kind == "head_add"
        operation = conditional_gate(operation, "probe", torch.ones(4 if heads else 8),
                                     site="attn_heads" if heads else "resid_post",
                                     function="sigmoid", threshold=0.2, sharpness=2.0, bias=0.3, invert=True)
    path = tmp_path / "file.tenet.safetensors"
    builder = FileBuilder("one-concept", manifest([])["binding"]).add(operation)
    digests = builder.save(path)
    file = read_file(path)
    assert digests == file.digests
    assert path.read_bytes() == builder.to_bytes()
    op = file.manifest.ops[0]
    assert op == operation.op
    assert file.manifest.gates == operation.gates
    for name, tensor in operation.tensors.items():
        torch.testing.assert_close(file.tensor(name), tensor)
    for layer in range(2):
        t = {role: file.tensor(name)[layer] for role, name in op.tensors.items()}
        h = torch.randn(2, 3, 2, 2) if op.kind == "head_add" else torch.randn(2, 3, 8)
        s = 0.7
        gate = None
        if op.gate:
            g = file.manifest.gates[0]
            gate = gate_value(linear_probe_score(h.flatten(2) if op.kind == "head_add" else h,
                                                file.tensor(g.w), g.bias),
                              g.fn.type, g.fn.threshold, g.fn.sharpness)
            if op.gate.invert:
                gate = 1 - gate
        factor = s if gate is None else (s * gate).unsqueeze(-1)
        if op.kind == "add":
            actual = math.apply_add(h, t["vector"], s, gate=gate)
            expected = h + factor * t["vector"]
        elif op.kind in {"ablate", "clamp"}:
            z = (h - t.get("ref_mean", 0)) @ t["basis"].T
            delta = -z * t["alpha"] if op.kind == "ablate" else z.clamp(t["lo"], t["hi"]) - z
            expected = h + factor * (delta @ t.get("write", t["basis"]))
            actual = getattr(math, "apply_" + op.kind)(h, s=s, gate=gate, **t)
        elif op.kind == "affine":
            expected = h + factor * ((h @ t["A"].T + t["c"] - h @ t["basis"].T) @ t["basis"])
            actual = math.apply_affine(h, s=s, gate=gate, **t)
            assert op.learned is (op.id == "learned")
        else:
            head_factor = s if gate is None else (s * gate)[..., None, None]
            expected = h + head_factor * t["vector"] * t["head_mask"][:, None]
            actual = math.apply_head_add(h, s=s, gate=gate, **t)
        torch.testing.assert_close(actual, expected)


def test_builder_invalid_and_atomic_add(tmp_path):
    binding = manifest([])["binding"]
    b = FileBuilder("concept", binding)
    with pytest.raises(TenetFormatError, match="missing_tensor"):
        b.add(additive("static", [1], torch.ones(1, 8)))
    assert not b.operations
    with pytest.raises(TenetFormatError, match="not_orthonormal"):
        b.add(directional_ablation("bad", [1], torch.ones(1, 8)))
    with pytest.raises(TenetFormatError, match="bad_shape"):
        b.add(additive("bad", [1], torch.ones(1, 9), unit="abs"))
    with pytest.raises(ValueError):
        b.add(additive("phase", [1], torch.ones(1, 8), unit="abs", apply={"phases": ["thinking"]}))
    good = additive("good", [1], torch.ones(1, 8), unit="abs")
    b.add(good)
    with pytest.raises(ValueError, match="duplicate"):
        b.add(good)
    assert len(b.operations) == 1
    with pytest.raises(ValueError):
        conditional_gate(conditional_gate(good, "gate", torch.ones(8)), "other", torch.ones(8))
    with pytest.raises(ValueError):
        conditional_gate(good, "cast", torch.zeros(8), kind="cast_cosine")


def test_static_norms_and_phases(tmp_path):
    b = FileBuilder("concept", manifest([])["binding"], resid_norm_median=torch.ones(4),
                    phases={"markers": {"think_open": 1, "think_close": 2}})
    b.add(additive("relative", [1], torch.ones(1, 8), apply={"phases": ["thinking"]}))
    b.save(tmp_path / "static.tenet.safetensors")


def test_profile(tmp_path):
    FileBuilder("concept", manifest([])["binding"]).add(operations()[0]).save(tmp_path / "a.tenet.safetensors")
    p = Profile.from_files(base_dir=tmp_path, name="combined", files=[{"path": "a.tenet.safetensors"}], conflict_policy="error")
    path = tmp_path / "profile.json"
    p.save(path)
    assert Profile.load(path) == p
    p.files[0].strength = 2.0
    with pytest.raises(ValueError, match="range"):
        p.validate_files(tmp_path)
    path.write_text('{"name":"bad","files":[],"conflict_policy":"ignore"}')
    with pytest.raises(TenetFormatError):
        Profile.load(path)


def test_examples_regenerate(tmp_path, monkeypatch):
    monkeypatch.setattr("tenet.format.build.__version__", "test-version-bump")
    source = Path(__file__).resolve().parents[2] / "examples" / "files"
    runpy.run_path(str(source / "generate.py"))["generate"](tmp_path)
    for name in ("push.tenet.safetensors", "conditional-cap.tenet.safetensors", "profile.json"):
        assert (source / name).read_bytes() == (tmp_path / name).read_bytes()


def test_gate_and_combination_errors():
    good = additive("push", [1], torch.ones(1, 8), unit="abs")
    b = FileBuilder("concept", manifest([])["binding"])
    with pytest.raises(TenetFormatError, match="gate_order"):
        b.add(conditional_gate(good, "late", torch.ones(8), layer=2, latch="per_token"))
    with pytest.raises(ValueError):
        conditional_gate(good, "bad", torch.ones(8), function="sigmoid", sharpness=0.0)
    with pytest.raises(ValueError):
        conditional_gate(good, "bad", torch.ones(8), reduce={"over": "running", "fn": "mean"})
    with pytest.raises(TenetFormatError, match="clamp_bounds_inverted"):
        b.add(clamp("bad", [1], orth(1, n=1), torch.ones(1, 1), torch.zeros(1, 1)))
    with pytest.raises(ValueError):
        b.add(additive("bad", [2, 1], torch.ones(2, 8), unit="abs"))


def test_profile_rejects_duplicates_and_mismatched_bindings(tmp_path):
    binding = manifest([])["binding"]
    op = operations()[0]
    FileBuilder("a", binding).add(op).save(tmp_path / "a.tenet.safetensors")
    FileBuilder("b", {**binding, "architecture": "different"}).add(op).save(tmp_path / "b.tenet.safetensors")
    for paths, message in [(["a", "a"], "twice"), (["a", "b"], "bindings")]:
        profile = Profile.from_files(base_dir=tmp_path, name="bad", files=[{"path": f"{p}.tenet.safetensors"} for p in paths])
        with pytest.raises(ValueError, match=message):
            profile.validate_files(tmp_path)


def test_cast_gate_roundtrip(tmp_path):
    op = conditional_gate(operations()[0], "cast", torch.ones(8), kind="cast_cosine", invert=True)
    path = tmp_path / "cast.tenet.safetensors"
    FileBuilder("cast", manifest([])["binding"]).add(op).save(path)
    file = read_file(path)
    assert file.manifest.gates[0].kind == "cast_cosine"
    assert file.manifest.ops[0].gate.invert


def test_profile_pins_identity(tmp_path):
    import json

    target = tmp_path / "a.tenet.safetensors"
    binding = manifest([])["binding"]
    FileBuilder("first", binding).add(operations()[0]).save(target)
    p = Profile.from_files(name="pinned", base_dir=tmp_path, files=[{"path": target.name}])
    path = tmp_path / "profile.json"
    p.save(path)
    obj = json.loads(path.read_text())
    assert obj["format"] == "tenet-profile" and obj["version"] == "0.1"
    assert obj["files"][0]["behavior_digest"] == read_file(target).digests.behavior_digest
    for key, value in [("format", "other"), ("version", "9.0"), ("version", None)]:
        invalid = {**obj, key: value}
        path.write_text(json.dumps(invalid))
        with pytest.raises(TenetFormatError, match="invalid_profile"):
            Profile.load(path)
    path.write_text(json.dumps(obj))
    FileBuilder("replacement", binding).add(additive("other", [0], -torch.ones(1, 8), unit="abs")).save(target)
    with pytest.raises(TenetFormatError, match="profile_digest_mismatch"):
        Profile.load(path)
    with pytest.raises(TenetFormatError, match="profile_digest_mismatch"):
        p.save(path)


def test_shared_gate_and_latch_order(tmp_path):
    a = conditional_gate(additive("a", [1], torch.ones(1, 8), unit="abs"),
                         "shared", torch.ones(8), kind="cast_cosine", layer=2)
    b = conditional_gate(additive("b", [1], torch.zeros(1, 8), unit="abs"), a.gates[0], torch.ones(8))
    builder = FileBuilder("shared", manifest([])["binding"]).add(a).add(b)
    path = tmp_path / "shared.tenet.safetensors"
    builder.save(path)
    assert read_file(path).manifest.gates == a.gates
    for changed, w, message in [(a.gates[0], -torch.ones(8), "duplicate"),
                                 (a.gates[0].model_copy(update={"layer": 3}), torch.ones(8), "duplicate_gate")]:
        bad = conditional_gate(additive("c", [1], torch.ones(1, 8), unit="abs"), changed, w)
        with pytest.raises((ValueError, TenetFormatError), match=message):
            builder.add(bad)
    assert len(builder.operations) == 2
    with pytest.raises(TenetFormatError, match="gate_order"):
        FileBuilder("per-token", manifest([])["binding"]).add(
            conditional_gate(additive("a", [1], torch.ones(1, 8), unit="abs"),
                             "late", torch.ones(8), layer=2, latch="per_token"))
