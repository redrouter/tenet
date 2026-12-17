"""binding.adapters: schema, digests, fail-closed resolution and audit, on benign stand-ins."""

import copy

import pytest
import torch

from tenet.format import TenetFormatError, read_file, to_bytes, write_file
from tenet.format.audit import audit_file
from tenet.format.binding import resolve_adapters
from tests.format.format_helpers import ZERO, full, write_lora


def _factors(seed=0, rank=2):
    g = torch.Generator().manual_seed(seed)
    return {"model.layers.0.mlp.down_proj": (torch.randn(rank, 6, generator=g), torch.randn(4, rank, generator=g))}


@pytest.fixture
def companion(tmp_path):
    entry = write_lora(tmp_path / "companion" / "adapter_model.safetensors", _factors())
    m, tensors = full()
    m["binding"]["adapters"] = [entry]
    path = tmp_path / "repaired.tenet.safetensors"
    write_file(path, m, tensors)
    return path, m, tensors


@pytest.mark.parametrize(("edit", "code"), [
    (dict(path="../escape.safetensors"), "schema_invalid"),
    (dict(path="/abs/adapter.safetensors"), "schema_invalid"),
    (dict(path="companion/adapter.bin"), "schema_invalid"),
    (dict(base_weights_digest="sha256:" + "1" * 64), "adapter_base_mismatch"),
    (dict(target_modules=["a", "a"]), "bad_adapter_targets"),
    (dict(target_modules=[]), "schema_invalid"),
    (dict(rank=0), "schema_invalid"),
    (dict(alpha=0.0), "schema_invalid"),
    (dict(kind="dora"), "unknown_adapter_kind"),
    (dict(scale=2.0), "unknown_field"),
])
def test_schema_refuses_bad_entries(edit, code):
    m, tensors = full()
    entry = {"id": "c", "kind": "lora", "path": "companion/adapter_model.safetensors", "sha256": ZERO,
             "rank": 2, "alpha": 4.0, "target_modules": ["m"], "base_weights_digest": ZERO, **edit}
    m["binding"]["adapters"] = [entry]
    with pytest.raises(TenetFormatError) as err:
        to_bytes(m, tensors)
    assert err.value.code == code


def test_duplicate_adapters_are_refused():
    m, tensors = full()
    entry = {"id": "c", "kind": "lora", "path": "a.safetensors", "sha256": ZERO, "rank": 1, "alpha": 1.0,
             "target_modules": ["m"], "base_weights_digest": ZERO}
    m["binding"]["adapters"] = [entry, {**entry, "path": "b.safetensors"}]
    with pytest.raises(TenetFormatError, match="unique"):
        to_bytes(m, tensors)


def test_adapters_enter_behavior_digest_but_not_their_location(companion):
    _, m, tensors = companion
    plain = copy.deepcopy(m)
    del plain["binding"]["adapters"]
    moved = copy.deepcopy(m)
    moved["binding"]["adapters"][0]["path"] = "elsewhere/adapter_model.safetensors"
    other = copy.deepcopy(m)
    other["binding"]["adapters"][0]["sha256"] = "sha256:" + "2" * 64
    digests = {k: to_bytes(v, tensors)[1] for k, v in
               dict(base=m, plain=plain, moved=moved, other=other).items()}
    assert digests["base"].behavior_digest != digests["plain"].behavior_digest
    assert digests["base"].behavior_digest != digests["other"].behavior_digest
    assert digests["base"].behavior_digest == digests["moved"].behavior_digest
    assert digests["base"].content_digest != digests["moved"].content_digest


def test_resolve_reads_verified_factors(companion):
    path, _, _ = companion
    [resolved] = resolve_adapters(read_file(path))
    A, B = resolved.lora["model.layers.0.mlp.down_proj"]
    expected = _factors()["model.layers.0.mlp.down_proj"]
    assert torch.equal(A, expected[0]) and torch.equal(B, expected[1])


def test_missing_and_mismatched_adapters_refuse(companion, tmp_path):
    path, _, _ = companion
    file = read_file(path)
    adapter = tmp_path / "companion" / "adapter_model.safetensors"
    original = adapter.read_bytes()
    adapter.unlink()
    with pytest.raises(TenetFormatError) as err:
        resolve_adapters(file)
    assert err.value.code == "adapter_missing"
    write_lora(adapter, _factors(seed=1))  # same layout, different bytes
    with pytest.raises(TenetFormatError) as err:
        resolve_adapters(file)
    assert err.value.code == "adapter_digest_mismatch"
    adapter.write_bytes(original)
    in_memory = type(file)(file.manifest, file.digests, file.metadata, file.raw)
    with pytest.raises(TenetFormatError) as err:
        resolve_adapters(in_memory)
    assert err.value.code == "adapter_missing"
    assert resolve_adapters(in_memory, root=tmp_path)


def test_layout_must_match_declared_targets_and_rank(tmp_path):
    entry = write_lora(tmp_path / "companion" / "adapter_model.safetensors", _factors())
    m, tensors = full()
    m["binding"]["adapters"] = [{**entry, "rank": 3}]
    path = tmp_path / "bad.tenet.safetensors"
    write_file(path, m, tensors)
    with pytest.raises(TenetFormatError) as err:
        resolve_adapters(read_file(path))
    assert err.value.code == "adapter_invalid"
    m["binding"]["adapters"] = [{**entry, "target_modules": ["model.layers.1.mlp.down_proj"]}]
    write_file(path, m, tensors)
    with pytest.raises(TenetFormatError) as err:
        resolve_adapters(read_file(path))
    assert err.value.code == "adapter_invalid"


def test_audit_discloses_companions(companion):
    path, m, _ = companion
    report = audit_file(path)
    [shown] = report.data["companion_adapters"]
    assert shown["sha256"] == m["binding"]["adapters"][0]["sha256"]
    assert report.data["binding"]["adapters"][0]["rank"] == 2
    assert "Companion adapter companion: LoRA applied to the base before every op" in report.to_text()
    assert report.data["data_only"]


def test_adapter_read_is_bounded(companion, monkeypatch):
    import tenet.format.binding as binding

    path, _, _ = companion
    adapter = path.parent / "companion/adapter_model.safetensors"
    monkeypatch.setattr(binding, "MAX_ADAPTER_BYTES", adapter.stat().st_size - 1)
    with pytest.raises(TenetFormatError) as err:
        resolve_adapters(read_file(path))
    assert err.value.code == "file_too_large"
