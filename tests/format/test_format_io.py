import json

import pytest
import torch
from safetensors import safe_open

from tenet.format import (
    TenetFormatError,
    canonicalize,
    read_file,
    to_bytes,
    validate_file,
    write_file,
)
from tests.format.format_helpers import full, rewrite


def test_round_trip_every_op_kind_and_a_gate(tmp_path):
    m, tensors = full()
    path = tmp_path / "all.tenet.safetensors"
    digests = write_file(path, m, tensors)
    sf = read_file(path)
    assert sf.digests == digests and sf.metadata["behavior_digest"] == digests.behavior_digest
    assert [o.kind for o in sf.manifest.ops] == ["add", "ablate", "affine", "clamp", "head_add"]
    assert sf.manifest.ops[0].strength.unit == "resid_norm_rel_static" and sf.manifest.ops[2].learned
    assert sf.manifest.gates[0].id == "g1" and sf.manifest.ops[0].gate.id == "g1"
    assert sf.manifest.model_extra == {"x-note": {"any": [1, 2]}} and sf.manifest.ops[1].model_extra
    assert sorted(sf.raw) == sorted(tensors)
    for name, value in tensors.items():
        assert sf.tensor(name).dtype == value.dtype and torch.equal(sf.tensor(name), value)
    with safe_open(path, framework="pt") as f:  # stock safetensors reads it too
        assert f.metadata()["format"] == "tenet" and set(f.keys()) == set(tensors)
        assert torch.equal(f.get_tensor("op.drop.basis"), tensors["op.drop.basis"])

def test_same_inputs_give_identical_bytes(tmp_path):
    m, tensors = full()
    a, b = tmp_path / "a.tenet.safetensors", tmp_path / "b.tenet.safetensors"
    write_file(a, m, tensors)
    write_file(b, json.loads(json.dumps(m)), dict(reversed(list(tensors.items()))))
    assert a.read_bytes() == b.read_bytes()
    write_file(b, read_file(a).manifest, tensors)  # re-writing a read manifest is a fixed point
    assert a.read_bytes() == b.read_bytes()

def test_behavior_digest_ignores_descriptive_fields():
    m, tensors = full()
    _, base = to_bytes(m, tensors)
    m.update({"name": "renamed", "x-note": "descriptive", "provenance": {"seed": 7}, "scorecard": {"entries": []}})
    m["ops"][0].update({"notes": "a note", "x-tool": {"v": 2}})
    m["gates"][0]["x-tool"] = "kept"
    _, renamed = to_bytes(m, {**tensors, "info.extra": torch.zeros(3)})
    assert renamed.behavior_digest == base.behavior_digest
    assert renamed.content_digest != base.content_digest and renamed.tensor_digest != base.tensor_digest

def test_behavior_digest_covers_the_residual_norm_median():  # it sets the dose of resid_norm_rel_static adds
    m, tensors = full()
    _, base = to_bytes(m, tensors)
    _, scaled = to_bytes(m, {**tensors, "info.resid_norm_median": tensors["info.resid_norm_median"] * 50})
    assert scaled.behavior_digest != base.behavior_digest

def test_null_extensions_survive(tmp_path):
    m, tensors = full()
    m["x-null"], m["ops"][0]["x-null"] = None, None
    path = tmp_path / "x.tenet.safetensors"
    write_file(path, m, tensors)
    sf = read_file(path)
    assert sf.manifest.model_extra["x-null"] is None and "x-null" in sf.manifest.ops[0].model_extra

def _flip_tensor_byte(meta, tensors):
    raw = tensors["op.drop.alpha"]
    tensors["op.drop.alpha"] = raw._replace(data=bytes([raw.data[0] ^ 1]) + raw.data[1:])

def _edit_manifest(meta, tensors):
    obj = json.loads(meta["tenet"])
    obj["ops"][1]["strength"]["default"] = 0.5
    meta["tenet"] = canonicalize(obj).decode()

@pytest.mark.parametrize(("tamper", "paths"), [(_flip_tensor_byte, {"tensor", "behavior", "content"}),
                                               (_edit_manifest, {"behavior", "content"})])
def test_tampering_is_detected(tmp_path, tamper, paths):
    path = tmp_path / "x.tenet.safetensors"
    write_file(path, *full())
    rewrite(path, tamper)
    with pytest.raises(TenetFormatError) as err:
        read_file(path)
    assert err.value.code == "digest_mismatch" and err.value.exit_code == 3
    assert {f.path for f in err.value.report.findings} == {f"digests.{p}_digest" for p in paths}
    read_file(path, verify=False)  # structure still checks out; only verification catches it

def test_size_caps(tmp_path):
    m, tensors = full()
    path = tmp_path / "x.tenet.safetensors"
    for caps, code in (({"max_manifest_bytes": 512}, "manifest_too_large"), ({"max_file_bytes": 1024}, "file_too_large")):
        with pytest.raises(TenetFormatError, match=code):
            write_file(path, m, tensors, **caps)
    write_file(path, m, tensors)
    with pytest.raises(TenetFormatError, match="file_too_large"):
        read_file(path, max_file_bytes=1024)
    with pytest.raises(TenetFormatError, match="manifest_too_large"):
        read_file(path, max_manifest_bytes=512)

def _header(text: bytes) -> bytes:
    return len(text).to_bytes(8, "little") + text

_DEEP = b"[" * 200_000 + b"]" * 200_000

@pytest.mark.parametrize(("data", "code"), [
    (b"\x80\x04K\x01.", "pickle_refused"), (b"PK\x03\x04", "pickle_refused"), (b"\x10\x00", "not_safetensors"),
    (b"\x02" + bytes(7) + b"[]", "not_safetensors"), (_header(b"{\"a\":" + _DEEP + b"}"), "not_safetensors"),
    (_header(b'{"t":{"dtype":["F32"],"shape":[0],"data_offsets":[0,0]}}'), "unsupported_dtype"),
    (_header(json.dumps({"__metadata__": {"format": "tenet", "spec_version": "0.1", "tenet": _DEEP.decode()}})
             .encode()), "bad_manifest_json"),
])
def test_non_safetensors_are_refused(tmp_path, data, code):
    path = tmp_path / "x.tenet.safetensors"
    path.write_bytes(data)
    with pytest.raises(TenetFormatError, match=code):
        read_file(path)
    assert validate_file(path).findings[0].code == code  # never raises


@pytest.mark.parametrize('name', ['profile.safetensors', 'profile.tenet', 'profile.tenet.safetensors.bak',
                                  'profile.TENET.safetensors', '.tenet.safetensors.tmp'])
def test_writer_refuses_wrong_extension_before_touching_path(tmp_path, name):
    path = tmp_path / name
    path.write_bytes(b'existing benign file')
    with pytest.raises(TenetFormatError) as err:
        write_file(path, *full())
    assert err.value.code == 'bad_extension'
    assert err.value.exit_code == 3
    assert path.read_bytes() == b'existing benign file'
    assert sorted(p.name for p in tmp_path.iterdir()) == [name]


def test_reader_basis_is_accepted_by_planner(tmp_path):
    from tenet.ops.compose import OpInstance

    path = tmp_path / 'basis.tenet.safetensors'
    write_file(path, *full())
    sf = read_file(path)
    for op in sf.manifest.ops:
        if op.kind not in {'ablate', 'clamp'}:
            continue
        for index, layer in enumerate(op.layers):
            tensors = {role: sf.tensor(name)[index] for role, name in op.tensors.items()}
            instance = OpInstance(kind=op.kind, site=op.site, layer=layer, tensors=tensors,
                                  unit='alpha')
            assert torch.equal(instance.tensors['basis'], tensors['basis'])
