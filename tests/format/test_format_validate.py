import json

import pytest
import torch

from tenet.format import TenetFormatError, read_file, to_bytes, validate_file, write_file
from tests.format.format_helpers import GATE, ZERO, D, full, manifest, op, orth, restamp, rewrite


def code_of(m, tensors):
    with pytest.raises(TenetFormatError) as err:
        to_bytes(m, tensors)
    return err.value.code

@pytest.mark.parametrize(("path", "value", "code"), [
    (["colour"], "red", "unknown_field"),
    (["ops", 0, "kind"], "rotate_to_angle", "unknown_op_kind"),
    (["ops", 0, "site"], "hc_fold", "unknown_site"),
    (["ops", 0, "strength", "unit"], "logits", "unknown_unit"),
    (["ops", 1, "strength"], {"unit": "abs"}, "unit_not_allowed"),
    (["ops", 0, "apply"], {"phases": ["dreaming"]}, "unknown_phase"),
    (["ops", 0, "apply"], {"phases": ["answer"]}, "phase_tracker_required"),
    (["ops", 0, "apply"], {"roles": ["user"]}, "roles_need_chat_template"),
    (["ops", 0, "apply"], {"positions": "middle"}, "bad_position_selector"),
    (["ops", 0, "schedule"], {"type": "cosine"}, "unknown_schedule"),
    (["gates", 0, "kind"], "mlp_probe", "unknown_gate_kind"),
    (["phases"], {"markers": {"daydream_open": 1}}, "unknown_marker"),
    (["signatures"], [{"role": "producer"}], "signatures_unsupported"),
    (["provenance"], {"seed": 1, "colour": 2}, "unknown_field"),
    (["binding", "derivatives"], {"policy": "listed"}, "bad_derivatives"),
    (["binding", "adapters"], [], "schema_invalid"),
    (["calibration"], {"cliffs": [{"metric": "m", "s_threshold": 1.0, "op": "ghost"}]}, "unknown_op_ref"),
    (["ops", 2, "orthonormal"], False, "orthonormal_flag_mismatch"),
    (["gates", 0, "fn"], {"type": "sigmoid"}, "bad_gate_fn"),
    (["gates", 0, "fn"], {"type": "sigmoid", "sharpness": -1.0}, "bad_gate_fn"),
    (["gates", 0, "fn"], {"type": "sigmoid", "sharpness": 0.0}, "bad_gate_fn"),
    (["gates", 0, "fn"], {"type": "step", "sharpness": 1.0}, "bad_gate_fn"),
    (["ops", 0, "schedule"], {"type": "window", "start": 0, "over": "phase_token_index"}, "phase_tracker_required"),
    (["ops", 0, "schedule"], {"type": "window", "start": 5, "end": 2}, "bad_schedule"),
    (["ops", 0, "schedule"], {"type": "piecewise_linear", "knots": [[64, 1.0], [0, 0.5]]}, "bad_schedule"),
    (["ops", 0, "schedule"], {"type": "piecewise_linear", "knots": [[0, 1.0], [0, 0.5]]}, "bad_schedule"),
    (["ops", 0, "schedule"], {"type": "exp_decay", "half_life": 8.0, "floor": 2.0}, "schema_invalid"),
    (["ops", 0, "site"], "resid_pre", "site_not_allowed"),
    (["gates"], [GATE, GATE], "duplicate_id"),
    (["ops", 0, "tensors"], {}, "bad_tensor_roles"),
    (["ops", 0, "gate"], {"id": "nope"}, "unknown_gate_ref"),
    (["ops", 0, "layers"], [2, 1], "layers_not_increasing"),
    (["ops", 0, "layers"], [3, 4], "layer_out_of_range"),
    (["ops", 0, "tensors", "vector"], "op.other.vector", "bad_tensor_name"),
    (["ops", 1, "orthonormal"], False, "orthonormal_flag_mismatch"),
    (["ops", 0, "learned"], True, "learned_only_affine"),
    (["ops", 0, "strength", "default"], 0.9, "strength_out_of_bounds"),
    (["ops", 0, "strength", "default"], float("nan"), "schema_invalid"),
    (["x-bad"], float("nan"), "not_canonicalizable"),
])
def test_fail_closed_manifest(path, value, code):
    m, tensors = full()
    target = m
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    assert code_of(m, tensors) == code

@pytest.mark.parametrize(("name", "value", "code"), [
    ("op.drop.basis", orth(2) * 1.01, "not_orthonormal"),
    ("op.drop.basis", torch.full((2, 2, D), float("nan")), "non_finite"),
    ("op.drop.basis", orth(3), "bad_shape"),
    ("op.drop.alpha", torch.ones(2, 2, dtype=torch.int32), "bad_dtype"),
    ("op.ghost.vector", torch.ones(2, D), "unreferenced_tensor"),
    ("weights", torch.ones(2), "unknown_tensor"),
    ("op.cap.lo", torch.full((2, 1), 2.0), "clamp_bounds_inverted"),
    ("info.resid_norm_median", None, "missing_tensor"),
    ("info.resid_norm_median", torch.full((4,), float("nan")), "non_finite"),
    ("info.resid_norm_median", torch.full((4,), float("inf")), "non_finite"),
    ("info.resid_norm_median", torch.zeros(4), "bad_resid_norm"),
    ("info.resid_norm_median", -torch.ones(4), "bad_resid_norm"),
    ("op.heads.head_mask", torch.tensor([[255, 0], [0, 1]], dtype=torch.uint8), "bad_head_mask"),
    ("gate.g1.w", torch.ones(2, D), "bad_shape"),
    ("gate.g1.w", torch.ones(0, D), "bad_shape"),
])
def test_fail_closed_tensors(name, value, code):
    m, tensors = full()
    tensors[name] = value
    assert code_of(m, {k: v for k, v in tensors.items() if v is not None}) == code

def test_separate_read_and_write_bases(tmp_path):
    read = torch.randn(2, 2, D, generator=torch.Generator().manual_seed(4))  # not orthonormal
    tensors = {"op.r.basis": read, "op.r.write": orth(2), "op.r.alpha": torch.ones(2, 2),
               "op.c.basis": read[:, :1], "op.c.write": orth(1), "op.c.lo": -torch.ones(2, 1), "op.c.hi": torch.ones(2, 1)}
    ops = [op("ablate", "r", ["basis", "write", "alpha"], rank=2), op("clamp", "c", ["basis", "write", "lo", "hi"], rank=1)]
    path = tmp_path / "x.tenet.safetensors"
    write_file(path, manifest(ops), tensors)
    sf = read_file(path)
    assert [o.orthonormal for o in sf.manifest.ops] == [False, False]
    assert torch.equal(sf.tensor("op.r.write"), tensors["op.r.write"])
    ops[0]["orthonormal"] = True
    assert code_of(manifest(ops), tensors) == "orthonormal_flag_mismatch"
    del ops[0]["orthonormal"], ops[0]["tensors"]["write"]
    assert code_of(manifest(ops), {k: v for k, v in tensors.items() if k != "op.r.write"}) == "not_orthonormal"

@pytest.mark.parametrize(("key", "value", "code"), [
    ("format", "steerfile", "bad_format"), ("spec_version", "1.0", "unsupported_version"),
    ("x-tool", "kept", None), ("colour", "red", "unknown_field"), ("behavior_digest", "sha256:" + "1" * 64, "metadata_mismatch"),
    ("tenet", lambda text: json.dumps(json.loads(text), indent=1), "manifest_not_canonical"),
])
def test_file_level_checks_and_json_report(tmp_path, key, value, code):
    path = tmp_path / "x.tenet.safetensors"
    write_file(path, *full())
    rewrite(path, lambda meta, _: meta.__setitem__(key, value(meta[key]) if callable(value) else value))
    report = validate_file(path)
    assert report.ok == (code is None)
    if code:
        finding = json.loads(report.to_json())["findings"][0]
        assert finding["code"] == code and finding["severity"] == "error" and finding["path"].endswith(key)

M = {"think": {"think_open": 1, "think_close": 2}, "turn": {"turn_open": 3, "turn_close": 4}}

@pytest.mark.parametrize(("edits", "code"), [
    ([(["phases"], {"markers": {}}), (["ops", 0, "apply"], {"phases": ["thinking"]})], "phase_marker_missing"),
    ([(["phases"], {"markers": M["think"]}), (["ops", 0, "apply"], {"phases": ["answer"]})], "phase_marker_missing"),
    ([(["phases"], {"markers": M["think"]}), (["ops", 0, "apply"], {"phases": ["tool_call"]})], "phase_marker_missing"),
    ([(["phases"], {"markers": M["turn"]}), (["ops", 0, "apply"], {"phases": ["answer"]})], None),
    ([(["binding", "chat_template_digest"], ZERO), (["ops", 0, "apply"], {"roles": ["user"]})],
     "roles_need_template_spans"),
    ([(["binding", "chat_template_digest"], ZERO), (["phases"], {"markers": {}, "roles": "template_spans"}),
      (["ops", 0, "apply"], {"roles": ["user"]})], None),
    ([(["gates", 0, "site"], "resid_pre"), (["gates", 0, "layer"], 1)], "site_not_allowed"),
    ([(["gates", 0, "site"], "attn_heads")], "bad_shape"),  # w must span n_heads * head_dim, not d_model
])
def test_runtime_must_be_able_to_execute_it(edits, code):
    m, tensors = full()
    for path, value in edits:
        target = m
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value
    if code is None:
        to_bytes(m, tensors)
    else:
        assert code_of(m, tensors) == code

def _drop_defaults(obj, _):
    for o in obj["ops"]:
        del o["critical"], o["learned"], o["schedule"]

def _kind(obj, _):
    obj["ops"][0]["kind"] = "rotate_to_angle"

def _site(obj, _):
    obj["gates"][0]["site"] = "hc_fold"

def _nan_basis(obj, tensors):
    raw = tensors["op.drop.basis"]
    tensors["op.drop.basis"] = raw._replace(data=bytes.fromhex("0000c07f") * (len(raw.data) // 4))

@pytest.mark.parametrize(("edit", "code"), [(_drop_defaults, "manifest_not_normalized"),
                                            (_kind, "unknown_op_kind"), (_site, "unknown_site"),
                                            (_nan_basis, "non_finite")])
def test_reader_refuses_files_from_another_writer(tmp_path, edit, code):
    path = tmp_path / "x.tenet.safetensors"
    write_file(path, *full())
    restamp(path, edit)  # digests recomputed, so only the reader's own rules can catch it
    assert validate_file(path).findings[0].code == code
    with pytest.raises(TenetFormatError, match=code):
        read_file(path, verify=False)  # value and schema checks run without digest verification too


@pytest.mark.parametrize('verify', [False, True])
@pytest.mark.parametrize('missing', [False, True])
def test_metadata_behavior_digest_is_always_required(tmp_path, verify, missing):
    path = tmp_path / 'metadata.tenet.safetensors'
    write_file(path, *full())
    def mutate(meta, _):
        if missing:
            del meta['behavior_digest']
        else:
            meta['behavior_digest'] = 'sha256:' + 'f' * 64  # deliberate mismatch
    rewrite(path, mutate)
    assert 'metadata_mismatch' in {f.code for f in validate_file(path, verify=verify).findings}


@pytest.mark.parametrize('unit', ['resid_norm_rel_static', 'resid_norm_rel_live'])
def test_relative_add_zero_rows_refused(unit):
    m, tensors = full()
    m['ops'][0]['strength']['unit'] = unit
    tensors['op.push.vector'][0] = 0
    assert code_of(m, tensors) == 'zero_relative_vector'


def test_reader_basis_tolerance_matches_planner():
    from tenet.ops.compose import OpInstance

    m, tensors = full()
    to_bytes(m, tensors)  # includes a basis perturbed within the 1e-4 bound
    OpInstance(kind='ablate', site='resid_post', layer=1, unit='alpha',
               tensors={'basis': tensors['op.drop.basis'][0], 'alpha': tensors['op.drop.alpha'][0]})
