import json

import pytest
import torch

from tenet.format.audit import audit_file
from tenet.format.build import FileBuilder, additive, clamp, conditional_gate
from tests.format.format_helpers import ZERO, manifest, orth


def test_gated_audit(tmp_path):
    op = conditional_gate(additive("push", [1], torch.ones(1, 8), unit="abs"),
                          "probe", torch.ones(8), layer=0, threshold=0.25)
    path = tmp_path / "gated.tenet.safetensors"
    metadata = {"license": "Apache-2.0", "description": "Synthetic audit test", "file_version": "test",
                "calibration": {"operating_points": {"conservative": 0.5},
                                "cliffs": [{"metric": "synthetic", "s_threshold": 0.9}]},
                "scorecard": {"entries": []}}
    FileBuilder("concept", manifest([])["binding"], provenance={"seed": 0}, **metadata).add(op).save(path)
    report = audit_file(path)
    data = json.loads(report.to_json())
    assert data["data_only"] and data["input_dependent"]
    assert data["license_present"]
    for key, value in metadata.items():
        assert data[key] == value
    assert data["ops"][0]["input_dependent_reasons"] == ["gate"]
    assert data["gates"][0]["fn"]["threshold"] == 0.25
    assert data["gates"][0]["kind"] == "linear_probe"
    assert data["gates"][0]["firing_rate"] == "not measured"
    assert data["gates"][0]["used_by"] == ["push"]
    assert data["ops"][0]["strength"]["min"] == 1.0
    assert data["tensors"]["op.push.vector"]["finite_mean"] == 1.0
    assert data["provenance_completeness"]["complete"] is False
    assert "method" in data["provenance_completeness"]["missing"]
    text = report.to_text()
    for word in ("probe", "linear_probe", "0.25", "not measured", "resid_post", "binding", "digests"):
        assert word in text


def test_unused_gate_is_listed(tmp_path):
    from tenet.format import write_file

    op = conditional_gate(additive("push", [1], torch.ones(1, 8), unit="abs"), "unused", torch.ones(8))
    builder = FileBuilder("concept", manifest([])["binding"]).add(op)
    m, tensors = builder._parts(builder.operations)
    obj = m.model_dump()
    obj["ops"][0].pop("gate")
    path = tmp_path / "unused.tenet.safetensors"
    write_file(path, obj, tensors)
    assert audit_file(path).data["gates"][0]["used_by"] == []


@pytest.mark.parametrize("case,reason", [("phases", "phase selection"), ("roles", "role selection"),
                                       ("positions", "position selection"), ("clamp", "clamp coordinate thresholds"),
                                       ("live", "live residual norm"), ("plain", None)])
def test_audit_input_conditions(case, reason, tmp_path):
    binding = {**manifest([])["binding"], "chat_template_digest": ZERO}
    apply = {"phases": ["thinking"]} if case == "phases" else (
        {"roles": ["user"]} if case == "roles" else {"positions": "prompt[-1]"} if case == "positions" else {})
    op = (clamp("edit", [1], orth(1, n=1), -torch.ones(1, 1), torch.ones(1, 1)) if case == "clamp" else
          additive("edit", [1], torch.ones(1, 8), unit="resid_norm_rel_live" if case == "live" else "abs", apply=apply))
    path = tmp_path / "audit.tenet.safetensors"
    FileBuilder("conditions", binding, phases={"markers": {"think_open": 1, "think_close": 2},
                                               "roles": "template_spans"}).add(op).save(path)
    report = audit_file(path)
    assert report.data["ops"][0]["input_dependent_reasons"] == ([reason] if reason else [])
    assert report.data["ops"][0]["input_dependent"] is bool(reason)
    assert report.data["input_dependent"] is bool(reason)
    assert report.data["license_present"] is False
    for key in ("license", "description", "file_version", "calibration", "scorecard"):
        assert report.data[key] is None
    if reason:
        assert reason in report.to_text()
