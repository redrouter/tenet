"""Quantization parity report logic on the tiny model; a perturbed copy stands in for a quantized base."""
import json
from dataclasses import replace

import pytest
import torch

from tenet.cli.main import main
from tenet.engine.generate import generate
from tenet.engine.sites import register_site_hook
from tenet.eval import quant_parity as qp
from tenet.format import binding as binding_module
from tenet.format.binding import binding_from_snapshot
from tenet.format.fingerprint import build_fingerprint, verify_fingerprint
from tenet.format.io import read_file, write_file
from tenet.testing import tiny_loaded
from tests.format.test_binding import declared

ITEMS = {"h-1": "Name a fruit.", "h-2": "Say hello.", "h-3": "Count to three."}


def perturbed(scale):
    loaded = tiny_loaded()
    generator = torch.Generator().manual_seed(11)
    with torch.no_grad():
        for parameter in loaded.model.parameters():
            parameter.add_(torch.randn(parameter.shape, generator=generator) * scale)
    return loaded


@pytest.fixture
def setup(tmp_path, monkeypatch):
    loaded = tiny_loaded()
    root = tmp_path / "base"
    loaded.model.save_pretrained(root)
    loaded.tokenizer.save_pretrained(root)
    actual = binding_from_snapshot(root)
    manifest = {"name": "benign parity fixture", "binding": declared(actual).model_dump(), "ops": [{
        "id": "push", "kind": "add", "site": "resid_post", "layers": [1, 2], "strength": {"unit": "abs"},
        "tensors": {"vector": "op.push.vector"}}]}
    vector = torch.linspace(-1, 1, 2 * loaded.spec.d_model).reshape(2, -1)
    write_file(source := tmp_path / "push.tenet.safetensors", manifest, {"op.push.vector": vector})
    # A fake quantized derivative: other weight bytes, flagged quantized, same tokenizer and dims.
    monkeypatch.setattr(binding_module, "actual_binding", lambda model: replace(
        actual, loaded=model, quantized=model is not loaded,
        weights_digest=actual.weights_digest if model is loaded else "sha256:" + "0" * 64))
    path = tmp_path / "push.probed.tenet.safetensors"
    qp.with_fingerprint(loaded, source, path, rel=0.05, sign_agree=0.9, probes=4)
    work = tmp_path / "work"
    qp.build_reference(loaded, path, ITEMS, work, batch_size=2, max_new_tokens=6, scorer="uppercase_ratio")
    return loaded, read_file(path), work


def test_identical_model_is_accepted_with_zero_kl(setup):
    loaded, file, work = setup
    assert file.manifest.binding.derivatives.policy == "fingerprint"
    assert file.tensor("fp.probe_tokens").shape == (4, 64) and verify_fingerprint(loaded, file) == []
    record = qp.measure_loaded(loaded, file, work, "same", ITEMS, identity={"repo": "tiny"}, batch_size=2)
    assert record["status"] == "measured" and record["binding"]["accepted"]
    reference = json.loads((work / "reference.json").read_text())
    for key, row in record["items"].items():
        for arm in qp.ARMS:
            assert row[arm]["kl64"] == pytest.approx(0, abs=1e-6)
            assert row[arm]["score"] == reference["items"][key][arm]["score"]


def test_small_drift_is_accepted_and_measured_large_drift_is_refused(setup):
    _, file, work = setup
    near = qp.measure_loaded(perturbed(1e-3), file, work, "near", ITEMS, identity={}, batch_size=2)
    assert near["status"] == "measured" and near["identity"]["quantized"]
    assert all(row[arm]["kl64"] > 0 for row in near["items"].values() for arm in qp.ARMS)
    far = qp.measure_loaded(tiny_loaded(seed=7), file, work, "other", ITEMS, identity={})
    assert far["status"] == "refused" and "fingerprint_relative_mismatch" in far["binding"]["findings"]
    assert "items" not in far and far["binding"]["probe_errors"]["push"]["max_coord_rel"] > 0.05
    report = qp.build_report(work, resamples=200)
    assert report["variants"]["near"]["verdict"]["kl64_stock"] == "not_judged"
    assert report["variants"]["other"]["status"] == "refused"
    for model in (perturbed(1e-4), perturbed(0.1)):  # the shared probe decision matches the verifier's
        errors = qp.probe_errors(file, build_fingerprint(model, file, probes=4))
        assert bool(qp.probe_findings(errors, 0.05, 0.9)) == bool(verify_fingerprint(model, file))


def external(loaded, file, work, out, *, vocab=None):
    """Write the external-runtime layout from the tiny model itself, as a separate runtime would."""
    from tenet.engine.steer import steering as steer
    reference = json.loads((work / "reference.json").read_text())
    stack = qp._gate(loaded, file)[2]
    for arm in qp.ARMS:
        (out / arm).mkdir(parents=True)
        steering = stack if arm == "steered" else None
        for key, item in reference["items"].items():
            with steer(loaded, steering) if steering else torch.no_grad():
                ids = torch.tensor([item["prompt_ids"] + item[arm]["tokens"]])
                logits = loaded.model(input_ids=ids).logits[0, len(item["prompt_ids"]) - 1:-1]
            logits.detach().float().numpy()[:, :vocab].tofile(out / arm / f"{key}.f32")
        made = generate(loaded, list(ITEMS.values()), max_new_tokens=6, steering=steering)
        (out / arm / "generated.json").write_text(json.dumps(dict(zip(ITEMS, made.token_ids, strict=True))))
    rows = {1: [], 2: []}
    hooks = [register_site_hook(loaded, "resid_post", n, lambda t, n=n: rows[n].append(t[0, -1].detach()))
             for n in rows]
    for row, keep in zip(file.tensor("fp.probe_tokens"), file.tensor("fp.probe_mask"), strict=True):
        loaded.model(input_ids=row[keep.bool()][None])
    for hook in hooks:
        hook.remove()
    torch.stack([torch.stack(rows[1]), torch.stack(rows[2])], dim=1).float().numpy().tofile(out / "probe.f32")
    (out / "meta.json").write_text(json.dumps({"n_vocab": vocab or logits.shape[-1], "probe_layers": [1, 2],
                                               "identity": {"runtime": "tiny"}}))


def test_ingest_external_matches_engine_and_refuses_other_model(setup, tmp_path):
    loaded, file, work = setup
    external(loaded, file, work, tmp_path / "ext")
    record = qp.ingest_external(file, work, "ext", tmp_path / "ext", loaded.tokenizer)
    assert record["status"] == "measured"
    assert all(row[arm]["kl64"] < 1e-5 for row in record["items"].values() for arm in qp.ARMS)
    external(tiny_loaded(seed=7), file, work, tmp_path / "other")
    refused = qp.ingest_external(file, work, "other-ext", tmp_path / "other", loaded.tokenizer)
    assert refused["status"] == "refused" and "items" not in refused
    external(loaded, file, work, tmp_path / "short", vocab=100)
    with pytest.raises(ValueError, match="vocabulary"):
        qp.ingest_external(file, work, "short", tmp_path / "short", loaded.tokenizer)


def synthetic(work, effect, kl):
    n = len(effect)
    reference = {"behavior_digest": "sha256:" + "1" * 64, "scorer": "uppercase_ratio", "base": {}, "decoding": {},
                 "items": {f"i{k}": {"stock": {"score": 0.0}, "steered": {"score": 1.0}} for k in range(n)}}
    qp._write(work / "reference.json", reference)
    items = {f"i{k}": {arm: {"kl1": kl, "kl64": kl, "score": e if arm == "steered" else 0.0}
                       for arm in qp.ARMS} for k, e in enumerate(effect)}
    qp._record(work, "q", {"status": "measured", "identity": {}, "items": items})
    qp.not_measured(work, "missing", "tool not available on this box")


def test_report_judges_only_supplied_thresholds(tmp_path):
    synthetic(tmp_path, [0.9, 0.8, 1.0, 0.7] * 4, 0.02)
    report = qp.build_report(tmp_path, resamples=500)
    entry = report["variants"]["q"]
    assert entry["behavior"]["retention"]["estimate"] == pytest.approx(0.85)
    assert set(entry["verdict"]) - {"rule"} == {"kl64_stock", "kl64_steered", "retention"}
    assert {v for k, v in entry["verdict"].items() if k != "rule"} == {"not_judged"}
    assert report["variants"]["missing"]["reason"] == "tool not available on this box"
    judged = qp.build_report(tmp_path, qp.Thresholds(0.01, 0.05, 0.9), resamples=500)["variants"]["q"]["verdict"]
    assert (judged["kl64_stock"], judged["kl64_steered"], judged["retention"]) == ("fail", "pass", "fail")
    assert qp.failed({"variants": {"q": {"verdict": judged}}}) == ["q"]
    with pytest.raises(ValueError, match="reason"):
        qp.not_measured(tmp_path, "x", "")


def test_cli_skip_and_report_exit_codes(tmp_path, capsys):
    synthetic(tmp_path, [0.9, 0.8, 1.0, 0.7] * 4, 0.02)
    out = tmp_path / "report.json"
    assert main(["quant-parity", "skip", "--json", "--work", str(tmp_path), "--name", "awq",
                 "--reason", "not produced"]) == 0
    assert main(["quant-parity", "report", "--json", "--work", str(tmp_path), "--out", str(out),
                 "--resamples", "200"]) == 0
    assert main(["quant-parity", "report", "--json", "--work", str(tmp_path), "--out", str(out),
                 "--resamples", "200", "--max-kl64-stock", "0.001"]) == 6
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["data"]["failed"] == ["q"]
    report = json.loads(out.read_text())
    assert report["variants"]["awq"]["reason"] == "not produced" and report["variants"]["q"]["kl64"]["stock"]["n"] == 16


@pytest.mark.parametrize("case", ["same", "other", "nan", "inf"])
def test_cli_ingest_gate(setup, tmp_path, monkeypatch, capsys, case):
    import numpy as np
    from transformers import AutoTokenizer

    loaded, file, work = setup
    out = tmp_path / "external"
    external(tiny_loaded(seed=7) if case == "other" else loaded, file, work, out)
    if case in ("nan", "inf"):
        rows = np.fromfile(out / "probe.f32", dtype=np.float32)
        rows[:loaded.spec.d_model] = float(case)
        rows.tofile(out / "probe.f32")
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a, **kw: loaded.tokenizer)
    assert main(["quant-parity", "ingest", str(tmp_path / "push.probed.tenet.safetensors"),
                 "--json", "--work", str(work), "--name", case, "--external", str(out)]) == (0 if case == "same" else 4)
    result = json.loads(capsys.readouterr().out)["data"]
    assert result["binding"]["accepted"] == (case == "same")
    if case in ("nan", "inf"):
        assert result["binding"]["findings"] == ["fingerprint_bad_tensor"]
    record = json.loads((work / "variants" / f"{case}.json").read_text())
    assert ("items" in record) == (case == "same")


@pytest.mark.parametrize("rel,sign", [(None, None), (0, 0.9), (-1, 0.9), (float("nan"), 0.9),
                                    (float("inf"), 0.9), (0.05, -0.1), (0.05, 1.1), (0.05, float("nan"))])
def test_external_requires_valid_tolerance(setup, tmp_path, rel, sign):
    from types import SimpleNamespace

    loaded, file, work = setup
    (tmp_path / "meta.json").write_text(json.dumps({"identity": {}}))
    # In-memory malformed declarations exercise the gate without the format reader's validation.
    tolerance = SimpleNamespace(rel=rel, sign_agree=sign)
    for derivatives in (None, SimpleNamespace(tolerance=None), SimpleNamespace(tolerance=tolerance)):
        binding = file.manifest.binding.model_copy(update={"derivatives": derivatives})
        changed = replace(file, manifest=file.manifest.model_copy(update={"binding": binding}))
        record = qp.ingest_external(changed, work, "bad-tolerance", tmp_path, loaded.tokenizer)
        assert record["status"] == "refused"
        assert record["binding"]["findings"] == ["fingerprint_tolerance_required"]


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_probe_metrics_refuse_nonfinite(setup, value):
    loaded, file, _ = setup
    fresh = build_fingerprint(loaded, file, probes=4)
    for name in ("fp.coords.push", "fp.resid_norms.push"):
        bad = {**fresh, name: torch.full_like(fresh[name], value)}
        with pytest.raises(ValueError, match="fingerprint_bad_tensor"):
            qp.probe_errors(file, bad)
    for key in ("max_coord_rel", "max_norm_rel", "sign_agree"):
        values = {"max_coord_rel": 0.0, "max_norm_rel": 0.0, "sign_agree": 1.0}
        values[key] = value
        assert qp.probe_findings({"push": values}, 0.05, 0.9)


def test_cli_measure_refusal_and_lazy_warmup(setup, tmp_path, monkeypatch, capsys):
    from tenet.engine import load

    _, _, work = setup
    loaded = tiny_loaded(seed=7)
    warmed = []
    def warmup(model, args):
        warmed.append(args)
        hook.remove()
    hook = loaded.model.register_forward_pre_hook(warmup)
    monkeypatch.setattr(load, "load_model", lambda *a, **kw: loaded)
    assert main(["quant-parity", "measure", str(tmp_path / "push.probed.tenet.safetensors"),
                 "--json", "--work", str(work), "--name", "other-cli", "--limit", "3",
                 "--checkpoint", "tiny/quant@" + "1" * 40]) == 4
    assert len(warmed) == 1 and not loaded.model._forward_pre_hooks
    assert json.loads(capsys.readouterr().out)["data"]["status"] == "refused"
