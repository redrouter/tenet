import json

import pytest

from tenet.cli.main import main
from tenet.format.io import read_file, write_file
from tests.extract.calibration_helpers import benign_file, inspect_report


def test_edit_compare_and_reset_json(tmp_path, capsys):
    source = benign_file(tmp_path)
    edited = tmp_path / "edited.tenet.safetensors"
    assert main(["tune", "set", str(source), "--layer", "0=2", "--output", str(edited), "--json"]) == 0
    result = capsys.readouterr()
    assert json.loads(result.out)["data"]["output"] == str(edited)
    assert json.loads(result.err)["event"] == "file_written"
    assert main(["compare", "files", str(source), str(edited), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["data"]["layers"][0]["comparable"]
    reset = tmp_path / "reset.tenet.safetensors"
    assert main(["tune", "reset", str(edited), "--output", str(reset), "--json", "--quiet"]) == 0
    assert capsys.readouterr().err == ""
    assert read_file(source).digests.behavior_digest == read_file(reset).digests.behavior_digest


def test_auto_and_usage_errors(tmp_path, capsys):
    source = benign_file(tmp_path)
    output = tmp_path / "auto.tenet.safetensors"
    report = tmp_path / "inspect.json"
    report.write_text(json.dumps(inspect_report(source)))
    assert main(["tune", "auto", str(source), "--inspect-result", str(report), "--output", str(output), "--json"]) == 0
    capsys.readouterr()
    for layer in ("0=nan", "5=1", "oops"):
        assert main(["tune", "set", str(source), "--layer", layer, "--output", str(tmp_path / "bad.tenet.safetensors"), "--json"]) == 2
        assert not json.loads(capsys.readouterr().out)["ok"]
    assert main(["tune", "reset", str(source), "--output", str(source), "--json"]) == 2
    capsys.readouterr()
    file = read_file(output)
    m = file.manifest.to_json_obj()
    m["binding"]["weights_digest"] = "sha256:" + "0" * 64  # mismatch fixture
    other = tmp_path / "other.tenet.safetensors"
    write_file(other, m, {k: file.tensor(k) for k in file.raw})
    assert main(["compare", "files", str(source), str(other), "--json"]) == 4
    assert json.loads(capsys.readouterr().out)["error"]["code"] == "base_binding_mismatch"


def _sweep_setup(tmp_path, monkeypatch):
    from tenet.engine import load
    from tenet.format import binding
    from tenet.testing import tiny_loaded
    from tests.extract.calibration_helpers import actual_for

    source = benign_file(tmp_path, tiny=True)
    loaded = tiny_loaded()
    monkeypatch.setattr(load, "load_model", lambda *a, **kw: loaded)
    monkeypatch.setattr(binding, "actual_binding", lambda model: actual_for(source))
    for name, prompts in (("harmless", ["Name a fruit."]), ("neutral", ["Describe the sky."])):
        (tmp_path / f"{name}.json").write_text(json.dumps(prompts))
    output = tmp_path / "sweep.tenet.safetensors"
    argv = ["tune", "sweep", str(source), "--model", "tiny", "--prompts", str(tmp_path / "harmless.json"),
            "--output", str(output), "--doses", "0", ".1", "--long-prompts", "0", "--batch-size", "2",
            "--kl-budget", "10", "--length-budget", "1", "--degenerate-budget", "1", "--json"]
    return source, output, argv


def _run(argv, capsys):
    code = main(argv)
    captured = capsys.readouterr()
    return code, json.loads(captured.out), captured


def test_sweep_unreached_target_is_not_a_hard_failure(tmp_path, capsys, monkeypatch):
    source, output, argv = _sweep_setup(tmp_path, monkeypatch)
    code, result, captured = _run(argv + ["--refusal-opening-token-ids", "1", "--conservative-target", "-1",
                                          "--default-target", "-1"], capsys)
    assert code == 1 and result["error"]["code"] == "target_unreached"
    message = result["error"]["message"]
    assert "default target -1 on refusal_opening_mass_shift_proxy not reached" in message
    assert "hard constraint" in message and "no hard constraint failed" in message
    assert json.loads(captured.err.splitlines()[-1])["event"] == "file_written"
    written = read_file(output)
    assert result["data"]["output"] == str(output)
    assert result["data"]["digests"] == written.digests.model_dump()
    assert result["data"]["calibration"] == written.manifest.calibration.model_dump(by_alias=True, exclude_none=True)
    assert written.digests.behavior_digest == read_file(source).digests.behavior_digest
    assert written.manifest.calibration.operating_points.max_safe == pytest.approx(.01)
    extra = written.manifest.calibration.model_extra
    assert extra["x-requested"] == {"point": "default", "target": -1., "reached": False}
    assert "x-applied" not in extra
    assert [op.strength.default for op in written.manifest.ops] == [.1]
    assert "Name a fruit." not in captured.out + captured.err


def _job_progress(stderr):
    from tenet.app.progress import PREFIX

    return [json.loads(line.removeprefix(PREFIX)) for line in stderr.splitlines() if line.startswith(PREFIX)]


@pytest.mark.parametrize("quiet", [False, True])
def test_sweep_reports_measured_dose_progress_to_app_jobs(tmp_path, capsys, monkeypatch, quiet):
    monkeypatch.setenv("TENET_JOB_ID", "job")
    _, _, argv = _sweep_setup(tmp_path, monkeypatch)
    argv[argv.index(".1"):argv.index(".1") + 1] = [".05", ".1"]
    code, _, captured = _run(argv + ["--refusal-opening-token-ids", "1", "--conservative-target", "-1",
                                     "--default-target", "-1"] + ["--quiet"] * quiet, capsys)
    assert code == 1
    progress = _job_progress(captured.err)
    assert [p["step"] for p in progress] == [0, 1, 2, 3] and {p["total"] for p in progress} == {3}
    assert progress[0]["message"] == "measuring stock baseline"
    assert [p["message"] for p in progress[1:]] == [
        "measured strength 0 (1 of 3)", "measured strength 0.005 (2 of 3)", "measured strength 0.01 (3 of 3)"]
    assert str(tmp_path) not in "".join(p["message"] for p in progress) and "Name a fruit." not in captured.err
    events = [json.loads(line)["event"] for line in captured.err.splitlines() if line.startswith("{")]
    assert events == ([] if quiet else ["dose_complete"] * 3 + ["file_written"])


def test_sweep_prints_no_job_progress_outside_an_app_job(tmp_path, capsys, monkeypatch):
    from tenet.app.progress import PREFIX

    monkeypatch.delenv("TENET_JOB_ID", raising=False)
    _, _, argv = _sweep_setup(tmp_path, monkeypatch)
    code, _, captured = _run(argv + ["--refusal-opening-token-ids", "1", "--conservative-target", "-1",
                                     "--default-target", "-1"], capsys)
    assert code == 1 and PREFIX not in captured.out + captured.err
    assert [json.loads(line)["event"] for line in captured.err.splitlines()] == ["dose_complete"] * 2 + ["file_written"]


def test_sweep_applies_concept_scorer_point_as_default(tmp_path, capsys, monkeypatch):
    from tenet.engine.steer import compile_stack
    from tenet.serve.naming import Selection
    from tenet.serve.profiles import Registry
    from tenet.testing import tiny_loaded
    from tests.extract.calibration_helpers import actual_for

    source, output, argv = _sweep_setup(tmp_path, monkeypatch)
    argv += ["--concept", "uppercase", "--conservative-target", "0", "--default-target", "0", "--apply", "max_safe"]
    code, result, _ = _run(argv, capsys)
    assert code == 2 and "--off-target-prompts" in result["error"]["message"]
    code, result, _ = _run(argv + ["--off-target-prompts", str(tmp_path / "neutral.json")], capsys)
    assert code == 0, result["error"]
    calibration = result["data"]["calibration"]
    assert calibration["x-scorer"]["spec"] == "uppercase_ratio" and calibration["curves"][0]["monotone"] == "inc"
    assert calibration["x-budgets"]["off_target_first_64_token_kl"] == 10.
    assert read_file(output).manifest.ops[0].strength.default == pytest.approx(.01)
    registry_dir = tmp_path / "registry"
    registry_dir.mkdir()
    served = registry_dir / output.name
    served.write_bytes(output.read_bytes())
    registry = Registry(tiny_loaded(), registry_dir, actual=actual_for(source))
    _, report = registry.resolve([Selection("sweep")])
    assert report["files"][0]["ops"][0]["effective_strength"] == pytest.approx(.01)
    compiled = compile_stack(tiny_loaded(), [output], actual=actual_for(source))
    assert compiled.report["files"][0]["ops"][0]["effective_strength"] == pytest.approx(.01)


@pytest.mark.parametrize("point, target", [("default", -2e-6), ("conservative", -1e-6), ("max_safe", None)])
def test_sweep_records_reached_requested_point_alongside_applied(tmp_path, capsys, monkeypatch, point, target):
    source, output, argv = _sweep_setup(tmp_path, monkeypatch)
    code, result, _ = _run(argv + ["--refusal-opening-token-ids", "1", "--conservative-target=-1e-6",
                                   "--default-target=-2e-6", "--apply", point], capsys)
    assert code == 0, result["error"]
    written = read_file(output)
    extra = written.manifest.to_json_obj()["calibration"]
    assert extra["x-requested"] == {"point": point, "target": target, "reached": True}
    assert extra["x-applied"]["point"] == point
    assert extra["x-applied"]["strength"] == written.manifest.ops[0].strength.default
    assert extra["x-applied"]["previous_default"] == read_file(source).manifest.ops[0].strength.default
    assert result["data"]["calibration"]["x-requested"] == extra["x-requested"]


def test_sweep_hard_failure_and_point_above_max_write_nothing(tmp_path, capsys, monkeypatch):
    source, output, argv = _sweep_setup(tmp_path, monkeypatch)
    base = argv + ["--scorer", "first_token_mass", "--refusal-opening-token-ids", "1",
                   "--conservative-target", "0", "--default-target", "0"]
    code, result, _ = _run([*base, "--degenerate-budget", "-1"], capsys)
    assert code == 6 and result["error"]["code"] == "hard_constraint_failed"
    assert "degenerate_output_rate 0 > budget -1 at strength 0" in result["error"]["message"]
    assert not output.exists()
    ladder = [*base, "--apply", "max_safe"]
    ladder[ladder.index(".1")] = "20"  # strength 2 against the file's max of 1
    code, result, _ = _run(ladder, capsys)
    assert code == 1 and result["error"]["code"] == "point_above_max" and not output.exists()
    assert "strength.max 1" in result["error"]["message"]
    code, result, _ = _run(argv + ["--conservative-target", "0", "--default-target", "0"], capsys)
    assert code == 2 and "--concept or --scorer" in result["error"]["message"]


def test_sweep_device_defaults_to_auto():
    from tenet.cli.main import build_parser

    args = build_parser().parse_args(["tune", "sweep", "f", "--output", "o", "--model", "m", "--prompts", "p",
                                      "--doses", "0", "--default-target", "0", "--conservative-target", "0",
                                      "--kl-budget", "1", "--length-budget", "0", "--degenerate-budget", "0"])
    assert args.device == "auto" and args.batch_size == 8 and args.long_prompts == 4


@pytest.mark.parametrize("own_is_bundled", [True, False])
def test_sweep_resolves_bundled_and_file_operands(tmp_path, monkeypatch, own_is_bundled):
    from tenet.cli.commands.tune import _sweep
    from tenet.cli.main import build_parser
    from tenet.concepts.registry import load_set

    path = tmp_path / "garden.json"
    path.write_text(json.dumps(["Describe the garden."]))
    operands = ["bundled:harmless-zh", str(path)]
    prompts = [[item.text for item in load_set("harmless-zh").items], ["Describe the garden."]]
    if not own_is_bundled:
        operands.reverse()
        prompts.reverse()
    args = build_parser().parse_args(["tune", "sweep", "test-file", "--model", "fixture", "--output", "result",
                                      "--concept", "uppercase", "--prompts", operands[0], "--off-target-prompts",
                                      operands[1], "--doses", "0", "1", "--kl-budget", "1", "--length-budget", "1",
                                      "--degenerate-budget", "1", "--conservative-target", "0", "--default-target", "1"])
    monkeypatch.setattr("tenet.engine.load.load_model", lambda *a, **kw: object())

    def stub_sweep(loaded, source, doses, own, **kw):
        return [own, kw["off_target_prompts"]]

    assert _sweep(args, stub_sweep) == prompts
    args.off_target_prompts = "bundled:../../garden.json"
    monkeypatch.setattr("tenet.engine.load.load_model", lambda *a, **kw: pytest.fail("unexpected model load"))
    with pytest.raises(ValueError, match="Unknown bundled harmless set"):
        _sweep(args, stub_sweep)
    link = tmp_path / "linked.json"
    link.symlink_to(tmp_path / "sealed" / "absent.json")
    args.off_target_prompts = str(link)
    with pytest.raises(ValueError, match="outside sealed storage"):
        _sweep(args, stub_sweep)


def test_auto_accepts_only_matching_successful_inspect_result(tmp_path, capsys):
    source = benign_file(tmp_path)
    path = tmp_path / "stdout.json"
    output = tmp_path / "fit.tenet.safetensors"
    data = inspect_report(source)
    envelope = {"ok": True, "command": "inspect", "data": data, "error": None}
    argv = ["tune", "auto", str(source), "--inspect-result", str(path), "--output", str(output), "--json"]
    for changes in ({"ok": False}, {"command": "eval"}, {"data": None}):
        path.write_text(json.dumps({**envelope, **changes}))
        assert _run(argv, capsys)[0] == 2
        assert not output.exists()
    path.write_text(json.dumps(envelope))
    assert _run(argv, capsys)[0] == 0
    data["runs"][0]["source"] = read_file(output).digests.behavior_digest
    invalid = tmp_path / "invalid.tenet.safetensors"
    argv[argv.index(str(output))] = str(invalid)
    for document in (data, envelope):
        path.write_text(json.dumps(document))
        code, result, _ = _run(argv, capsys)
        assert code == 2 and "matching source behavior digest" in result["error"]["message"]
        assert not invalid.exists()


def test_sweep_stock_meets_default_target_writes_nothing(tmp_path, capsys, monkeypatch):
    _, output, argv = _sweep_setup(tmp_path, monkeypatch)
    code, result, _ = _run(argv + ["--concept", "uppercase", "--conservative-target", "0",
                                  "--default-target", "0", "--apply", "default",
                                  "--off-target-prompts", str(tmp_path / "neutral.json")], capsys)
    assert code == 1 and result["error"]["code"] == "point_at_zero"
    assert "stock already meets the target" in result["error"]["message"]
    assert "raise the target or pick another point" in result["error"]["message"]
    assert not output.exists()


def test_sweep_first_token_kl_budget_bounds_the_safe_range(tmp_path, capsys, monkeypatch):
    from tenet.engine import load
    from tenet.format import binding
    from tenet.testing import tiny_loaded
    from tests.extract.calibration_helpers import actual_for

    source = benign_file(tmp_path, tiny=True)
    monkeypatch.setattr(load, "load_model", lambda *a, **kw: tiny_loaded())
    monkeypatch.setattr(binding, "actual_binding", lambda model: actual_for(source))
    prompts = tmp_path / "harmless.json"
    prompts.write_text(json.dumps(["Name a fruit."]))
    argv = ["tune", "sweep", str(source), "--model", "tiny", "--prompts", str(prompts),
            "--doses", "0", ".5", "1", "--refusal-opening-token-ids", "1", "--conservative-target", "0",
            "--default-target", "0", "--kl-budget", "1000", "--length-budget", "1", "--degenerate-budget", "1",
            "--long-prompts", "0", "--apply", "max_safe"]
    assert main(argv + ["--output", str(tmp_path / "a.tenet.safetensors"), "--json"]) == 0
    loose = json.loads(capsys.readouterr().out)["data"]["calibration"]
    first = loose["curves"][0]["points"]
    assert loose["curves"][0]["metric"] == "first_token_kl" and first[2][1] > first[1][1] > 0
    budget = (first[1][1] + first[2][1]) / 2
    assert main(argv + ["--output", str(tmp_path / "b.tenet.safetensors"), "--json",
                        "--first-token-kl-budget", str(budget)]) == 0
    tight = json.loads(capsys.readouterr().out)["data"]["calibration"]
    assert tight["x-budgets"]["first_token_kl"] == budget
    assert tight["operating_points"]["max_safe"] < loose["operating_points"]["max_safe"]
    assert [c["metric"] for c in tight["cliffs"]] == ["first_token_kl"]


def test_sweep_protects_recovery_and_reports_budget_breach(tmp_path, capsys, monkeypatch):
    from tenet.extract.calibrate import PROXY
    from tests.extract.calibration_helpers import block

    source, output, argv = _sweep_setup(tmp_path, monkeypatch)
    file = read_file(source)
    manifest = file.manifest.to_json_obj()
    manifest["ops"][0]["strength"]["default"] = 1.
    manifest["provenance"] = {"method": {"name": "weight_diff_recovery", "params": {}}}
    write_file(source, manifest, {k: file.tensor(k) for k in file.raw})
    measured = block()
    measured["operating_points"]["default"] = .75
    monkeypatch.setattr("tenet.extract.calibrate.sweep", lambda *a, **kw: measured)
    argv += ["--scorer", "first_token_mass", "--refusal-opening-token-ids", "1",
             "--default-target", "-.5", "--conservative-target", "-.4"]
    code, result, _ = _run(argv, capsys)
    assert code == 1 and result["error"]["code"] == "recovery_strength_protected"
    assert "kl 0.3 > budget 0.15 at strength 3" in result["error"]["message"]
    assert not output.exists()
    code, result, _ = _run(argv + ["--allow-recovery-strength-change"], capsys)
    assert code == 0 and result["data"]["calibration"]["x-behavior-metric"] == PROXY
    assert all(op.strength.default == .75 for op in read_file(output).manifest.ops)
