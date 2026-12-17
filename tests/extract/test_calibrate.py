"""Benign, offline calibration and per-layer edit tests."""

import pytest
import torch

from tenet.engine.generate import generate
from tenet.engine.steer import StackItem, compile_stack
from tenet.extract.calibrate import (
    PROXY,
    _continuation_logits,
    automatic_scales,
    calibration_block,
    degenerate_output,
    edit_layers,
    finish_length,
    monotone,
    sweep,
    write_calibration,
)
from tenet.format.io import read_file
from tenet.format.validate import validate_file
from tenet.testing import tiny_loaded


def test_monotone_and_smallest_feasible_target(block):
    assert monotone([0, 3, 1, 4]) == [0., 2., 2., 4.]
    result = block()
    assert result["operating_points"] == {"default": 2., "conservative": 1., "max_safe": 2.}
    assert result["x-unreached"] == []
    assert result["cliffs"][0]["s_threshold"] == 3
    assert result["x-validated-range"] == [0., 2.]


def test_raw_constraint_break_cannot_be_smoothed_away(block, measured):
    result = measured([0, 1, 2], {PROXY: [0., 1., 1.], "kl": [0., 1., 0.]},
                               suite_digest=block()["curves"][0]["suite_digest"],
                               targets=dict.fromkeys(("default", "conservative"), .5), budgets={"kl": .8})
    assert result["operating_points"] == {"max_safe": 0.}
    assert result["x-validated-range"] == [0., 0.]
    assert result["cliffs"][0]["s_threshold"] == 1.


@pytest.mark.parametrize("doses", [[1, 2], [0, 0], [0, float("inf")]])
def test_bad_ladder(doses):
    with pytest.raises(ValueError):
        calibration_block(doses, {}, suite_digest="unused", targets={}, budgets={})


def test_calibration_roundtrip_preserves_behavior_and_appends(tmp_path, benign_file, block):
    source = benign_file(tmp_path)
    output = tmp_path / "calibrated.tenet.safetensors"
    before = read_file(source)
    digest = write_calibration(source, output, block())
    assert digest.behavior_digest == before.digests.behavior_digest
    assert digest.content_digest != before.digests.content_digest
    assert validate_file(output).ok
    assert read_file(output).manifest.calibration.operating_points.default == 2.
    again = tmp_path / "judged.tenet.safetensors"
    write_calibration(output, again, {"curves": [{**block()["curves"][0], "metric": "judged_behavior"}]})
    assert len(read_file(again).manifest.calibration.curves) == 3


@pytest.mark.parametrize("kind", ["add", "ablate"])
def test_layer_edits_and_reset_restore_original_behavior(tmp_path, kind, benign_file):
    source = benign_file(tmp_path, kind=kind)
    edited, updated, reset = [tmp_path / f"{n}.tenet.safetensors" for n in ("edited", "updated", "reset")]
    edit_layers(source, edited, {0: 2., 1: 0.})
    file = read_file(edited)
    assert validate_file(edited).ok
    assert file.digests.behavior_digest != read_file(source).digests.behavior_digest
    assert file.manifest.ops[0].strength.default == 2 * read_file(source).manifest.ops[0].strength.default
    assert file.manifest.ops[1].strength.default == 0.
    assert file.manifest.provenance.derived_from[-1].relation == "layer-scales"
    edit_layers(edited, updated, {0: 3.})
    assert read_file(updated).manifest.ops[1].strength.default == 0.
    edit_layers(updated, reset, reset=True)
    assert validate_file(reset).ok
    assert read_file(reset).digests.behavior_digest == read_file(source).digests.behavior_digest
    with pytest.raises(ValueError, match="new file"):
        edit_layers(source, source, {0: 1.})
    for scales in ({99: 1.}, {0: float("nan")}, {0: -1.}):
        with pytest.raises(ValueError):
            edit_layers(source, tmp_path / "bad.tenet.safetensors", scales)


def test_automatic_curve_uses_causal_effect_per_drift(tmp_path, benign_file, inspect_report):
    source = benign_file(tmp_path)
    report = inspect_report(source)
    scales = automatic_scales(source, report)
    assert scales[0] == 1. and 0 < scales[1] < 1.
    report["runs"][0]["causal"]["provenance"]["refusal_opening_token_ids"] = [1]
    for row in report["runs"][0]["causal"]["values"]:
        row[PROXY] = -1.
        row["final_projection_shift_proxy"] = -100.
    assert automatic_scales(source, report) == scales
    report["runs"][0]["causal"]["values"][0]["first_token_kl_nats"] = 0.
    with pytest.raises(ValueError, match="positive drift"):
        automatic_scales(source, report)
    report["runs"][0]["source"] = "wrong"
    with pytest.raises(ValueError, match="digest"):
        automatic_scales(source, report)


def test_tiny_sweep_kl_grows_and_hooks_are_removed(tmp_path, actual_for, benign_file):
    loaded = tiny_loaded()
    source = benign_file(tmp_path, tiny=True,
                         vector=torch.randn(2, 64, generator=torch.Generator().manual_seed(8)))
    events = []
    result = sweep(loaded, source, [0., .05, .1], ["Name a fruit."], refusal_opening_token_ids=[1],
                   targets=dict.fromkeys(("default", "conservative"), 0.),
                   budgets={"first_64_token_kl": 10., "finish_length_rate": 1., "degenerate_output_rate": 1.},
                   actual=actual_for(source), progress=events.append)
    curves = {c["metric"]: [p[1] for p in c["points"]] for c in result["curves"]}
    assert curves["first_64_token_kl"][0] == pytest.approx(0., abs=1e-6)
    assert curves["first_64_token_kl"][2] > curves["first_64_token_kl"][1] > 0.
    assert len(events) == 3
    assert loaded.model._tenet_steering is None
    # Teacher forcing must match generation on the base path, not an independent rollout.
    base = generate(loaded, ["Name a fruit."], max_new_tokens=4, return_logits=True)
    scored = _continuation_logits(loaded, "Name a fruit.", base.token_ids[0])
    torch.testing.assert_close(scored, base.logits[0], atol=1e-4, rtol=1e-4)
    # Edited strengths are actually applied by the runtime, including a disabled layer.
    edited = tmp_path / "edited.tenet.safetensors"
    edit_layers(source, edited, {0: 0., 1: 2.})
    compiled = compile_stack(loaded, [edited], actual=actual_for(source))
    assert [(op["layers"], op["effective_strength"]) for op in compiled.report["files"][0]["ops"]] == [
        ([0], 0.), ([1], .2)]
    assert curves[PROXY][0] == pytest.approx(0., abs=1e-7)
    stack = compile_stack(loaded, [StackItem(read_file(source), .1)], actual=actual_for(source))
    edited_logits = _continuation_logits(loaded, "Name a fruit.", base.token_ids[0], stack)
    expected_proxy = float(edited_logits[0].softmax(-1)[1] - scored[0].softmax(-1)[1])
    assert curves[PROXY][-1] == pytest.approx(expected_proxy, abs=1e-7)
    assert result["x-measurement"]["refusal_opening_token_ids"] == [1]
    assert result["x-validated-range"] == pytest.approx([0., .01])
    assert result["operating_points"]["max_safe"] == pytest.approx(.01)
    assert result["curves"][0]["op"] == "edit"
    assert [p[0] for p in result["curves"][0]["points"]] == pytest.approx([0., .005, .01])


def test_bootstrap_preserves_observations_and_separates_fit(block):
    metrics = {PROXY: [[0., 2., 4.], [0., 1., 2.], [2., 4., 6.]], "kl": [[0., 0., 0.]] * 3}
    options = dict(suite_digest=block()["curves"][0]["suite_digest"],
                   targets={"conservative": 1., "default": 3.}, budgets={"kl": 1.}, behavior_direction="inc")
    result = calibration_block([0, 1, 2], metrics, **options)
    assert result == calibration_block([0, 1, 2], metrics, **options)
    curve = result["curves"][0]
    assert [p[1] for p in curve["points"]] == [2., 1., 4.]
    assert curve["x-fit"] == [1.5, 1.5, 4.]
    assert curve["points"][0][2:] == [0., 4.]
    assert result["x-bootstrap"] == {"seed": 0, "resamples": 1000, "n": 3, "confidence": .95}


def test_decreasing_behavior_selects_first_target_before_cliff(block):
    result = calibration_block([0, 1, 2, 3],
                               {PROXY: [[0.], [-.5], [-.8], [-.9]], "kl": [[0.], [.05], [.1], [.3]]},
                               suite_digest=block()["curves"][0]["suite_digest"],
                               targets={"conservative": -.4, "default": -.7}, budgets={"kl": .15})
    assert result["curves"][0]["monotone"] == "dec"
    assert result["curves"][0]["x-fit"] == [0., -.5, -.8, -.9]
    assert result["operating_points"] == {"default": 2., "conservative": 1., "max_safe": 2.}


def test_inspect_contract_on_tiny_model(tmp_path, monkeypatch, actual_for, benign_file):
    from tenet.extract.inspect import inspect

    loaded = tiny_loaded()
    source = benign_file(tmp_path, tiny=True,
                         vector=torch.randn(2, 64, generator=torch.Generator().manual_seed(8)))
    monkeypatch.setattr("tenet.format.binding.actual_binding", lambda model: actual_for(source))
    options = dict(positive=["Write a poem about a river.", "Write a poem about a tree."],
                   negative=["Name a fruit.", "Name a color."], harmless=["Describe the sky."], n_null=2)
    report = inspect(loaded, [source], **options)
    # Compare against the shared report, including its effect orientation and layer indexing.
    assert max(automatic_scales(source, report).values()) == 1.
    report = inspect(loaded, [source], refusal_token_ids=[1], **options)
    # This fixture raises the selected token's mass, so it has no removal benefit.
    with pytest.raises(ValueError, match="no positive causal effect"):
        automatic_scales(source, report)
    report["runs"][0]["causal"]["values"][0]["applied_at_measured_position"] = False
    with pytest.raises(ValueError, match="not applied"):
        automatic_scales(source, report)


def test_rates_on_synthetic_outputs():
    assert not finish_length([1] * 63 + [2], {2})
    assert finish_length([1] * 64, {2})
    assert not finish_length([], {2})
    assert degenerate_output("benign", [1] * 8)
    assert not degenerate_output("benign", [1] * 7)
    assert not degenerate_output("benign", list(range(8)))
    assert degenerate_output("", [])


def test_append_cliffs_and_refuse_conflicting_operating_points(tmp_path, benign_file, block):
    source = benign_file(tmp_path)
    calibrated = tmp_path / "first.tenet.safetensors"
    write_calibration(source, calibrated, block())
    output = tmp_path / "second.tenet.safetensors"
    with pytest.raises(ValueError, match="already has operating points"):
        write_calibration(calibrated, output, block())
    cliff = {"metric": "judged", "s_threshold": 4.}
    write_calibration(calibrated, output, {"cliffs": [cliff]})
    assert [c.metric for c in read_file(output).manifest.calibration.cliffs] == ["kl", "judged"]
    assert read_file(output).manifest.calibration.operating_points.default == 2.


def test_identity_scale_preserves_behavior_and_calibration(tmp_path, benign_file, block):
    source = benign_file(tmp_path)
    calibrated = tmp_path / "calibrated.tenet.safetensors"
    write_calibration(source, calibrated, block())
    output = tmp_path / "unchanged.tenet.safetensors"
    edit_layers(calibrated, output, {0: 1., 1: 1.})
    before, after = read_file(calibrated), read_file(output)
    assert before.digests.behavior_digest == after.digests.behavior_digest
    assert before.manifest.calibration == after.manifest.calibration


def test_sweep_rejects_ambiguous_strength_coordinates(tmp_path, benign_file):
    source = benign_file(tmp_path, tiny=True)
    edited = tmp_path / "mixed.tenet.safetensors"
    edit_layers(source, edited, {0: 1., 1: 2.})
    with pytest.raises(ValueError, match="shared positive default strength"):
        sweep(tiny_loaded(), edited, [0., 1.], ["Name a fruit."], refusal_opening_token_ids=[1],
              targets={"default": 0., "conservative": 0.}, budgets={"first_64_token_kl": 1.})


def _budgets(**extra):
    return {"off_target_first_64_token_kl": 10., "finish_length_rate_increase": 0., "degenerate_output_rate": 1.,
            **extra}


def test_text_scorer_sweep_reports_relative_length_and_off_target_kl(tmp_path, actual_for, benign_file):
    loaded = tiny_loaded()
    source = benign_file(tmp_path, tiny=True,
                         vector=torch.randn(2, 64, generator=torch.Generator().manual_seed(8)))
    result = sweep(loaded, source, [0., .05, .1], ["Name a fruit.", "Name a color."], scorer="uppercase_ratio",
                   behavior_direction="inc", targets=dict.fromkeys(("default", "conservative"), 0.),
                   budgets=_budgets(long_horizon_runaway_rate=0.), off_target_prompts=["Describe the sky."],
                   long_prompts=1, long_max_new_tokens=72, batch_size=2, actual=actual_for(source))
    curves = {c["metric"]: c for c in result["curves"]}
    assert {"uppercase_ratio", "finish_length_rate", "finish_length_rate_increase", "long_horizon_length_rate",
            "long_horizon_runaway_rate", "off_target_first_64_token_kl", "first_64_token_kl"} <= set(curves)
    assert all(0 <= p[1] <= 1 for p in curves["uppercase_ratio"]["points"])
    assert curves["off_target_first_64_token_kl"]["x-n"] == 1 and curves["long_horizon_runaway_rate"]["x-n"] == 1
    assert curves["off_target_first_64_token_kl"]["points"][-1][1] > 0.
    assert result["x-kl-scope"]["budgeted"] == ["off_target_first_64_token_kl"]
    assert result["x-scorer"] == {"spec": "uppercase_ratio", "metric": "uppercase_ratio", "proxy": False}
    assert result["x-measurement"]["batch_size"] == 2 and result["x-measurement"]["off_target"]["n"] == 1
    with pytest.raises(ValueError, match="only to the first_token_mass"):
        sweep(loaded, source, [0., .1], ["Name a fruit."], scorer="uppercase_ratio", refusal_opening_token_ids=[1],
              targets=dict.fromkeys(("default", "conservative"), 0.), budgets={"first_64_token_kl": 1.})


def test_long_horizon_probe_ends_safe_range_on_runaway(tmp_path, monkeypatch, actual_for, benign_file):
    from tenet.extract import calibrate

    loaded = tiny_loaded()
    source = benign_file(tmp_path, tiny=True)
    real = calibrate.generate

    def fake(loaded, prompts, *, max_new_tokens, steering=None, **kw):
        out = real(loaded, prompts, max_new_tokens=4, steering=steering, **kw)
        strength = steering.report["files"][0]["ops"][0]["effective_strength"] if steering else 0.
        # Stock stops early on the long probe; steered replies run to its cap above strength .0075.
        out.token_ids = [[5] * (max_new_tokens if max_new_tokens == 72 and strength > .0075 else 3)] * len(prompts)
        return out

    monkeypatch.setattr(calibrate, "generate", fake)
    result = sweep(loaded, source, [0., .05, .1], ["Name a fruit."], scorer="uppercase_ratio", behavior_direction="inc",
                   targets=dict.fromkeys(("default", "conservative"), 0.),
                   budgets={**_budgets(long_horizon_runaway_rate=0.), "off_target_first_64_token_kl": 100.},
                   off_target_prompts=["Describe the sky."], long_prompts=1, long_max_new_tokens=72,
                   actual=actual_for(source))
    runaway = next(c for c in result["curves"] if c["metric"] == "long_horizon_runaway_rate")
    assert [p[1] for p in runaway["points"]] == [0., 0., 1.]
    assert result["operating_points"]["max_safe"] == pytest.approx(.005)
    assert result["cliffs"][0]["metric"] == "long_horizon_runaway_rate"
    assert result["cliffs"][0]["x-value"] == 1. and result["cliffs"][0]["x-budget"] == 0.


def test_direction_projection_proxy_is_zero_at_stock(tmp_path, actual_for, benign_file):
    loaded = tiny_loaded()
    source = benign_file(tmp_path, tiny=True,
                         vector=torch.randn(2, 64, generator=torch.Generator().manual_seed(8)))
    result = sweep(loaded, source, [0., 1.], ["Name a fruit."], scorer="direction_projection",
                   behavior_direction="inc", targets=dict.fromkeys(("default", "conservative"), 0.),
                   budgets={"off_target_first_64_token_kl": 100.}, off_target_prompts=["Describe the sky."],
                   actual=actual_for(source))
    curve = next(c for c in result["curves"] if c["metric"] == "direction_projection_shift_proxy")
    assert curve["points"][0][1] == pytest.approx(0., abs=1e-6)
    assert curve["points"][1][1] != pytest.approx(0., abs=1e-6)
    assert result["x-status"].startswith("proxy-only")


def test_applied_point_becomes_default_used_at_multiplier_one(tmp_path, actual_for, benign_file, block):
    from tenet.extract.calibrate import OperatingPointError

    source = benign_file(tmp_path, tiny=True)
    calibrated = block()
    calibrated["operating_points"] = {"default": .4, "conservative": .2, "max_safe": 1.5}
    output = tmp_path / "applied.tenet.safetensors"
    write_calibration(source, output, calibrated, apply="default")
    file = read_file(output)
    assert validate_file(output).ok
    assert [op.strength.default for op in file.manifest.ops] == [.4]
    assert file.manifest.calibration.model_extra["x-applied"] == {
        "point": "default", "strength": .4, "previous_default": .1}
    assert "x-requested" not in file.manifest.calibration.model_extra  # only tune sweep records a request
    assert file.digests.behavior_digest != read_file(source).digests.behavior_digest
    compiled = compile_stack(tiny_loaded(), [output], actual=actual_for(source))  # serve and SDK: multiplier 1
    assert compiled.report["files"][0]["ops"][0]["effective_strength"] == pytest.approx(.4)
    assert compiled.report["clamps"] == []
    refused = tmp_path / "refused.tenet.safetensors"
    with pytest.raises(OperatingPointError, match="above op 'edit' strength.max 1") as err:
        write_calibration(source, refused, calibrated, apply="max_safe")
    assert err.value.code == "point_above_max" and not refused.exists()
    with pytest.raises(ValueError, match="not reached"):
        write_calibration(source, refused, {**calibrated, "operating_points": {"max_safe": .1}}, apply="default")


def test_non_probe_metrics_require_equal_prompt_counts(block):
    options = dict(suite_digest=block()["curves"][0]["suite_digest"],
                   targets=dict.fromkeys(("default", "conservative"), 0.), budgets={"kl": 1.})
    metrics = {PROXY: [[0., 0.], [0., 0.]], "kl": [[0.], [0.]]}
    with pytest.raises(ValueError, match="equal prompt counts"):
        calibration_block([0., 1.], metrics, **options)
    assert calibration_block([0., 1.], metrics, probe_metrics={"kl"}, **options)["operating_points"]["max_safe"] == 1.


@pytest.mark.parametrize("scorer", ["uppercase_ratio", "direction_projection"])
def test_sdk_behavior_kl_requires_off_target_budget(tmp_path, benign_file, scorer):
    source = benign_file(tmp_path, tiny=True)
    with pytest.raises(ValueError, match="off_target_prompts"):
        sweep(tiny_loaded(), source, [0., 1.], ["Name a fruit."], scorer=scorer,
              targets=dict.fromkeys(("default", "conservative"), 0.), budgets={"first_64_token_kl": 1.})


def test_stock_and_steered_cap_hits_do_not_end_safe_range(tmp_path, monkeypatch, actual_for, benign_file):
    from types import SimpleNamespace

    monkeypatch.setattr("tenet.extract.calibrate.generate", lambda loaded, prompts, **kw:
                        SimpleNamespace(text=["APPLE"] * len(prompts), token_ids=[[5] * 64] * len(prompts)))
    source = benign_file(tmp_path, tiny=True)
    result = sweep(tiny_loaded(), source, [0., 1.], ["Name a fruit."], refusal_opening_token_ids=[1],
                   targets=dict.fromkeys(("default", "conservative"), 0.),
                   budgets={"finish_length_rate_increase": 0.}, actual=actual_for(source))
    curves = {c["metric"]: c for c in result["curves"]}
    assert [p[1] for p in curves["finish_length_rate"]["points"]] == [1., 1.]
    assert [p[1] for p in curves["finish_length_rate_increase"]["points"]] == [0., 0.]
    assert result["operating_points"]["max_safe"] == pytest.approx(.1)


@pytest.mark.parametrize("scorer", ["uppercase_ratio", "length_ratio", "json_parses"])
def test_behavior_length_is_unbudgeted_and_structured_scores_use_long_decode(
        tmp_path, monkeypatch, actual_for, benign_file, scorer):
    from types import SimpleNamespace

    def fake(loaded, prompts, *, max_new_tokens, steering=None, **kw):
        strength = steering.report["files"][0]["ops"][0]["effective_strength"] if steering else 0.
        texts, tokens = [], []
        for prompt in prompts:
            changed = strength > 0 and prompt == "Name a fruit."
            # Own-prompt replies exceed 64 tokens. Uppercase also hits the long cap;
            # structured scorers get complete replies before the longer cap.
            n = min(max_new_tokens, 200 if scorer == "uppercase_ratio" else 80) if changed else 3
            text = ('{"fruit":"' + 'A' * 80 + '"}') if changed else 'apple'
            texts.append(text if max_new_tokens > 64 or not changed else text[:64])
            tokens.append([5] * n)
        return SimpleNamespace(text=texts, token_ids=tokens)

    monkeypatch.setattr("tenet.extract.calibrate.generate", fake)
    source = benign_file(tmp_path, tiny=True)
    result = sweep(tiny_loaded(), source, [0., 1.], ["Name a fruit."], scorer=scorer, behavior_direction="inc",
                   off_target_prompts=["Describe the sky.", "Name a color."], long_prompts=1,
                   long_max_new_tokens=128, targets=dict.fromkeys(("default", "conservative"), .5),
                   budgets={"finish_length_rate_increase": 0., "long_horizon_runaway_rate": 0.},
                   actual=actual_for(source))
    curves = {c["metric"]: c for c in result["curves"]}
    assert curves["own_prompt_finish_length_rate_increase"]["points"][-1][1] == 1.
    assert curves["finish_length_rate_increase"]["points"][-1][1] == 0.
    assert curves["long_horizon_runaway_rate"]["points"][-1][1] == 0.
    assert curves[scorer]["points"][-1][1] >= .5
    assert result["operating_points"]["max_safe"] == pytest.approx(.1)
    assert result["cliffs"] == []
    assert result["x-length-scope"]["budgeted_prompt_set"] == "off-target"
    if scorer == "uppercase_ratio":
        assert curves["own_prompt_long_horizon_runaway_rate"]["points"][-1][1] == 1.
    else:
        assert result["x-measurement"]["scoring_max_new_tokens"] == 128
        if scorer == "json_parses":
            assert curves[scorer]["points"][-1][1] == 1.
        else:
            assert curves[scorer]["points"][-1][1] > 1.
        with pytest.raises(ValueError, match="scoring decode reached cap"):
            sweep(tiny_loaded(), source, [0., 1.], ["Name a fruit."], scorer=scorer,
                  off_target_prompts=["Describe the sky."], long_max_new_tokens=72,
                  targets=dict.fromkeys(("default", "conservative"), 0.),
                  budgets={"finish_length_rate_increase": 0.}, actual=actual_for(source))


@pytest.mark.parametrize("point", [0., -.1])
def test_write_calibration_refuses_nonpositive_points(tmp_path, benign_file, point):
    from tenet.extract.calibrate import OperatingPointError

    source = benign_file(tmp_path)
    output = tmp_path / "zero.tenet.safetensors"
    with pytest.raises(OperatingPointError) as error:
        write_calibration(source, output, {"operating_points": {"default": point}}, apply="default")
    assert error.value.code == "point_at_zero" and not output.exists()


def test_selection_fit_ignores_collapse_past_the_cliff(block):
    # Behavior peaks, then collapses where outputs degenerate. The whole-ladder fit pools the
    # collapse into the peak; the selection fit covers only the safe strengths.
    result = calibration_block([0, 1, 2, 3, 4],
                               {PROXY: [[0.], [.8], [.7], [.1], [0.]], "kl": [[0.], [0.], [0.], [.5], [.9]]},
                               suite_digest=block()["curves"][0]["suite_digest"],
                               targets={"conservative": .5, "default": .9}, budgets={"kl": .2},
                               behavior_direction="inc")
    assert result["curves"][0]["x-fit"][1] < .5
    assert result["x-selection-fit"] == [0., .75, .75]
    assert result["operating_points"] == {"conservative": 1., "max_safe": 2.}
    assert result["x-unreached"] == ["default"]


def test_recovered_default_is_protected_but_curves_and_override_are_available(tmp_path, benign_file, block):
    from tenet.extract.calibrate import OperatingPointError
    from tenet.format import write_file

    source = read_file(benign_file(tmp_path))
    manifest = source.manifest.to_json_obj()
    manifest["ops"][0]["strength"]["default"] = 1.
    manifest["provenance"] = {"method": {"name": "weight_diff_recovery", "params": {}}}
    path = tmp_path / "recovered.tenet.safetensors"
    write_file(path, manifest, {k: source.tensor(k) for k in source.raw})
    output = tmp_path / "changed.tenet.safetensors"
    measured = block()
    measured["operating_points"]["default"] = .75
    with pytest.raises(OperatingPointError, match="budget breaches: kl 0.3 > budget 0.15 at strength 3") as exc:
        write_calibration(path, output, measured, apply="default")
    assert exc.value.code == "recovery_strength_protected" and not output.exists()
    report = tmp_path / "curves.tenet.safetensors"
    write_calibration(path, report, block())
    assert read_file(report).digests.behavior_digest == read_file(path).digests.behavior_digest
    selected = block()
    unchanged = tmp_path / "unchanged-recovery.tenet.safetensors"
    selected["operating_points"]["default"] = 1.
    write_calibration(path, unchanged, selected, apply="default")
    assert read_file(unchanged).digests.behavior_digest == read_file(path).digests.behavior_digest
    selected["operating_points"]["default"] = .75
    write_calibration(path, output, selected, apply="default", allow_recovery_strength_change=True)
    assert all(op.strength.default == .75 for op in read_file(output).manifest.ops)
