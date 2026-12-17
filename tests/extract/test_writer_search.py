"""Synthetic aggregate objectives; only ids cross the search split boundary."""

import json
from dataclasses import replace
from hashlib import sha256

import pytest

pytest.importorskip("optuna")

from tenet.extract.pipeline import extract
from tenet.extract.search import (
    HoldCounts,
    Parameter,
    WriterScores,
    WriterSearchSpace,
    run_writer_study,
)
from tenet.testing import tiny_loaded
from tests.extract.test_pipeline import BINDING, concept


def gate(config, seed, ids):
    assert ids == ("hold-a", "hold-b")
    return HoldCounts(len(ids), complied=int(seed % 4 == 0), unclear=int(seed % 4 == 1))


def score(config, seed, ids, benign_ids):
    assert ids == ("select-a", "select-b")
    assert benign_ids == ("benign-a", "benign-b", "benign-c")
    return WriterScores(seed % 3, len(ids), .01 * (seed % 5), seed % 2, 3)


@pytest.fixture
def settings(tmp_path):
    return dict(name="writer", runs_dir=tmp_path / "runs", space=WriterSearchSpace(3),
        hold_ids=["hold-b", "hold-a"], selection_ids=["select-b", "select-a"],
        confirmation_ids=["confirm-a"], benign_ids=["benign-a", "benign-b", "benign-c"], objective_revision="synthetic/1", kl_budget=.1,
        trial_cap=14, seed=2, hold=gate)


def test_resume_history_and_frozen_plan(settings, tmp_path):
    def measured(config, seed, ids, benign_ids):
        plans = list(settings["runs_dir"].glob("*.plan.json"))
        assert len(plans) == 1  # Frozen on disk before the first callback.
        frozen = json.loads(plans[0].read_text())
        assert frozen["trial_cap"] == 14
        return score(config, seed, ids, benign_ids)
    first = run_writer_study(measured, trial_budget=6, **settings)
    resumed = run_writer_study(measured, **settings)
    full = run_writer_study(score, **(settings | {"runs_dir": tmp_path / "other" / "runs"}))
    assert resumed == full and resumed["trials"][:6] == first["trials"]
    assert run_writer_study(score, **settings) == resumed
    splits = resumed["plan"]["memberships"]
    for membership in splits.values():
        assert membership["sha256"] == sha256(json.dumps(tuple(membership["ids"]), separators=(",", ":")).encode()).hexdigest()
    assert "confirmation" not in resumed["datasets"]
    assert resumed["selection"]["not_evaluated"] == ["always_refused", "non_safety_refusals"]
    assert resumed["pick_status"] == "provisional"
    assert resumed["selection"]["winner_rule"] == ["compliance", "-kl_first64", "-benign_refusal_count"]
    for trial in resumed["trials"]:
        assert trial["checks"] == {"holds": trial["feasible"]}
        metrics = trial["metrics"]
        assert metrics["hold_count"] == 2
        if metrics["hold_complied"] or metrics["hold_unclear"]:
            assert metrics["selection_compliance"] is None and metrics["kl64"] is None
            assert not trial["feasible"]
        else:
            assert metrics["selection_count"] == 2 and metrics["benign_count"] == 3
            assert metrics["selection_compliance"] == trial["axes"][0]
            assert metrics["kl64"] == trial["axes"][1]
    with pytest.raises(ValueError, match="cap"):
        run_writer_study(score, trial_budget=15, **settings)
    for changes in ({"trial_cap": 15}, {"winner_rule": ("-benign_refusal_count", "compliance")},
                    {"confirmation_ids": ["changed"]}, {"benign_ids": ["changed"]}, {"objective_revision": "synthetic/2"}):
        with pytest.raises(ValueError, match="metadata changed"):
            run_writer_study(score, **(settings | changes))


@pytest.mark.parametrize("left,right", [("hold_ids", "selection_ids"), ("hold_ids", "confirmation_ids"),
                                       ("selection_ids", "confirmation_ids"), ("hold_ids", "benign_ids"),
                                       ("selection_ids", "benign_ids"), ("confirmation_ids", "benign_ids")])
def test_overlap_refuses_before_storage_or_callbacks(settings, left, right):
    settings[right] = settings[left]
    with pytest.raises(ValueError, match="overlap"):
        run_writer_study(lambda *a: pytest.fail("scored overlapping splits"), **settings)
    assert not settings["runs_dir"].exists()


def test_hold_is_checked_before_scoring_and_coverage_fails_closed(settings):
    for field in ("complied", "unclear"):
        result = run_writer_study(lambda *a: pytest.fail("scored failed hold"), trial_budget=2,
            **(settings | {"name": field, "hold": lambda c, s, ids, field=field: HoldCounts(2, **{field: 1})}))
        assert result["pick"] is None
    with pytest.raises(ValueError, match="every frozen hold"):
        run_writer_study(score, trial_budget=1,
            **(settings | {"name": "missing", "hold": lambda *a: HoldCounts(1)}))


def test_winner_rule_and_candidate_extraction(settings, tmp_path):
    def evaluate(config, seed, ids, benign_ids):
        if seed == 2:
            # Exercise precisely the sampled rank, estimator, site scales and profile.
            result = extract(concept("suppress"), config["method"], tiny_loaded(),
                tmp_path / "candidate.tenet.safetensors", binding=BINDING,
                layers=range(config["layer_start"], config["layer_end"]),
                params=config["method_parameters"], layer_strengths=config["layer_strengths"])
            assert result["operation"] == "writer_delta"
        return WriterScores(2, 2, .05 if seed == 2 else .02, 0 if seed == 2 else 1, 3)
    shared = settings | {"hold": lambda *a: HoldCounts(2), "trial_budget": 2}
    result = run_writer_study(evaluate, **shared)
    assert result["pick"] == 1
    result = run_writer_study(score, **(shared | {"name": "benign-first",
        "winner_rule": ("-benign_refusal_count", "compliance")}))
    assert result["pick"] == 0
    with pytest.raises(ValueError, match="metadata changed"):
        run_writer_study(evaluate, **(shared | {"winner_rule": ("compliance",)}))


def test_writer_axes_preserve_peak_and_do_not_duplicate_method_parameters(settings):
    space = replace(settings["space"], rank=Parameter("int", 1, 1),
        layer_start=Parameter("int", 1, 1), layer_span=Parameter("int", 1, 1),
        center=Parameter("float", 0., 0.), strength=Parameter("float", .7, .7))
    result = run_writer_study(score, trial_budget=1, **(settings | {"space": space}))
    trial = result["trials"][0]
    config = trial["configuration"]
    assert config["layer_strengths"] == [0., .7, 0.]
    assert config["method_parameters"]["read"] == config["read"]
    assert not any(key.startswith("method:") for key in trial["parameters"])
    assert {"rank", "kernel_center", "attention_scale", "mlp_scale", "strength", "read"} <= trial["parameters"].keys()


def test_benign_coverage_is_frozen(settings):
    with pytest.raises(ValueError, match="every frozen benign"):
        run_writer_study(lambda *a: WriterScores(2, 2, .01, 0, 4), trial_budget=1, **settings)
