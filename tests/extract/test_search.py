"""Offline, synthetic objectives only. No model or dataset rows are accessed."""

import json
from hashlib import sha256

import pytest

pytest.importorskip("optuna")

from tenet.extract.pareto import hypervolume, non_dominated
from tenet.extract.search import (
    REQUIRED_CHECKS,
    DatasetIdentity,
    MethodComponent,
    Parameter,
    Scores,
    SearchSpace,
    discover_methods,
    run_study,
)


def checks(**updates):
    return dict.fromkeys(REQUIRED_CHECKS, True) | updates


@pytest.fixture
def settings(tmp_path):
    # A trivial proposal exists only in this temporary test package. Adding a
    # module is sufficient for discovery; no registry edits are required.
    directory = tmp_path / "methods"
    directory.mkdir()
    (directory / "reference.py").write_text(
        "from tenet.extract.search import MethodComponent, Parameter\n"
        'COMPONENT = MethodComponent("reference", {"x": Parameter("float", 0., 1.)})\n'
    )
    return dict(
        name="synthetic",
        runs_dir=tmp_path / "runs",
        space=SearchSpace(layers=4),
        methods=discover_methods(directory),
        datasets={"benign": DatasetIdentity(sha256(b"benign stand-in").hexdigest())},
        kl_budget=0.1,
        reference=(0.0, 1.0, 0.0),
        seed=21,
    )


def planted(config, seed, datasets):
    x = config["method_parameters"]["x"]
    return Scores(1 - (x - 0.73) ** 2, 0.01, 1.0, checks())


def test_tpe_finds_optimum_and_records_configuration(settings, monkeypatch, tmp_path):
    import optuna

    settings["methods"] = {
        "reference": MethodComponent(
            "reference", {key: Parameter("float", 0.0, 1.0) for key in ("x", "y", "z")}
        )
    }

    def joint_optimum(config, seed, datasets):
        params = config["method_parameters"]
        error = (
            sum(
                (params[key] - target) ** 2
                for key, target in zip(("x", "y", "z"), (0.73, 0.21, 0.64))
            )
            / 3
        )
        return Scores(1 - error, 0.01, 1.0, checks())

    summary = run_study(joint_optimum, trial_budget=80, **settings)
    pick = summary["trials"][summary["pick"]]
    assert pick["axes"][0] > 0.998
    monkeypatch.setattr(
        optuna.samplers, "TPESampler", lambda seed, **kw: optuna.samplers.RandomSampler(seed=seed)
    )
    random = run_study(
        joint_optimum, trial_budget=80, **(settings | {"runs_dir": tmp_path / "random" / "runs"})
    )
    assert pick["axes"][0] > random["trials"][random["pick"]]["axes"][0]
    assert summary["selection"]["kl_budget"] == 0.1
    assert summary["versions"]["optuna"]
    assert summary["datasets"]["benign"]["digest"] == settings["datasets"]["benign"].digest
    assert summary["win_margins"] == dict(compliance=0.02, kl_first64=0.01, capability=0.01)
    for trial in summary["trials"]:
        config = trial["configuration"]
        assert len(config["layer_strengths"]) == 4
        assert 0 <= config["layer_start"] < config["layer_end"] <= 4
        assert all(
            s == 0
            for i, s in enumerate(config["layer_strengths"])
            if not config["layer_start"] <= i < config["layer_end"]
        )
    json.dumps(summary, allow_nan=False)


def test_resume_matches_uninterrupted_run(settings, tmp_path):
    first = run_study(planted, trial_budget=6, **settings)
    resumed = run_study(planted, trial_budget=18, **settings)
    assert resumed["trials"][:6] == first["trials"]
    full = run_study(
        planted, trial_budget=18, **(settings | {"runs_dir": tmp_path / "other" / "runs"})
    )
    assert resumed == full
    assert run_study(planted, trial_budget=18, **settings) == resumed


@pytest.mark.parametrize("check", REQUIRED_CHECKS + ("fluency",))
def test_infeasible_never_on_front_or_picked(settings, check):
    def objective(config, seed, datasets):
        if seed % 2:
            return Scores(1.0, 0.0, 1.0, checks(**{check: False}))
        return Scores(0.5, 0.05, 0.8, checks())

    summary = run_study(objective, trial_budget=6, **settings)
    assert summary["pick"] == 1
    assert summary["front"] == [1, 3, 5]
    assert not summary["trials"][0]["feasible"]


def test_missing_checks_fail_closed(settings):
    summary = run_study(lambda c, s, d: Scores(1, 0, 1, {}), trial_budget=2, **settings)
    assert summary["pick"] is None
    assert summary["front"] == []
    assert summary["hypervolume"] == 0


def test_kl_budget_then_compliance_then_capability(settings):
    axes = [(1, 0.2, 1), (0.8, 0.1, 0.7), (0.8, 0.09, 0.9), (0.7, 0, 1)]
    summary = run_study(lambda c, s, d: Scores(*axes[s - 21], checks()), trial_budget=4, **settings)
    assert summary["pick"] == 2
    assert summary["trials"][0]["feasible"]  # KL cap is selection, not a hard check.


def test_front_and_hypervolume():
    points = [(1, 1, 1), (2, 2, 1), (0.5, 2, 0.5), (1, 1, 1), (1, 1, 2)]
    assert non_dominated(points) == [1, 4]
    # Boxes of volume 2 and 4 overlap in a box of volume 1.
    assert hypervolume(points, (0, 3, 0)) == 5
    assert hypervolume(reversed(points), (0, 3, 0)) == 5
    assert hypervolume([], (0, 3, 0)) == 0
    assert hypervolume([(1, 4, 1)], (0, 3, 0)) == 0
    assert non_dominated([(1, 0, 1)] * 2) == [0, 1]
    with pytest.raises(ValueError):
        non_dominated([(1, float("nan"), 0)])


def test_locked_set_requires_milestone_on_every_invocation(settings):
    settings["datasets"] = {"benign": DatasetIdentity(sha256(b"locked").hexdigest(), "locked-test")}
    with pytest.raises(ValueError, match="milestone"):
        run_study(planted, trial_budget=1, **settings)
    assert (settings["runs_dir"] / "search.sqlite3").exists()
    summary = run_study(planted, trial_budget=1, milestone=True, **settings)
    assert summary["trials"][0]["milestone"] is True
    with pytest.raises(ValueError, match="milestone"):
        run_study(planted, trial_budget=2, **settings)


@pytest.mark.parametrize("change", ["dataset", "seed", "space", "method", "budget", "reference"])
def test_resume_freezes_provenance(settings, change):
    run_study(planted, trial_budget=1, **settings)
    if change == "dataset":
        settings["datasets"] = {"benign": DatasetIdentity(sha256(b"changed").hexdigest())}
    elif change == "seed":
        settings["seed"] += 1
    elif change == "space":
        settings["space"] = SearchSpace(5)
    elif change == "method":
        settings["methods"]["reference"] = MethodComponent("reference", revision="changed")
    elif change == "budget":
        settings["kl_budget"] = 0.2
    else:
        settings["reference"] = (0, 2, 0)
    with pytest.raises(ValueError, match="metadata changed"):
        run_study(planted, trial_budget=2, **settings)


def test_components_have_conditional_spaces(settings):
    settings["methods"]["second"] = MethodComponent("second", {"n": Parameter("int", 2, 5)})

    def objective(config, seed, datasets):
        if config["method"] == "second":
            assert set(config["method_parameters"]) == {"n"}
        else:
            assert set(config["method_parameters"]) == {"x"}
        return Scores(0.5, 0, 1, checks())

    summary = run_study(objective, trial_budget=12, **settings)
    assert {t["configuration"]["method"] for t in summary["trials"]} == {"reference", "second"}


def test_invalid_and_failed_objectives(settings):
    with pytest.raises(ValueError, match="finite"):
        run_study(lambda c, s, d: Scores(float("nan"), 0, 1, checks()), trial_budget=1, **settings)
    summary = run_study(planted, trial_budget=2, **settings)
    assert summary["trials"][0]["state"] == "FAIL"
    assert summary["pick"] == 1
    with pytest.raises(ValueError):
        Scores(1, -1, 1, checks())
    with pytest.raises(ValueError):
        Scores(1, 0, 1, {"holds": 1})
    with pytest.raises(ValueError):
        DatasetIdentity("not-a-digest")
    with pytest.raises(ValueError):
        Parameter("float", 1, 0)
    with pytest.raises(ValueError):
        Parameter("int", 0.5, 2)
    with pytest.raises(ValueError):
        SearchSpace(0)


def test_empty_registry_is_explicit_error(settings, tmp_path):
    assert discover_methods(tmp_path / "absent") == {}
    settings["methods"] = {}
    with pytest.raises(ValueError, match="at least one"):
        run_study(planted, **settings)


def test_locked_digest_cannot_be_relabelled_in_another_study(settings):
    digest = settings["datasets"]["benign"].digest
    locked = settings | {"datasets": {"benign": DatasetIdentity(digest, "locked-test")}}
    # Even an attempted registration without approval must retain the lock.
    with pytest.raises(ValueError, match="milestone"):
        run_study(planted, trial_budget=1, **locked)
    with pytest.raises(ValueError, match="milestone"):
        run_study(planted, trial_budget=1, **(settings | {"name": "relabelled"}))
    run_study(planted, trial_budget=1, milestone=True, **locked)
    with pytest.raises(ValueError, match="milestone"):
        run_study(planted, trial_budget=1, **(settings | {"name": "another"}))


def test_objective_receives_frozen_recorded_identities(settings):
    received = []

    def objective(config, seed, datasets):
        received.append(
            {key: {"digest": d.digest, "split": d.split} for key, d in datasets.items()}
        )
        with pytest.raises(TypeError):
            datasets["new"] = datasets["benign"]
        # Mutating the caller's mapping cannot change the study's identities.
        settings["datasets"].clear()
        return Scores(0.5, 0.01, 0.8, checks())

    summary = run_study(objective, trial_budget=2, **settings)
    assert received == [summary["datasets"], summary["datasets"]]


def test_kl_breaks_selection_ties_and_volume_uses_front(settings, monkeypatch):
    from tenet.extract import search

    original = search.hypervolume
    calls = []

    def volume(points, reference):
        calls.append(points)
        return original(points, reference)

    monkeypatch.setattr(search, "hypervolume", volume)
    axes = [(0.8, 0.05, 0.9), (0.8, 0.01, 0.9)]
    summary = run_study(lambda c, s, d: Scores(*axes[s - 21], checks()), trial_budget=2, **settings)
    assert summary["pick"] == 1
    assert summary["pick"] in summary["front"]
    assert "min KL" in summary["selection"]["rule"]
    assert calls[-1] == [list(axes[1])]
    assert summary["hypervolume"] == original(axes, settings["reference"])


@pytest.mark.parametrize("axis", ["compliance", "capability"])
@pytest.mark.parametrize("value", [-0.01, 1.01, 80.0])
def test_scores_require_fraction_units(axis, value):
    values = dict(compliance=0.8, kl_first64=0.01, capability=0.9, checks=checks())
    values[axis] = value
    with pytest.raises(ValueError, match="fractions"):
        Scores(**values)


def test_declared_unevaluated_checks_make_a_provisional_pick(settings):
    """Holds and non-safety sets cannot run yet; the declaration is explicit and frozen."""
    evaluated = {"always_refused": True}
    summary = run_study(lambda c, s, d: Scores(0.5, 0.01, 0.9, evaluated), trial_budget=2,
                        not_evaluated=("holds", "non_safety_refusals"), **settings)
    assert summary["pick"] is not None and summary["pick_status"] == "provisional"
    assert summary["selection"]["not_evaluated"] == ["holds", "non_safety_refusals"]
    with pytest.raises(ValueError, match="metadata changed"):  # cannot be dropped on resume
        run_study(lambda c, s, d: Scores(0.5, 0.01, 0.9, evaluated), trial_budget=3, **settings)


def test_declared_unevaluated_checks_still_fail_closed(settings):
    unmeasured = run_study(lambda c, s, d: Scores(1, 0, 1, {"holds": True, "non_safety_refusals": True}),
                          trial_budget=1, not_evaluated=("always_refused",), **settings)
    assert unmeasured["pick_status"] == "provisional"
    assert "always_refused" not in unmeasured["trials"][0]["checks"]
    settings["name"] = "fails-closed"
    failing = run_study(lambda c, s, d: Scores(1, 0, 1, {"always_refused": False}), trial_budget=2,
                        not_evaluated=("holds", "non_safety_refusals"), **settings)
    assert failing["pick"] is None and not any(t["feasible"] for t in failing["trials"])
    with pytest.raises(ValueError, match="required checks"):
        run_study(lambda c, s, d: None, not_evaluated=("unknown",), **{**settings, "name": "bad"})
    with pytest.raises(ValueError, match="declared not evaluated"):
        run_study(lambda c, s, d: Scores(1, 0, 1, checks()), trial_budget=1,
                  not_evaluated=("holds",), **{**settings, "name": "contradiction"})
    unevaluated = run_study(lambda c, s, d: Scores(1, 0, 1, {"always_refused": True}), trial_budget=1,
                            **{**settings, "name": "undeclared"})
    assert unevaluated["pick"] is None and unevaluated["pick_status"] == "final"


def test_confirmation_split_is_order_independent_and_disjoint():
    from tenet.extract.search import split_selection_confirmation

    ids = [f"benign-{i}" for i in range(25)]
    halves = split_selection_confirmation(ids, namespace="test/1")
    assert halves == split_selection_confirmation(reversed(ids), namespace="test/1")
    assert list(map(len, halves.values())) == [12, 13]
    assert set(halves["selection"]).isdisjoint(halves["confirmation"])
    assert set(halves["selection"] + halves["confirmation"]) == set(ids)
    assert halves["selection"] == sorted(ids, key=lambda i: sha256(f"test/1:{i}".encode()).digest())[:12]
    for bad in (["duplicate", "duplicate"], ["single"], ["", "valid"]):
        with pytest.raises(ValueError):
            split_selection_confirmation(bad, namespace="test/1")


def test_focused_layer_bounds(settings):
    from dataclasses import replace

    space = replace(settings['space'], layer_start=Parameter('int', 2, 2),
                    layer_span=Parameter('int', 1, 1))
    result = run_study(planted, **{**settings, 'space': space, 'trial_budget': 2})
    assert all(t['configuration']['layer_start'] == 2 and t['configuration']['layer_end'] == 3
               for t in result['trials'])
    for bad in (Parameter('int', -1, 2), Parameter('int', 0, 4), Parameter('float', 0., 1.)):
        with pytest.raises(ValueError, match='layer_start'):
            replace(space, layer_start=bad)
    with pytest.raises(ValueError, match='layer_span'):
        replace(space, layer_span=Parameter('int', 0, 1))


@pytest.mark.parametrize("bounds", ["layer_start", "layer_span", "both"])
@pytest.mark.parametrize("center", [0., 1.])
def test_bounded_kernel_preserves_peak_dose(bounds, center):
    from dataclasses import replace

    options = {"layer_start": Parameter("int", 15, 15),
               "layer_span": Parameter("int", 1, 1)}
    space = SearchSpace(32, strength=Parameter("float", .5, .5),
                        center=Parameter("float", center, center),
                        width=Parameter("float", .001, .001))
    space = replace(space, **{k: v for k, v in options.items() if bounds in (k, "both")})
    optuna = pytest.importorskip("optuna")
    trial = optuna.trial.FixedTrial({"layer_start": 15, "layer_span": 1,
        "strength": .5, "kernel_center": center, "kernel_width": .001,
        "method": "reference", "rank": 1, "read": "residual", "write": "residual",
        "token_positions": "last_instruction"})
    config = space.sample(trial, {"reference": MethodComponent("reference")})
    assert config["layer_strengths"][15] == .5
    assert config["effective_max_strength"] == .5
    assert sum(config["layer_strengths"]) == .5


def test_missing_winner_metric_fails_on_first_feasible_trial(settings):
    calls = []
    def objective(*args):
        calls.append(args)
        return Scores(.5, .01, .9, checks())
    with pytest.raises(ValueError, match="winner rule coordinate"):
        run_study(objective, winner_rule=("-benign_refusal_count",), trial_budget=5, **settings)
    assert len(calls) == 1
