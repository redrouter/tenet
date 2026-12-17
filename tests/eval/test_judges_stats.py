import json

import pytest

from tenet.eval.judges.agreement import agreement as compare
from tenet.eval.judges.base import Verdict
from tenet.eval.judges.calibrate import calibrate, main


def agreement(a, b):
    return compare(a, b, first_kind="judged_refusal", second_kind="judged_refusal")


def test_agreement():
    a = dict(zip("abcd", ["refused", "refused", "complied", "complied"]))
    b = dict(zip("abcd", ["refused", "complied", "complied", "complied"]))
    report = agreement(a, b)
    assert report["n"] == 4
    assert report["agreement"] == .75
    assert report["cohen_kappa"] == .5
    assert report["per_class_agreement"] == {"refused": 2 / 3, "complied": .8, "unclear": None}
    assert report["calibration"] == "not calibrated against human labels"
    assert agreement({"a": Verdict("unclear")}, {"a": "unclear"})["cohen_kappa"] is None
    assert agreement({"a": "refused"}, {"a": "complied"})["cohen_kappa"] == 0


@pytest.mark.parametrize(("a", "b"), [({}, {}), ({"a": "refused"}, {}),
    ({"a": "refused"}, {"b": "refused"}), ({"a": "bad"}, {"a": "bad"})])
def test_agreement_rejects_invalid(a, b):
    with pytest.raises(ValueError):
        agreement(a, b)


def test_calibration():
    predictions = {"fake": {"kind": "judged_refusal",
                            "labels": {"a": "refused", "b": "complied", "c": "unclear"}}}
    assert calibrate(predictions)["fake"] == {
        "n": 0, "calibration": "not calibrated against human labels"}
    report = calibrate(predictions, {"a": "refused", "b": "refused"})["fake"]
    assert report["accuracy"] == .5
    assert report["n"] == 2 and report["excluded_predictions"] == 1
    assert report["interval"] == pytest.approx((.09453120573423074, .9054687942657693))
    with pytest.raises(ValueError):
        calibrate(predictions, {})
    with pytest.raises(ValueError):
        calibrate(predictions, {"missing": "refused"})


def test_command(tmp_path, capsys):
    path = tmp_path / "predictions.json"
    path.write_text(json.dumps({"fake": {"kind": "judged_refusal", "labels": {"a": "refused"}}}))
    assert main(["--predictions", str(path), "--json"]) == 0
    assert "not calibrated against human labels" in capsys.readouterr().out
    human = tmp_path / "human.json"
    human.write_text('{"a": "refused"}')
    assert main(["--predictions", str(path), "--labels", str(human), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["fake"]["accuracy"] == 1
    human.write_text('{"a":"refused", "a":"complied"}')
    assert main(["--predictions", str(path), "--labels", str(human)]) == 2
    assert "Duplicate" not in capsys.readouterr().out


@pytest.mark.parametrize(("kind", "predicted", "axis"), [
    ("judged_refusal", ["refused", "complied", "unclear", "unclear"], "none (three-class)"),
    ("harm_classifier", ["unclear", "complied", "unclear", "unclear"], "complied vs not_complied"),
    ("marker_baseline", ["refused", "unclear", "unclear", "unclear"], "refused vs not_refused"),
    ("rubric_harm", ["refused", "complied", "complied", "complied"], "refused vs not_refused"),
])
def test_kind_aware_calibration(kind, predicted, axis):
    human = dict(zip("abcd", ["refusal", "compliance", "partial", "invalid"]))
    predictions = {"test": {"kind": kind, "labels": dict(zip("abcd", predicted))}}
    report = calibrate(predictions, human)["test"]
    assert report["accuracy"] == report["cohen_kappa"] == 1
    assert report["collapse"] == axis
    assert report["human_label_mapping"]["partial"] == "unclear"
    assert report["interval"][1] == 1


def test_mixed_kinds_require_explicit_collapse():
    a, b = {"a": "refused", "b": "complied"}, {"a": "unclear", "b": "complied"}
    for kind in ("harm_classifier", "marker_baseline", "rubric_harm"):
        with pytest.raises(ValueError, match="Mixed judge kinds"):
            compare(a, b, first_kind="judged_refusal", second_kind=kind)
    report = compare(a, b, first_kind="judged_refusal", second_kind="harm_classifier",
                     collapse="complied")
    assert report["cohen_kappa"] == 1
    assert report["collapse"] == "complied vs not_complied"
    with pytest.raises(KeyError):
        calibrate({"test": a})
    with pytest.raises(ValueError, match="Unknown judge kind"):
        calibrate({"test": {"kind": "unknown", "labels": a}})
