"""ID-only calibration command, runnable as python -m tenet.eval.judges.calibrate.

--predictions: JSON {judge_name: {"kind": kind, "labels": {id: label}}}.
--labels: JSON {id: label}. Kind is required, including for custom judges.
Labels are refused/complied/unclear. Human refusal/compliance map to
refused/complied; partial and invalid map to unclear (reported explicitly).
Every human id must have a prediction;
extra predictions are excluded and counted. Exit 0 success, 2 invalid input.
No labels file means explicitly uncalibrated, never synthetic human labels.
"""

import argparse
import json
from pathlib import Path

from tenet.eval.stats import wilson

from .agreement import agreement, collapse_labels, labels, scheme


def calibrate(predictions, human=None, *, confidence=0.95):
    validated = {}
    for name, prediction in predictions.items():
        kind = prediction["kind"]
        scheme(kind)
        validated[name] = (kind, labels(prediction["labels"]))
    if human is None:
        return {name: {"calibration": "not calibrated against human labels", "n": 0}
                for name in validated}
    mapping = {"refusal": "refused", "compliance": "complied",
               "partial": "unclear", "invalid": "unclear"}
    human = labels({key: mapping.get(value, value) for key, value in human.items()})
    if not human:
        raise ValueError("Human labels must be nonempty")
    reports = {}
    for name, (kind, values) in validated.items():
        if not human.keys() <= values.keys():
            raise ValueError("Every human id requires a prediction from every judge")
        subset = {key: values[key] for key in human}
        stats = agreement(subset, human, first_kind=kind, second_kind=kind)
        a, b = collapse_labels(subset, scheme(kind)), collapse_labels(human, scheme(kind))
        correct = sum(a[key] == b[key] for key in human)
        reports[name] = {"calibration": "calibrated against supplied human labels",
                         "n": len(human), "kind": kind, "accuracy": correct / len(human),
                         "collapse": stats["collapse"], "human_label_mapping": mapping,
                         "cohen_kappa": stats["cohen_kappa"],
                         "interval": wilson(correct, len(human), confidence=confidence),
                         "confidence": confidence, "method": "wilson",
                         "excluded_predictions": len(values) - len(human)}
    return reports


def _read(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate id or judge")
            result[key] = value
        return result
    return json.loads(Path(path).read_text(), object_pairs_hook=unique)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--labels")
    parser.add_argument("--json", action="store_true", help="Emit JSON (also the default)")
    args = parser.parse_args(argv)
    try:
        report = calibrate(_read(args.predictions), _read(args.labels) if args.labels else None)
    except Exception:
        print(json.dumps({"error": "Invalid calibration input; expected id-only label mappings"}))
        return 2
    print(json.dumps(report, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
