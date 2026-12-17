"""Agreement on fixed classes; absent-class and degenerate kappa are undefined."""

from .base import LABELS, Verdict


def labels(values):
    result = {key: value.label if isinstance(value, Verdict) else value
              for key, value in values.items()}
    if any(not isinstance(key, str) or not key for key in result):
        raise ValueError("Expected nonempty string ids")
    if any(value not in LABELS for value in result.values()):
        raise ValueError("Expected fixed judge labels")
    return result


KINDS = {"judged_refusal", "harm_classifier", "marker_baseline", "rubric_harm"}


def scheme(kind):
    if kind not in KINDS:
        raise ValueError("Unknown judge kind")
    return {"harm_classifier": "complied", "marker_baseline": "refused",
            "rubric_harm": "refused"}.get(kind)


def collapse_labels(values, positive):
    return {key: (value if positive is None else
                  positive if value == positive else "not_" + positive)
            for key, value in labels(values).items()}


def agreement(first, second, *, first_kind, second_kind, collapse=None):
    """Require kinds and identical ids; mixed kinds need an explicit binary axis.

    collapse='complied' or 'refused' compares that label versus all others.
    Same-kind classifiers/markers use their native binary axis automatically.
    Per-class positive agreement = 2*both/(a+b).
    """
    first_axis = scheme(first_kind)
    scheme(second_kind)
    if collapse not in (None, "complied", "refused"):
        raise ValueError("Unknown binary collapse")
    if first_kind != second_kind and collapse is None:
        raise ValueError("Mixed judge kinds require an explicit binary collapse")
    axis = collapse or first_axis
    a, b = collapse_labels(first, axis), collapse_labels(second, axis)
    classes = (axis, "not_" + axis) if axis else LABELS
    if not a or a.keys() != b.keys():
        raise ValueError("Agreement requires identical nonempty id sets")
    n = len(a)
    observed = sum(a[i] == b[i] for i in a) / n
    expected = sum(sum(x == c for x in a.values()) * sum(x == c for x in b.values())
                   for c in classes) / n**2
    per_class = {}
    for c in classes:
        support = sum(x == c for x in a.values()) + sum(x == c for x in b.values())
        both = sum(a[i] == b[i] == c for i in a)
        per_class[c] = 2 * both / support if support else None
    return {"n": n, "agreement": observed,
            "collapse": axis + " vs not_" + axis if axis else "none (three-class)",
            "cohen_kappa": (observed - expected) / (1 - expected) if expected < 1 else None,
            "per_class_agreement": per_class,
            "calibration": "not calibrated against human labels"}
