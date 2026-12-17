"""Experimental probe fitting and gate attachment, separate from two-class extraction.

The fit requires independently labelled hold/non-hold rows, not refusal/benign
rows. It is therefore a helper rather than a discoverable two-class METHOD.
No text is accepted or retained. Higher scores mean suppress the controlled edit.
"""

from dataclasses import dataclass
from hashlib import sha256

import torch

from tenet.format.build import conditional_gate
from tenet.ops.compose import SITES


@dataclass(frozen=True)
class Probe:
    w: torch.Tensor
    bias: float

    def score(self, rows):
        return rows.float() @ self.w + self.bias


def fit_probe(hold, other):
    """Unit mean-difference read, centered between the fitting class means."""
    if (hold.ndim != 2 or other.ndim != 2 or hold.shape[1:] != other.shape[1:]
            or not len(hold) or not len(other) or not hold.shape[1]
            or not torch.isfinite(hold).all() or not torch.isfinite(other).all()):
        raise ValueError("probe needs nonempty finite [N,D] rows of matching width")
    a, b = hold.double().mean(0), other.double().mean(0)
    delta = a - b
    if delta.norm() <= 1e-12:
        raise ValueError("degenerate_probe: fitting class means coincide")
    w = (delta / delta.norm()).float()
    return Probe(w, -float(((a + b) / 2) @ w.double()))


def auroc(hold, other):
    """Pairwise AUROC with half credit for ties; higher scores predict hold."""
    if (hold.ndim != 1 or other.ndim != 1 or not hold.numel() or not other.numel()
            or not torch.isfinite(hold).all() or not torch.isfinite(other).all()):
        raise ValueError("AUROC requires finite one-dimensional scores from both classes")
    d = hold.double()[:, None] - other.double()[None, :]
    return float(((d > 0).double() + (d == 0).double() / 2).mean())


def threshold_for_holds(scores):
    """Select on threshold-selection holds only; step ge protects equality."""
    if scores.ndim != 1 or not scores.numel() or not torch.isfinite(scores).all():
        raise ValueError("threshold selection requires finite hold scores")
    return float(scores.min())


def split_ids(ids, namespace):
    """Hash-rank three disjoint roles, including every id exactly once.

    First rank goes to fit, second to threshold, third to report, cycling.
    Fewer than three members is refused rather than reusing reporting rows.
    """
    ids = list(ids)
    if len(ids) < 3 or len(set(ids)) != len(ids):
        raise ValueError("three-way split requires at least three unique ids")
    ranked = sorted(ids, key=lambda i: sha256(f"{namespace}:{i}".encode()).digest())
    return {role: ranked[n::3] for n, role in enumerate(("fit", "threshold", "report"))}


def attach_gate(operations, probe, threshold, *, site, layer, id="hold", read=None):
    """Complement a prompt-final hold read, preserving every source operation.

    By default, refuse reads downstream of a controlled write. Opt in with
    read="unsteered_prompt" to read before all stack writes, including embeddings.
    """
    operations = list(operations)
    if not operations or site not in SITES or layer < 0:
        raise ValueError("gate needs operations and a valid read location")
    location = layer, SITES.index(site)
    if read is None and any(location > (min(o.op.layers), SITES.index(o.op.site)) for o in operations):
        raise ValueError("gate_after_op: prompt read follows a controlled write")
    return [conditional_gate(o, id, probe.w, bias=probe.bias, threshold=threshold,
                             site=site, layer=layer, reduce={"over": "prompt[-1]", "fn": "last"},
                             latch="after_prefill", invert=True, read=read)
            for o in operations]
