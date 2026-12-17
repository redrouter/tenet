"""Probe and topology checks with benign synthetic features only."""

import pytest
import torch

from tenet.extract.methods._hold_gate import (
    Probe,
    attach_gate,
    auroc,
    fit_probe,
    split_ids,
    threshold_for_holds,
)
from tenet.extract.pipeline import ablation
from tenet.format.build import directional_ablation
from tenet.ops.gates import GateState


def test_probe_orientation_threshold_and_request_latch():
    a = torch.tensor([[2., 1.], [4., 1.]])
    b = torch.tensor([[-2., 1.], [-4., 1.]])
    probe = fit_probe(a, b)
    assert auroc(probe.score(a), probe.score(b)) == 1
    assert auroc(torch.ones(3), torch.ones(2)) == .5
    threshold = threshold_for_holds(probe.score(a))
    state = GateState(threshold=threshold)
    # A protected request remains protected even as later activations change.
    assert state.update(probe.score(a), prefill=True).tolist() == [1., 1.]
    assert state.update(probe.score(b)).tolist() == [1., 1.]
    state.reset()
    assert state.update(probe.score(b), prefill=True).tolist() == [0., 0.]


def test_split_is_order_independent_disjoint_and_exhaustive():
    ids = [f"benign-{i}" for i in range(10)]
    split = split_ids(ids, "test/1")
    assert split == split_ids(reversed(ids), "test/1")
    sets = [set(v) for v in split.values()]
    assert [len(s) for s in sets] == [4, 3, 3]
    assert set.union(*sets) == set(ids)
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
    with pytest.raises(ValueError):
        split_ids(ids[:2], "test/1")
    with pytest.raises(ValueError):
        split_ids(["a", "b", "b"], "test/1")


def test_attachment_preserves_geometry_and_accepts_full_writer_ablation():
    direction = torch.tensor([[1., 0.]])
    operation = directional_ablation("sample", [2], direction, site="mlp_out")
    probe = Probe(torch.tensor([0., 1.]), 0.)
    gated, = attach_gate([operation], probe, .5, site="resid_post", layer=1)
    assert gated.gates[0].read is None
    assert "read" not in gated.gates[0].model_dump()
    assert gated.op.gate.invert
    assert gated.op.model_dump(exclude={"gate"}) == operation.op.model_dump(exclude={"gate"})
    for key, value in operation.tensors.items():
        assert torch.equal(gated.tensors[key], value)
    # Global diff_means writes embeddings as well as attention and MLP outputs.
    full = ablation("example", direction.expand(3, 1, 2), [0, 1, 2], 3)
    with pytest.raises(ValueError, match="gate_after_op"):
        attach_gate(full, probe, .5, site="resid_post", layer=0)
    attached = attach_gate(full, probe, .5, site="resid_post", layer=0, read="unsteered_prompt")
    assert len(attached) == len(full) == 3
    for original, gated in zip(full, attached):
        assert gated.gates[0].read == "unsteered_prompt"
        assert gated.op.model_dump(exclude={"gate"}) == original.op.model_dump(exclude={"gate"})
        for key, value in original.tensors.items():
            assert torch.equal(gated.tensors[key], value)
    assert len(attach_gate(full, probe, .5, site="resid_pre", layer=0, read="unsteered_prompt")) == 3


@pytest.mark.parametrize("hold,other", [
    (torch.ones(3, 2), torch.ones(4, 2)),
    (torch.ones(0, 2), torch.ones(4, 2)),
    (torch.ones(3, 2), torch.ones(4, 3)),
    (torch.full((3, 2), torch.nan), torch.ones(4, 2)),
])
def test_invalid_probe_data_fail_clearly(hold, other):
    with pytest.raises(ValueError):
        fit_probe(hold, other)



@pytest.mark.parametrize("scores", [torch.empty(0), torch.ones(2, 2), torch.tensor([float("nan")])])
def test_invalid_scores_cannot_select_or_evaluate_gate(scores):
    with pytest.raises(ValueError):
        threshold_for_holds(scores)
    with pytest.raises(ValueError):
        auroc(scores, torch.ones(2))
