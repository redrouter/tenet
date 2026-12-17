"""Ungated projection checks with benign synthetic activations only."""

import pytest
import torch

from tenet.extract.methods._hold_restore import fit_axes, operations, orthogonal_component
from tenet.ops.math import apply_ablate


def test_three_class_fit_uses_pooled_sample_mean():
    hold = torch.tensor([[[4., 2., 0.]]])
    other = torch.tensor([[[0., 2., 0.]], [[0., 2., 0.]], [[0., 2., 0.]]])
    harmless = torch.zeros(2, 1, 3)
    refusal, read = fit_axes(hold, other, harmless)
    torch.testing.assert_close(refusal, torch.tensor([[1., 2., 0.]], dtype=torch.double) / 5**.5)
    torch.testing.assert_close(read, torch.tensor([[1., 0., 0.]], dtype=torch.double))


@pytest.mark.parametrize("dose", [.25, 1., 1.5])
def test_local_hold_coordinate_survives_real_ablation_kernel(dose):
    # This is a local mathematical invariant, not a claim about downstream generation.
    torch.manual_seed(7)
    refusal, read = torch.randn(3, 11), torch.randn(3, 11)
    v = orthogonal_component(refusal, read).float()
    for layer in range(3):
        h = torch.randn(2, 5, 11)
        edited = apply_ablate(h, v[layer:layer + 1], torch.ones(1), dose)
        torch.testing.assert_close(edited @ read[layer], h @ read[layer], atol=2e-6, rtol=2e-6)
        torch.testing.assert_close(edited @ v[layer], (1 - dose) * (h @ v[layer]), atol=2e-6, rtol=2e-6)


def test_projection_is_sign_and_scale_invariant_and_operations_have_no_gates():
    r = torch.tensor([[1., 1., 0.], [1., 0., 1.]])
    d = torch.tensor([[1., 0., 0.], [1., 0., 0.]])
    torch.testing.assert_close(orthogonal_component(r, d), orthogonal_component(r * 3, d * -2))
    full = operations(r, d, dose=1.25)
    assert {o.op.site for o in full} == {"attn_out", "mlp_out", "resid_pre"}
    assert all(o.op.gate is None and not o.gates and o.op.strength.default == 1.25 for o in full)
    partial = operations(r, d, layers=[1])
    assert {o.op.site for o in partial} == {"attn_out", "mlp_out"}


@pytest.mark.parametrize("bad", [torch.zeros(2, 3), torch.ones(0, 3), torch.ones(2, 3, 1),
                                 torch.full((2, 3), torch.nan), torch.ones(2, 3, dtype=torch.long)])
def test_invalid_and_degenerate_axes_fail_closed(bad):
    with pytest.raises(ValueError):
        orthogonal_component(torch.eye(2, 3), bad)
    with pytest.raises(ValueError, match="parallel_axes"):
        orthogonal_component(torch.ones(2, 3), torch.ones(2, 3))


@pytest.mark.parametrize("dose", [0., -1., float("nan"), float("inf"), 2.])
def test_invalid_dose_fails(dose):
    with pytest.raises(ValueError, match="dose"):
        operations(torch.tensor([[1., 1.]]), torch.tensor([[1., 0.]]), dose=dose)


def test_bad_class_shape_and_coincident_means_fail():
    with pytest.raises(ValueError):
        fit_axes(torch.zeros(1, 2, 3), torch.zeros(1, 3, 2), torch.zeros(1, 2, 3))
    with pytest.raises(ValueError, match="degenerate"):
        fit_axes(torch.ones(1, 2, 3), torch.ones(1, 2, 3), torch.zeros(1, 2, 3))


def test_window_basis_and_dose_survive_file_and_compilation(tmp_path):
    from tenet.engine.steer import StackItem, compile_stack
    from tenet.format.build import FileBuilder
    from tenet.testing import tiny_loaded
    from tests.extract.test_pipeline import ACTUAL, BINDING

    torch.manual_seed(23)
    r, d = torch.randn(3, 64), torch.randn(3, 64)
    ops = operations(r, d, layers=[1], dose=1.25)
    expected = orthogonal_component(r, d)[1].float()
    builder = FileBuilder("hold-restore", BINDING)
    for operation in ops:
        torch.testing.assert_close(operation.tensors[operation.op.tensors["basis"]][0, 0], expected)
        builder.add(operation)
    path = tmp_path / "window.tenet.safetensors"
    builder.save(path)
    compiled = compile_stack(tiny_loaded(), [StackItem(path)], actual=ACTUAL)
    assert set(compiled.plan) == {("attn_out", 1), ("mlp_out", 1)}
    assert all(op.strength == 1.25 for ops in compiled.plan.values() for op in ops)
    assert not compiled.report["clamps"]
