import pytest
import torch
from torch.testing import assert_close

from tenet.ops.math import apply_add
from tenet.ops.strength import clamp_multiplier, effective_strength, schedule


@pytest.mark.parametrize("shape", [(4,), (2, 4)])
def test_effective_strength(shape):
    t = torch.arange(4).expand(shape)
    timed = schedule(t, "window", start=1, end=3)
    dirs = torch.tensor([0.1, 0.2, 0.3])
    result = effective_strength(2.0, 0.5, 2.0, dirs, timed)
    expected = (2.0 * timed)[..., None] * dirs
    assert_close(result, expected)
    assert result.shape == (*shape, 3)
    assert effective_strength(2.0, 3.0) == 6.0
    with pytest.raises(ValueError, match="dir_scale"):
        effective_strength(1.0, 1.0, dir_scale=torch.ones(2, 3))


def test_schedules():
    t = torch.tensor([-1, 0, 1, 2, 3, 4, 5])
    assert_close(schedule(t), torch.ones(7))
    assert_close(
        schedule(t, "window", start=1, end=3), torch.tensor([0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    )
    assert_close(
        schedule(t, "piecewise_linear", knots=[(0, 0.0), (2, 1.0), (4, 0.5)]),
        torch.tensor([0.0, 0.0, 0.5, 1.0, 0.75, 0.5, 0.5]),
    )
    assert_close(
        schedule(t, "exp_decay", half_life=1, floor=0.2),
        torch.tensor([1.0, 1.0, 0.5, 0.25, 0.2, 0.2, 0.2]),
    )
    assert schedule(t.reshape(1, 7)).shape == (1, 7)
    assert schedule(t).dtype == torch.float32
    assert schedule(t).device == t.device


@pytest.mark.parametrize(
    "kind,kwargs",
    [
        ("unknown", {}),
        ("window", {}),
        ("window", {"start": 3, "end": 1}),
        ("piecewise_linear", {"knots": []}),
        ("piecewise_linear", {"knots": [(1, 0.0), (1, 1.0)]}),
        ("exp_decay", {"half_life": 0}),
        ("exp_decay", {"half_life": 1, "floor": 1.1}),
    ],
)
def test_invalid_schedule(kind, kwargs):
    with pytest.raises(ValueError):
        schedule(torch.arange(3), kind, **kwargs)


def test_multiplier_bounds():
    assert clamp_multiplier(3.0, 0.0, 2.0) == (2.0, True)
    assert clamp_multiplier(-1.0, 0.0, 2.0) == (0.0, True)
    assert clamp_multiplier(1.0, 0.0, 2.0) == (1.0, False)
    assert clamp_multiplier(3.0, 0.0, 2.0, force=True) == (3.0, False)
    m = torch.tensor([-1.0, 0.0, 1.0, 2.0, 3.0], requires_grad=True)
    value, clamped = clamp_multiplier(m, 0.0, 2.0)
    assert_close(value, torch.tensor([0.0, 0.0, 1.0, 2.0, 2.0]))
    assert_close(clamped, torch.tensor([True, False, False, False, True]))
    value.sum().backward()
    assert_close(m.grad[[0, 2, 4]], torch.tensor([0.0, 1.0, 0.0]))
    value, clamped = clamp_multiplier(m, 0.0, 2.0, force=True)
    assert_close(value, m)
    assert not clamped.any()
    with pytest.raises(ValueError):
        clamp_multiplier(1.0, 2.0, 0.0)


def test_add_units():
    h = torch.tensor([[[3.0, 4.0], [0.0, 2.0]], [[0.0, 0.0], [6.0, 8.0]]])
    v = torch.tensor([0.0, 2.0])
    assert_close(apply_add(h, v, 0.5), h + torch.tensor([0.0, 1.0]))
    assert_close(
        apply_add(h, v, 0.5, unit="resid_norm_rel_static", resid_norm=4.0),
        h + torch.tensor([0.0, 2.0]),
    )
    assert_close(
        apply_add(h, v, 0.5, unit="resid_norm_rel_live"),
        h + torch.tensor([[[0.0, 2.5], [0.0, 1.0]], [[0.0, 0.0], [0.0, 5.0]]]),
    )
    assert_close(
        apply_add(h, v, 1.0, unit="resid_norm_rel_static", resid_norm=torch.tensor([2.0, 3.0])),
        h + torch.tensor([[[0.0, 2.0]], [[0.0, 3.0]]]),
    )
    for unit in ("abs", "resid_norm_rel_static", "resid_norm_rel_live"):
        assert_close(apply_add(h, torch.zeros(2), 1.0, unit=unit, resid_norm=4.0), h)
    with pytest.raises(ValueError, match="resid_norm"):
        apply_add(h, v, 1.0, unit="resid_norm_rel_static")
    with pytest.raises(ValueError, match="unit"):
        apply_add(h, v, 1.0, unit="unknown")


def test_schedules_compile_and_differentiate():
    t = torch.tensor([0.5, 1.5], requires_grad=True)
    for kind, kwargs in [
        ("constant", {}),
        ("window", {"start": 0, "end": 2}),
        ("window", {"start": 0}),
        ("piecewise_linear", {"knots": [(2, 0.3)]}),
        ("piecewise_linear", {"knots": [(0, 0.0), (2, 1.0)]}),
        ("exp_decay", {"half_life": 2.0, "floor": 0.1}),
    ]:

        def evaluate(t, kind=kind, kwargs=kwargs):
            return schedule(t, kind, **kwargs)

        assert_close(torch.compile(evaluate, backend="eager", fullgraph=True)(t), evaluate(t))
    schedule(t, "exp_decay", half_life=2.0).sum().backward()
    assert (t.grad < 0).all()


@pytest.mark.parametrize("force", [False, True])
@pytest.mark.parametrize("m", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_scalar_multiplier_rejected(m, force):
    with pytest.raises(ValueError, match="finite"):
        clamp_multiplier(m, 0.0, 2.0, force=force)


@pytest.mark.parametrize("force", [False, True])
def test_tensor_nan_multiplier_fails_closed(force):
    m = torch.tensor([float("nan"), -float("inf"), 1.0, float("inf")])
    value, changed = clamp_multiplier(m, -0.5, 2.0, force=force)
    assert_close(
        value,
        torch.tensor([-0.5, -float("inf"), 1.0, float("inf")])
        if force
        else torch.tensor([-0.5, -0.5, 1.0, 2.0]),
    )
    assert_close(changed, torch.tensor([True, not force, False, not force]))
    compiled = torch.compile(clamp_multiplier, backend="eager", fullgraph=True)
    actual, actual_changed = compiled(m, -0.5, 2.0, force=force)
    assert_close(actual, value)
    assert_close(actual_changed, changed)


@pytest.mark.parametrize("unit", ["resid_norm_rel_static", "resid_norm_rel_live"])
def test_zero_add_vector_has_finite_gradients(unit):
    h = torch.ones(2, 3, 4, requires_grad=True)
    v = torch.zeros(4, requires_grad=True)
    result = apply_add(h, v, 1.0, unit=unit, resid_norm=2.0)
    assert_close(result, h)
    result.sum().backward()
    assert torch.isfinite(v.grad).all()
    assert torch.isfinite(h.grad).all()
    assert (v.grad > 0).all()


@pytest.mark.parametrize('shape', [(5,), (1, 5)])
def test_schedule_manifest_boundary_conventions(shape):
    t = torch.tensor([-2, 0, 1, 2, 3]).reshape(shape)
    assert_close(schedule(t, 'window', start=0, end=2),
                 torch.tensor([1., 1., 1., 0., 0.]).reshape(shape))
    assert_close(schedule(t, 'window', start=1),
                 torch.tensor([0., 0., 1., 1., 1.]).reshape(shape))
    assert_close(schedule(t, 'window', start=0, end=0), torch.zeros(shape))
    assert_close(schedule(t, 'piecewise_linear', knots=[(2, 0.3)]), torch.full(shape, 0.3))
    # Negative steps clamp before interpolation, including for low-level knots
    # before zero. Stored manifests restrict knot coordinates to nonnegative ids.
    assert_close(schedule(t, 'piecewise_linear', knots=[(-2, 0.), (2, 1.)]),
                 torch.tensor([0.5, 0.5, 0.75, 1., 1.]).reshape(shape))


def test_open_window_single_knot_and_negative_coordinates():
    t = torch.tensor([-2, 0, 1, 2, 5])
    assert_close(schedule(t, 'window', start=0), torch.ones(5))
    assert_close(schedule(t, 'window', start=2), torch.tensor([0., 0., 0., 1., 1.]))
    assert_close(schedule(t, 'piecewise_linear', knots=[(3, .25)]), torch.full((5,), .25))
    assert_close(schedule(t, 'piecewise_linear', knots=[(0, .5), (2, 1.)]),
                 torch.tensor([.5, .5, .75, 1., 1.]))
