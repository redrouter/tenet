"""Algebraic conformance tests using only synthetic, benign tensors."""

import pytest
import torch
from torch.testing import assert_close

from tenet.ops.math import (
    apply_ablate,
    apply_add,
    apply_affine,
    apply_clamp,
    apply_head_add,
)


@pytest.fixture
def data():
    rng = torch.Generator().manual_seed(17)
    h = torch.randn(2, 3, 7, generator=rng)
    basis = torch.linalg.qr(torch.randn(7, 2, generator=rng)).Q.T
    return h, basis


@pytest.mark.parametrize("mean", [False, True])
def test_affine_reproduces_ablation(data, mean):
    h, u = data
    alpha = torch.tensor([0.3, 0.8])
    mu = torch.arange(7).float() / 7 if mean else torch.zeros(7)
    a = (1 - alpha[:, None]) * u
    c = alpha * (u @ mu)
    assert_close(apply_affine(h, u, a, c, 0.7), apply_ablate(h, u, alpha, 0.7, ref_mean=mu))


def test_affine_set_target_and_add_within_span(data):
    h, u = data
    target = torch.tensor([1.2, -0.5])
    result = apply_affine(h, u, torch.zeros_like(u), target, 1.0)
    assert_close(result @ u.T, target.expand(2, 3, 2))
    # The complement of the subspace is unchanged.
    assert_close(result - (result @ u.T) @ u, h - (h @ u.T) @ u)
    assert_close(apply_affine(h, u, u, target, 0.5), apply_add(h, target @ u, 0.5))


def test_affine_rotation_and_general_learned_edit(data):
    h, u = data
    rotation = torch.tensor([[0.0, -1.0], [1.0, 0.0]])
    result = apply_affine(h, u, rotation @ u, torch.zeros(2), 1.0)
    assert_close(result @ u.T, (h @ u.T) @ rotation.T)
    a = torch.arange(14).reshape(2, 7).float() / 10
    c = torch.tensor([0.2, 0.9])
    assert_close(apply_affine(h, u, a, c, 0.4), h + 0.4 * ((h @ a.T + c - h @ u.T) @ u))


def test_full_ablation_removes_component_and_is_idempotent(data):
    h, u = data
    result = apply_ablate(h, u, torch.ones(2), 1.0)
    assert_close(result @ u.T, torch.zeros(2, 3, 2), atol=5e-7, rtol=0)
    assert_close(apply_ablate(result, u, torch.ones(2), 1.0), result)
    # Rank-one case.
    assert_close(apply_ablate(h, u[:1], torch.ones(1), 1.0), h - (h @ u[:1].T) @ u[:1])


def test_clamp_is_projection_cap(data):
    h, u = data
    hi = torch.tensor([-0.2, 0.4])
    result = apply_clamp(h, u, -float("inf"), hi, 1.0)
    assert_close(result @ u.T, torch.minimum(h @ u.T, hi))
    assert_close(apply_clamp(result, u, -float("inf"), hi, 1.0), result)


def test_separate_read_write_and_mean():
    h = torch.tensor([[[3.0, 4.0, 5.0]]])
    read = torch.tensor([[2.0, 0.0, 0.0], [1.0, 1.0, 0.0]])
    write = torch.tensor([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
    mu = torch.tensor([1.0, 1.0, 1.0])
    # Read coordinates are [4,5], deliberately nonorthogonal.
    assert_close(
        apply_ablate(h, read, torch.tensor([0.5, 1.0]), 1.0, ref_mean=mu, write=write),
        torch.tensor([[[3.0, -1.0, 3.0]]]),
    )
    assert_close(
        apply_clamp(
            h,
            read,
            torch.tensor([1.0, 2.0]),
            torch.tensor([2.0, 3.0]),
            0.5,
            ref_mean=mu,
            write=write,
        ),
        torch.tensor([[[3.0, 3.0, 4.0]]]),
    )


def test_head_add_equals_add_after_output_projection():
    rng = torch.Generator().manual_seed(31)
    o = torch.randn(2, 3, 4, 5, generator=rng)
    vector = torch.randn(4, 5, generator=rng)
    heads = torch.tensor([True, False, True, False])
    projection = torch.randn(20, 7, generator=rng)
    s = torch.tensor([[0.2, 0.5, 1.0], [0.0, -1.0, 0.4]])
    mask = torch.tensor([[True, False, True], [True, True, False]])
    gate = torch.tensor([0.4, 0.8])
    result = apply_head_add(o, vector, heads, s, mask=mask, gate=gate)
    expected = apply_add(
        o.flatten(2) @ projection,
        (vector * heads[:, None]).flatten() @ projection,
        s,
        mask=mask,
        gate=gate,
    )
    assert_close(result.flatten(2) @ projection, expected, atol=3e-6, rtol=1e-5)
    assert_close(result[:, :, ~heads], o[:, :, ~heads])


def kernels(h, u):
    """Callables accepting activation, strength, mask, and gate."""
    return [
        lambda x, s, m, g: apply_add(x, u[0], s, mask=m, gate=g),
        lambda x, s, m, g: apply_ablate(x, u, torch.ones(2), s, mask=m, gate=g),
        lambda x, s, m, g: apply_affine(x, u, u.float() * 0.2, torch.ones(2), s, mask=m, gate=g),
        lambda x, s, m, g: apply_clamp(x, u, -0.1, 0.1, s, mask=m, gate=g),
        lambda x, s, m, g: apply_head_add(
            x.unsqueeze(2), u[0].unsqueeze(0), torch.ones(1), s, mask=m, gate=g
        ).squeeze(2),
    ]


@pytest.mark.parametrize(
    "strength", [0.6, torch.tensor([0.6, 0.2]), torch.tensor([[0.6, 0.1, 0.8], [0.2, 0.7, 1.0]])]
)
@pytest.mark.parametrize(
    "gate", [torch.tensor([0.0, 0.5]), torch.tensor([[0.0, 0.5, 1.0], [1.0, 0.0, 0.3]])]
)
def test_mask_gate_strength_and_no_mutation(data, strength, gate):
    h, u = data
    original = h.clone()
    mask = torch.tensor([[True, False, True], [False, True, True]])
    ss = torch.as_tensor(strength)
    ss = ss[:, None] if ss.ndim == 1 else ss
    gg = gate[:, None] if gate.ndim == 1 else gate
    factor = (ss * gg * mask)[..., None]
    for kernel in kernels(h, u):
        full_delta = kernel(h, 1.0, None, None) - h
        assert_close(kernel(h, strength, mask, gate), h + factor * full_delta)
        assert_close(kernel(h, 0.0, mask, gate), h)
    assert_close(h, original, rtol=0, atol=0)


def test_bfloat16_and_autocast_use_float32(data):
    h, u = data
    h, u = h.bfloat16(), u.bfloat16()
    for low, reference in zip(kernels(h, u), kernels(h.float(), u.float())):
        expected = reference(h.float(), 0.37, None, None).bfloat16()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            actual = low(h, 0.37, None, None)
        assert actual.dtype == torch.bfloat16
        assert_close(actual, expected, rtol=0, atol=0)


def test_gradients_reach_parameters_and_activations(data):
    h, u = (x.clone().requires_grad_() for x in data)
    a = (u.detach() * 0.3).requires_grad_()
    c = torch.ones(2, requires_grad=True)
    alpha = torch.full((2,), 0.5, requires_grad=True)
    s = torch.tensor([0.4, 0.7], requires_grad=True)
    g = torch.tensor([0.3, 0.8], requires_grad=True)
    write = u.detach().clone().requires_grad_()
    mu = torch.zeros(7, requires_grad=True)
    v = torch.ones(7, requires_grad=True)
    lo = torch.tensor([0.0, 0.0], requires_grad=True)
    hi = torch.tensor([0.1, 0.1], requires_grad=True)
    out = apply_add(h, v, s, gate=g, unit="resid_norm_rel_live")
    out = apply_ablate(out, u, alpha, s, ref_mean=mu, write=write)
    out = apply_affine(out, u, a, c, s)
    out = apply_clamp(out, u, lo, hi, s, write=write)
    out = apply_head_add(out.unsqueeze(2), v[None], torch.ones(1), s)
    out.square().sum().backward()
    for value in (h, u, a, c, alpha, s, g, write, mu, v, lo, hi):
        assert value.grad is not None
        assert torch.isfinite(value.grad).all()
        assert value.grad.abs().sum() > 0


@pytest.mark.parametrize("strength", [0.4, torch.tensor([0.2, 0.4])])
def test_full_graph_compile(data, strength):
    h, u = data
    mask = torch.ones(2, 3, dtype=torch.bool)
    gate = torch.tensor([0.3, 0.8])
    for kernel in kernels(h, u):
        compiled = torch.compile(kernel, backend="eager", fullgraph=True)
        assert_close(
            compiled(h, strength, mask, gate),
            kernel(h, strength, mask, gate),
        )


def test_bad_mask_and_position_shape(data):
    h, u = data
    with pytest.raises(ValueError, match="mask"):
        apply_add(h, u[0], 1.0, mask=torch.ones(2, 3))
    for s in (torch.ones(3), torch.ones(2, 1), torch.ones(2, 3, 1)):
        with pytest.raises(ValueError):
            apply_add(h, u[0], s)


@pytest.mark.parametrize("kind", ["ablate", "clamp", "affine"])
@pytest.mark.parametrize("batch", [2, 3])
def test_direction_scales_are_separate_from_positions(kind, batch):
    from tenet.ops.strength import effective_strength, schedule

    # Include B == k (the formerly silent conflation) and B != k.
    h = torch.arange(1, batch * 3 * 4 + 1).reshape(batch, 3, 4).float() / 5
    basis = torch.eye(4)[:2]
    write = basis.roll(2, dims=1)
    mu = torch.ones(4) / 3
    dirs = torch.tensor([0.25, 0.75], requires_grad=True)
    timed = schedule(
        torch.arange(3).expand(batch, 3), "piecewise_linear", knots=[(0, 0.2), (2, 1.0)]
    )
    s = effective_strength(0.8, 0.5, schedule_value=timed)
    coordinate_strength = effective_strength(0.8, 0.5, dir_scale=dirs, schedule_value=timed)
    if kind == "ablate":
        alpha = torch.tensor([0.3, 0.9])
        correction = -((h - mu) @ basis.T) * alpha

        def run(h, s, dirs):
            return apply_ablate(h, basis, alpha, s, ref_mean=mu, write=write, dir_scale=dirs)
    elif kind == "clamp":
        z = (h - mu) @ basis.T
        correction = z.clamp(-0.2, 0.4) - z

        def run(h, s, dirs):
            return apply_clamp(h, basis, -0.2, 0.4, s, ref_mean=mu, write=write, dir_scale=dirs)
    else:
        A = basis * 0.3
        c = torch.tensor([0.1, -0.2])
        correction = h @ A.T + c - h @ basis.T
        write = basis

        def run(h, s, dirs):
            return apply_affine(h, basis, A, c, s, dir_scale=dirs)

    expected = h + (coordinate_strength * correction) @ write
    actual = run(h, s, dirs)
    assert_close(actual, expected)
    assert_close(torch.compile(run, backend="eager", fullgraph=True)(h, s, dirs), expected)
    actual.sum().backward()
    assert torch.isfinite(dirs.grad).all()
    assert (dirs.grad.abs() > 0).all()
    # Coordinate strengths have a distinct trailing axis and cannot be used as s.
    with pytest.raises(ValueError):
        run(h, coordinate_strength, dirs)


@pytest.mark.parametrize(
    "case",
    [
        "alpha",
        "ref_mean",
        "write",
        "A",
        "c",
        "v",
        "lo",
        "hi",
        "basis",
        "dir_scale",
        "vector",
        "head_mask",
    ],
)
def test_parameter_shapes_fail_closed(data, case):
    h, u = data
    calls = {
        "alpha": lambda: apply_ablate(h, u, torch.ones(1), 1.0),
        "ref_mean": lambda: apply_ablate(h, u, torch.ones(2), 1.0, ref_mean=torch.ones(1)),
        "write": lambda: apply_clamp(h, u, 0.0, 1.0, 1.0, write=u[:1]),
        "A": lambda: apply_affine(h, u, u[:1], torch.ones(2), 1.0),
        "c": lambda: apply_affine(h, u, u, torch.ones(1), 1.0),
        "v": lambda: apply_add(h, torch.ones(1), 1.0),
        "lo": lambda: apply_clamp(h, u, torch.zeros(1), 1.0, 1.0),
        "hi": lambda: apply_clamp(h, u, 0.0, torch.ones(2, 1), 1.0),
        "basis": lambda: apply_clamp(h, u[:, :1], 0.0, 1.0, 1.0),
        "dir_scale": lambda: apply_ablate(h, u, torch.ones(2), 1.0, dir_scale=torch.ones(1)),
        "vector": lambda: apply_head_add(h.unsqueeze(2), torch.ones(7), torch.ones(1), 1.0),
        "head_mask": lambda: apply_head_add(h.unsqueeze(2), u[:1], torch.ones(2), 1.0),
    }
    with pytest.raises(ValueError, match=case):
        calls[case]()


def test_python_scalars_do_not_create_tensors(data, monkeypatch):
    from tenet.ops.strength import _position_value

    h, u = data
    expected = apply_clamp(h, u, -0.1, 0.2, 0.5)

    def reject(*args, **kwargs):
        raise AssertionError("unexpected tensor construction")

    monkeypatch.setattr(torch, "as_tensor", reject)
    assert _position_value(0.5, h) == 0.5
    assert_close(apply_clamp(h, u, -0.1, 0.2, 0.5), expected)
    assert_close(
        apply_add(h, u[0], 0.5, unit="resid_norm_rel_static", resid_norm=2.0),
        h + u[0] / u[0].norm(),
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph capture requires CUDA")
def test_eager_cuda_graph_with_python_scalars():
    h = torch.ones(2, 3, 4, device="cuda")
    basis = torch.eye(4, device="cuda")[:2]
    alpha = torch.ones(2, device="cuda")
    c = torch.zeros(2, device="cuda")

    def run():
        x = apply_add(h, basis[0], 0.5, unit="resid_norm_rel_static", resid_norm=2.0)
        x = apply_ablate(x, basis, alpha, 0.5)
        x = apply_affine(x, basis, basis, c, 0.5)
        x = apply_clamp(x, basis, -0.1, 0.1, 0.5)
        return apply_head_add(x.unsqueeze(2), basis[:1], alpha[:1], 0.5)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            run()
    torch.cuda.current_stream().wait_stream(stream)
    expected = run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = run()
    graph.replay()
    assert_close(result, expected)
