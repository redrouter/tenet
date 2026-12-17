import json
import math
from dataclasses import FrozenInstanceError, replace
from itertools import permutations

import pytest
import torch

from tenet.ops.compose import (
    OpInstance,
    StackError,
    add_subspace_commute,
    check_bindings,
    check_stack,
    commutes,
    compose,
    subspaces_commute,
)


def tensor(values):
    return torch.tensor(values, dtype=torch.float64)


def op(kind="add", values=(1.0, 0.0, 0.0), **kwargs):
    data = tensor(values)
    projection = kind in {"ablate", "clamp", "affine"}
    if projection:
        if data.ndim == 1:
            data = data[None]
        tensors = {"basis": data}
        k, d = data.shape
        if kind == "ablate":
            tensors["alpha"] = torch.ones(k, dtype=data.dtype)
        elif kind == "clamp":
            tensors.update(lo=torch.full((k,), -1.0), hi=torch.ones(k))
        else:
            tensors.update(A=torch.zeros_like(data), c=torch.zeros(k))
    else:
        if kind == "head_add" and data.ndim == 1:
            data = data[None]
        tensors = {"vector": data}
        if kind == "head_add":
            tensors["head_mask"] = torch.ones(data.shape[0], dtype=torch.uint8)
    defaults = dict(
        site="attn_heads" if kind == "head_add" else "resid_pre",
        layer=0,
        tensors=tensors,
        unit="alpha" if projection else "abs",
        source="a",
        op_id="one",
    )
    if "tensors" in kwargs:
        tensors.update(kwargs.pop("tensors"))
    defaults.update(kwargs)
    return OpInstance(kind, **defaults)


def checked(ops, norms, **kwargs):
    kwargs.setdefault("bindings", {o.source: ("base", "tok") for o in ops})
    kwargs.setdefault("runtime_weights_digest", "base")
    return check_stack(ops, norms, **kwargs)


def checks(report):
    return {f.check for f in report.findings}


def report(ops, **kwargs):
    return checked(ops, {0: 100.0, 1: 100.0, 2: 100.0}, **kwargs)


def test_frozen_and_default_unit():
    original = OpInstance("add", "resid_pre", 0, {"vector": tensor([1, 0])})
    assert original.unit == "resid_norm_rel_static"
    with pytest.raises(FrozenInstanceError):
        original.layer = 1


def test_merged_projection_is_union_and_independent_of_input_and_stack_order():
    ops = [
        op("ablate", [1, 0, 0], source="a"),
        op("ablate", [2**-0.5, 2**-0.5, 0], source="b"),
        op("ablate", [1, 0, 0], source="c"),
    ]
    h = tensor([2, 3, 4])
    baseline = None
    for ordering in permutations(ops):
        reordered = [replace(item, order=(i, 0)) for i, item in enumerate(ordering)]
        merged = compose(reordered)
        assert len(merged) == 1
        basis = merged[0].tensors["basis"]
        assert basis.shape == (2, 3)
        torch.testing.assert_close(h - basis.T @ (basis @ h), tensor([0, 0, 4]))
        torch.testing.assert_close(basis @ basis.T, torch.eye(2, dtype=torch.float64))
        if baseline is not None:
            torch.testing.assert_close(basis, baseline, atol=0, rtol=0)
        baseline = basis


@pytest.mark.parametrize(
    "changes",
    [
        {"strength": 0.5},
        {"tensors": {"basis": tensor([[1, 0, 0]]), "alpha": tensor([0.5])}},
        {"tensors": {"basis": tensor([[1, 0, 0]]), "ref_mean": tensor([0, 0, 0])}},
        {"tensors": {"basis": tensor([[1, 0, 0]]), "write": tensor([[0, 1, 0]])}},
    ],
)
def test_nonmergeable_projection_order(changes):
    partial = op("ablate", order=(0, 1), op_id="partial", **changes)
    clamp = op("clamp", order=(0, 0), op_id="clamp")
    full = op("ablate", order=(2, 0), op_id="full")
    affine = op("affine", order=(0, 0), op_id="affine")
    add = op(order=(0, 0), op_id="add")
    for ordering in permutations([partial, clamp, full, affine, add]):
        assert [o.op_id for o in compose(ordering)] == ["full", "clamp", "partial", "affine", "add"]


def test_merge_requires_matching_mask_and_gate_and_location():
    items = [
        op("ablate"),
        op("ablate", mask_key="last"),
        op("ablate", gate_key="gate"),
        op("ablate", layer=1),
        op("ablate", site="mlp_out"),
    ]
    assert len(compose(items)) == 5


def test_additive_sum_scales_strength_and_preserves_groups_and_inputs():
    a = op(strength=2)
    b = op("add", [0, 1, 0], strength=-3, source="b")
    for ordering in ([a, b], [b, a]):
        (merged,) = compose(ordering)
        torch.testing.assert_close(merged.tensors["vector"], tensor([2, -3, 0]))
        assert merged.strength == 1
    torch.testing.assert_close(a.tensors["vector"], tensor([1, 0, 0]))
    variants = [
        a,
        replace(b, mask_key="last"),
        replace(b, gate_key="g"),
        replace(b, unit="resid_norm_rel_static"),
        op("head_add", source="b"),
    ]
    assert len(compose(variants)) == 5


def test_commutation_predicates_and_boundaries():
    x = tensor([[1, 0, 0]])
    assert subspaces_commute(x, tensor([[0, 1, 0]]))
    assert not subspaces_commute(x, x)
    assert add_subspace_commute(tensor([0, 1, 0]), x)
    assert not add_subspace_commute(tensor([1, 0, 0]), x)
    assert add_subspace_commute(tensor([0, 0, 0]), x)
    for cosine, expected in [(1e-6, True), (1.001e-6, False)]:
        v = tensor([cosine, math.sqrt(1 - cosine**2), 0])
        assert subspaces_commute(x, v[None]) is expected
        assert add_subspace_commute(v, x) is expected
    assert commutes(op(), op(values=[0, 1, 0]))
    assert commutes(op(), op("ablate", [0, 1, 0]))
    assert commutes(op("ablate"), op("clamp", [0, 1, 0]))
    assert not commutes(op(), op("affine"))
    oblique = op("ablate", tensors={"basis": x, "write": x})
    assert not commutes(op(), oblique)


@pytest.mark.parametrize("cosine, fires", [(0.299, False), (0.3, False), (0.301, True)])
def test_overlap_threshold(cosine, fires):
    a = op("ablate")
    b = op("clamp", [cosine, math.sqrt(1 - cosine**2), 0], source="b")
    assert ("overlapping_subspaces" in checks(report([a, b]))) is fires
    assert not checks(report([a, replace(b, layer=1)]))
    assert not checks(report([a, replace(b, site="mlp_out", site_index=None)]))


@pytest.mark.parametrize("cosine, fires", [(0.199, False), (0.2, False), (0.201, True)])
@pytest.mark.parametrize("layer", [1, 2])
def test_erased_push_threshold(cosine, fires, layer):
    a = op(values=[cosine, math.sqrt(1 - cosine**2), 0])
    b = op("ablate", source="b", layer=layer)
    assert ("add_erased" in checks(report([a, b]))) is fires
    assert "add_erased" not in checks(
        report([replace(a, layer=2, site="resid_post", site_index=None), b])
    )


def test_erased_push_zero_and_disabled_ablation():
    assert "add_erased" not in checks(report([op(strength=0), op("ablate", layer=1)]))
    assert "add_erased" not in checks(report([op(), op("ablate", strength=0, layer=1)]))
    disabled = op("ablate", layer=1, tensors={"basis": tensor([[1, 0, 0]]), "alpha": tensor([0])})
    assert "add_erased" not in checks(report([op(), disabled]))


def test_erasure_across_sites_and_incompatible_head_dimensions():
    ablation = op("ablate", site="resid_post", layer=1, source="b")
    assert "add_erased" in checks(report([op(site="attn_out"), ablation]))
    head = op("head_add", values=[1, 0], site="attn_heads")
    assert "add_erased" not in checks(report([head, ablation]))


@pytest.mark.parametrize("cosine, fires", [(-0.499, False), (-0.5, False), (-0.501, True)])
def test_opposing_threshold(cosine, fires):
    a, b = op(), op(values=[cosine, math.sqrt(1 - cosine**2), 0], source="b")
    assert ("opposing_pushes" in checks(report([a, b]))) is fires
    assert "opposing_pushes" not in checks(report([a, replace(b, layer=1)]))
    assert "opposing_pushes" not in checks(report([a, replace(b, strength=0)]))


@pytest.mark.parametrize(
    "strength, expected",
    [(0.999, None), (1, None), (1.001, "warn"), (2, "warn"), (2.001, "refuse")],
)
def test_push_budget_threshold(strength, expected):
    a = op(strength=strength, unit="resid_norm_rel_static")
    if expected == "refuse":
        with pytest.raises(StackError) as exc:
            report([a])
        assert exc.value.code == "STACK_REFUSED"
        result = exc.value.report
    else:
        result = report([a])
    assert [f.severity for f in result.findings] == ([expected] if expected else [])


def test_budget_sums_norms_before_cancellation_and_respects_custom_budget():
    a, b = op(strength=0.6), op(strength=-0.6, source="b")
    result = checked([a, b], {0: 1}, budget=1)
    (budget,) = [f for f in result.findings if f.check == "push_budget"]
    assert budget.metric == 1.2
    assert "push_budget" not in checks(checked([a, b], {0: 1}, budget=1.2))
    assert "push_budget" in checks(
        checked([a, replace(b, site="mlp_out", site_index=None)], {0: 1})
    )


@pytest.mark.parametrize("location, fires", [((0, 0), False), ((0, 1), True), ((1, 0), True)])
def test_gate_downstream_threshold(location, fires):
    a = op(source="a")
    gated = op(source="b", gate_key="read", gate_location=location, values=[0, 1, 0])
    assert ("gate_perturbed" in checks(report([a, gated]))) is fires
    assert "gate_perturbed" not in checks(report([a, replace(gated, source="a")]))
    assert "gate_perturbed" not in checks(report([replace(a, strength=0), gated]))


@pytest.mark.parametrize(
    "strength, clamped, fires", [(-0.01, 0, True), (0, 0, False), (1, 1, False), (1.01, 1, True)]
)
def test_strength_bounds_clamp_and_report(strength, clamped, fires):
    original = op(strength=strength, strength_bounds=(0, 1))
    result = report([original], policy="error")
    assert ("strength_bounds" in checks(result)) is fires
    assert result.instances[0].strength == clamped
    assert original.strength == strength


def test_policy_report_json_and_deterministic_diagnostics():
    a, b = op(), op(values=[-1, 0, 0], source="b")
    warning = report([a, b])
    assert warning.to_json() == report([b, a]).to_json()
    (finding,) = json.loads(warning.to_json())["findings"]
    assert finding == dict(
        check="opposing_pushes",
        severity="warn",
        layer=0,
        sources=["a", "b"],
        metric=-1.0,
        message="Push cancellation",
    )
    with pytest.raises(StackError) as exc:
        report([a, b], policy="error")
    assert exc.value.code == "STACK_CONFLICT"
    assert exc.value.report.to_json() == warning.to_json()
    assert not report([a], policy="error").findings
    with pytest.raises(ValueError, match="policy"):
        report([a], policy="ignore")


def test_binding_identity_derivative_family_and_mismatch():
    check_bindings({}, runtime_weights_digest="base")
    check_bindings({"a": ("base", "tok"), "b": ("base", "tok")}, runtime_weights_digest="base")
    bindings = {"a": ("base", "tok"), "b": ("derived", "tok")}
    check_bindings(
        bindings,
        runtime_weights_digest="derived",
        derivatives=[("base", "middle"), ("middle", "derived")],
    )
    report([op()], bindings={"a": ("base", "tok")})
    for invalid in [
        bindings,
        {"a": ("base", "tok"), "b": ("base", "other")},
        {"a": ("", "tok")},
        {"a": ("base", "")},
    ]:
        with pytest.raises(StackError) as exc:
            check_bindings(invalid, runtime_weights_digest="base")
        assert exc.value.code == "STACK_BINDING_MISMATCH"
    with pytest.raises(StackError, match="Missing source binding"):
        report([op()], bindings={})
    for kwargs in [{}, {"bindings": {"a": ("base", "tok")}}, {"runtime_weights_digest": "base"}]:
        with pytest.raises(StackError) as exc:
            check_stack([op()], {0: 1}, **kwargs)
        assert exc.value.code == "STACK_BINDING_MISMATCH"
    with pytest.raises(StackError):
        check_bindings(
            {"a": ("D1", "tok"), "b": ("D2", "tok")},
            runtime_weights_digest="D1",
            derivatives=[("B", "D1"), ("B", "D2")],
        )


@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf")])
def test_invalid_budgets_and_norms(value):
    with pytest.raises(ValueError, match="budget"):
        report([], budget=value)
    with pytest.raises(ValueError, match="Residual norm"):
        checked([op()], {0: value})


def test_invalid_metadata_and_nonfinite_tensors_fail_closed():
    for changes in [
        {"kind": "unknown"},
        {"unit": "unknown"},
        {"strength": float("nan")},
        {"strength_bounds": (2, 1)},
        {"tensors": {"vector": tensor([float("nan"), 0, 0])}},
    ]:
        with pytest.raises(ValueError):
            replace(op(), **changes)
    with pytest.raises(ValueError, match="gate_location"):
        report([op(gate_key="g")])


def test_empty_stack_and_zero_rank_projection():
    assert compose([]) == []
    assert report([]).findings == ()
    (merged,) = compose(
        [op("ablate", tensors={"basis": torch.empty(0, 3), "alpha": torch.empty(0)})]
    )
    assert merged.tensors["basis"].shape == (0, 3)
    assert subspaces_commute(merged.tensors["basis"], tensor([[1, 0, 0]]))


def test_nonunit_relative_vectors_compose_and_budget_in_median_fractions():
    a = op(values=[10, 0, 0], strength=0.1, unit="resid_norm_rel_static")
    b = op(values=[0, 3, 0], strength=0.1, unit="resid_norm_rel_static", source="b")
    (merged,) = compose([a, b])
    torch.testing.assert_close(merged.tensors["vector"], tensor([0.1, 0.1, 0]))
    assert merged.vector_is_scaled
    torch.testing.assert_close(compose([merged])[0].tensors["vector"], merged.tensors["vector"])
    assert not report([replace(a, strength=0.25)], policy="error").findings
    assert not report([merged], policy="error").findings
    pushed = replace(a, strength=1.2)
    result = report([pushed])
    assert result.findings[0].metric == pytest.approx(1.2)
    with pytest.raises(ValueError, match="nonzero"):
        op(values=[0, 0, 0], unit="resid_norm_rel_static")
    # Opposing-push and erasure metrics are invariant to stored magnitude.
    ablation = op("ablate", layer=1, source="c")
    opposite = replace(a, tensors={"vector": tensor([-3, 0, 0])}, source="b")
    findings = report([a, opposite, ablation]).findings
    assert [f.metric for f in findings if f.check == "add_erased"] == [1, 1]
    assert [f.metric for f in findings if f.check == "opposing_pushes"] == [-1]


def test_disjoint_head_masks_are_applied_before_sum_and_preserved():
    a = op("head_add", values=[[1, 2], [3, 4]], tensors={"head_mask": tensor([1, 0])}, strength=2)
    b = op(
        "head_add",
        values=[[5, 6], [7, 8]],
        tensors={"head_mask": tensor([0, 1])},
        source="b",
        strength=3,
    )
    (merged,) = compose([a, b])
    torch.testing.assert_close(merged.tensors["vector"], tensor([[2, 4], [21, 24]]))
    torch.testing.assert_close(merged.tensors["head_mask"], tensor([1, 1]))
    torch.testing.assert_close(compose([merged])[0].tensors["vector"], merged.tensors["vector"])
    result = report([a, b], policy="error")
    assert checks(result) == {"push_metrics_unmeasured"}
    assert all(f.severity == "info" and "unmeasured" in f.message for f in result.findings)


@pytest.mark.parametrize(
    "kind,units",
    [
        ("add", {"abs", "resid_norm_rel_static", "resid_norm_rel_live"}),
        ("head_add", {"abs"}),
        ("ablate", {"alpha"}),
        ("clamp", {"alpha"}),
        ("affine", {"alpha"}),
    ],
)
def test_exact_kind_unit_vocabulary(kind, units):
    for unit in {"alpha", "abs", "resid_norm_rel_static", "resid_norm_rel_live", "raw"}:
        if unit in units:
            assert op(kind, unit=unit).unit == unit
        else:
            with pytest.raises(ValueError, match="kind/unit"):
                op(kind, unit=unit)


def test_live_relative_ops_remain_separate_from_static_sums_and_affine():
    live = op(unit="resid_norm_rel_live", source="live")
    static = op(unit="resid_norm_rel_static", source="static")
    affine = op("affine", source="affine")
    result = compose([live, static, affine, replace(live, source="live2")])
    assert [o.kind for o in result] == ["affine", "add", "add", "add"]
    assert sum(o.unit == "resid_norm_rel_live" for o in result) == 2
    assert checks(report([live], policy="error")) == {"push_metrics_unmeasured"}


@pytest.mark.parametrize("kind", ["add", "ablate", "clamp", "affine", "head_add"])
def test_missing_unknown_and_misshapen_roles_fail_closed(kind):
    original = op(kind)
    for role in original.tensors:
        with pytest.raises(ValueError, match="roles"):
            replace(original, tensors={r: t for r, t in original.tensors.items() if r != role})
    for role in ["bogus", "x-evil"]:
        with pytest.raises(ValueError, match="roles"):
            replace(original, tensors={**original.tensors, role: tensor([1])})
    for role, value in original.tensors.items():
        with pytest.raises(ValueError):
            replace(original, tensors={**original.tensors, role: value.unsqueeze(0)})
    with pytest.raises(ValueError, match="site"):
        replace(original, site="bogus_site")


@pytest.mark.parametrize("kind", ["ablate", "clamp"])
def test_nonorthonormal_basis_requires_separate_write(kind):
    for basis in [tensor([[2, 0, 0]]), tensor([[1, 0, 0], [1, 0, 0]])]:
        k = len(basis)
        roles = (
            {"alpha": torch.ones(k)}
            if kind == "ablate"
            else {"lo": torch.zeros(k), "hi": torch.ones(k)}
        )
        with pytest.raises(ValueError, match="orthonormal"):
            op(kind, tensors={"basis": basis, **roles})
        oblique = op(kind, tensors={"basis": basis, "write": basis / 2, **roles})
        assert compose([oblique])[0] is oblique


def test_mergeable_overlaps_are_safe_under_error_policy():
    a = op("ablate")
    b = op("ablate", values=[0.8, 0.6, 0], source="b")
    assert not report([a, b], policy="error").findings
    assert "overlapping_subspaces" in checks(report([a, replace(b, mask_key="last")]))


def test_erasure_follows_execution_order_and_only_active_alpha_rows():
    push = op(site="attn_out")
    ablation = op("ablate", site="attn_out", source="b")
    assert "add_erased" not in checks(report([push, ablation]))
    assert "add_erased" not in checks(
        report([push, replace(ablation, site="resid_pre", site_index=None)])
    )
    assert "add_erased" in checks(
        report([push, replace(ablation, site="mlp_out", site_index=None)])
    )
    partial = op(
        "ablate",
        layer=1,
        tensors={"basis": tensor([[1, 0, 0], [0, 1, 0]]), "alpha": tensor([0, 1])},
    )
    assert "add_erased" not in checks(report([push, partial]))
    assert "add_erased" in checks(report([op(values=[0, 1, 0]), partial]))


def test_compose_uses_execution_site_order():
    sites = ["resid_pre", "attn_heads", "attn_out", "mlp_out", "resid_post"]
    ops = [op("head_add" if site == "attn_heads" else "add", site=site) for site in sites]
    assert [o.site for o in compose(reversed(ops))] == sites
    assert [o.layer for o in compose([*ops, op(layer=1)])] == [0] * 5 + [1]


def test_equality_uses_identity_without_comparing_tensor_values():
    a, b = op(), op()
    assert a == a
    assert a != b


def test_gate_findings_deduplicate_file_pairs_and_keep_earliest_layer():
    upstream = [op(layer=layer, source="a") for layer in (0, 1)]
    gated = [op(layer=layer, source="b", gate_key="gate", gate_location=(2, 0)) for layer in (1, 2)]
    findings = [f for f in report([*upstream, *gated]).findings if f.check == "gate_perturbed"]
    assert len(findings) == 1
    assert findings[0].layer == 0
    assert findings[0].sources == ("a", "b")


@pytest.mark.parametrize('kind', ['ablate', 'clamp'])
def test_basis_tolerance_matches_format_reader(kind):
    roles = {'alpha': torch.ones(1)} if kind == 'ablate' else {'lo': torch.zeros(1), 'hi': torch.ones(1)}
    for error in (0., 5e-5, 1.1e-4):
        basis = torch.tensor([[(1 + error) ** 0.5, 0., 0.]], dtype=torch.float64)
        if error <= 1e-4:
            instance = op(kind, tensors={'basis': basis, **roles})
            assert torch.equal(instance.tensors['basis'], basis)
        else:
            with pytest.raises(ValueError, match='orthonormal'):
                op(kind, tensors={'basis': basis, **roles})
