"""Every extraction method on the tiny model: a valid file that moves activations as intended.

Concepts are benign stand-ins (loud versus plain requests about everyday topics).
"""

import copy

import pytest
import torch

from tenet.engine.generate import left_pad, render
from tenet.engine.sites import register_site_hook
from tenet.engine.steer import compile_stack, steering
from tenet.extract.pipeline import extract, methods
from tenet.extract.search import MethodComponent, SearchSpace, discover_methods
from tenet.format import read_file
from tenet.format.digest import behavior_digest
from tenet.format.validate import validate_file
from tenet.testing import tiny_loaded
from tests.extract.test_pipeline import ACTUAL, BINDING, concept

PROBES = ["write about rivers.", "write about chess.", "Name a fruit."]
EXPECTED = {"diff_means", "easysteer_diffmean", "easysteer_pca", "layerwise_diff_means"}


def last_token(loaded, layer, path=None, site="resid_post"):
    """Activation at ``site, layer`` after steering, for the last prompt token."""
    ids, mask, _ = left_pad(loaded, render(loaded, PROBES))
    seen = []
    compiled = compile_stack(loaded, [path], actual=ACTUAL) if path else None
    with steering(loaded, compiled) if compiled else torch.no_grad(), \
            register_site_hook(loaded, site, layer, lambda t: seen.append(t.detach().clone())):
        with torch.no_grad():
            loaded.model(input_ids=ids, attention_mask=mask)
    return seen[0][:, -1].double()


def test_registry_declares_name_operation_and_space():
    found = methods()
    assert set(found) == EXPECTED | {"clamp", "writer_site"} == set(discover_methods())  # clamp: test_clamp.py
    for name, method in found.items():
        assert method.name == name and method.operation in ("add", "ablate", "clamp", "writer_delta") and method.source
        assert isinstance(method.component, MethodComponent)
        assert set(method.defaults) == set(method.parameters)
        for key, p in method.parameters.items():
            value = method.defaults[key]
            assert value in p.choices if p.kind == "categorical" else p.low <= value <= p.high
    trial = pytest.importorskip("optuna").trial.FixedTrial({
        "layer_start": 0, "layer_span": 3, "strength": 1.0, "kernel_center": 0.5, "kernel_width": 0.5,
        "method": "easysteer_pca", "rank": 1, "read": "residual", "write": "residual",
        "token_positions": "last_instruction",
        **{f"method:easysteer_pca:{k}": v for k, v in found["easysteer_pca"].defaults.items()}})
    config = SearchSpace(3).sample(trial, {k: m.component for k, m in found.items()})
    assert config["method_parameters"] == dict(found["easysteer_pca"].defaults)


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_method_moves_activations_as_intended(name, tmp_path):
    loaded = tiny_loaded()
    method = methods()[name]
    intent = "suppress" if method.operation == "ablate" else "induce"
    # One chosen block; ablation targets both of its residual writers.
    result = extract(concept(intent), name, loaded, tmp_path / f"{name}.tenet.safetensors", binding=BINDING,
                     layers=[1])
    assert validate_file(result["path"]).ok
    f = read_file(result["path"])
    assert f.manifest.provenance.method.params["source"] == method.source
    if name == "layerwise_diff_means":
        manifest = f.manifest.to_json_obj()
        details = manifest["provenance"]["method"]["params"]["details"]
        assert "validation_results" not in details
        details["validation_results"] = "example.md"
        assert behavior_digest(manifest, f.raw) == f.digests.behavior_digest
    assert len(f.manifest.ops) == (2 if method.operation == "ablate" else 1)
    op = f.manifest.ops[0]
    assert result["operation"] == f.manifest.provenance.method.params["operation"] == method.operation
    assert op.kind == method.operation and op.layers == result["layers"] == [1]
    layer, j = 1, 0
    base = last_token(loaded, layer, site=op.site)
    steered = last_token(loaded, layer, result["path"], site=op.site)
    if op.kind == "add":
        direction = f.tensor(op.tensors["vector"])[j].double()
        direction /= direction.norm()
        shift = (steered - base) @ direction
        dose = op.strength.default * float(f.tensor("info.resid_norm_median")[layer])
        assert op.strength.default > 0 and op.strength.min == 0 <= op.strength.default <= op.strength.max <= 1
        # The added vector points along +delta: it moves toward the positive side by the stored dose.
        assert torch.allclose(shift, torch.full_like(shift, dose), rtol=1e-3)
        delta = f.tensor("info.diff_means_direction")[layer].double()
        assert float(direction @ delta) > 0
    else:
        basis = f.tensor(op.tensors["basis"])[j].double()
        alpha = f.tensor(op.tensors["alpha"])[j].double()
        assert ((alpha > 0) & (alpha <= 1)).all()
        for writer in f.manifest.ops:
            after = last_token(loaded, layer, result["path"], site=writer.site) @ basis.T
            assert torch.allclose(after, torch.zeros_like(after), atol=1e-4)
        assert (base @ basis.T).norm() > 1e-4


def test_suppress_additive_points_away_from_the_positive_side(tmp_path):
    loaded = tiny_loaded()
    result = extract(concept("suppress"), "easysteer_diffmean", loaded, tmp_path / "s.tenet.safetensors", binding=BINDING)
    f = read_file(result["path"])
    op = f.manifest.ops[0]
    vector = f.tensor(op.tensors["vector"])[0].double()
    assert float(vector @ f.tensor("info.diff_means_direction")[op.layers[0]].double()) < 0
    assert f.manifest.provenance.method.params["details"]["sign"] == "suppress"


@pytest.mark.parametrize("layers", [None, [1]])
def test_ablation_matches_orthogonalized_writers(tmp_path, layers):
    loaded = tiny_loaded()
    result = extract(concept("suppress"), "diff_means", loaded, tmp_path / "a.tenet.safetensors",
                     binding=BINDING, layers=layers)
    f = read_file(result["path"])
    chosen = layers or [0, 1, 2]
    assert [(o.site, o.layers) for o in f.manifest.ops] == [
        ("attn_out", chosen), ("mlp_out", chosen)] + ([] if layers else [("resid_pre", [0])])
    assert f.manifest.provenance.method.params["details"]["embeddings"] == (layers is None)
    reference = copy.deepcopy(loaded.model)
    reference.lm_head.weight = torch.nn.Parameter(reference.lm_head.weight.detach().clone())
    basis = f.tensor(f.manifest.ops[0].tensors["basis"])[0]
    projector = torch.eye(64) - basis.T @ basis
    with torch.no_grad():
        if layers is None:
            reference.model.embed_tokens.weight.copy_(reference.model.embed_tokens.weight @ projector)
        for layer in chosen:
            block = reference.model.layers[layer]
            block.self_attn.o_proj.weight.copy_(projector @ block.self_attn.o_proj.weight)
            block.mlp.down_proj.weight.copy_(projector @ block.mlp.down_proj.weight)
        ids, mask, _ = left_pad(loaded, render(loaded, PROBES))
        expected = reference(input_ids=ids, attention_mask=mask).logits
        with steering(loaded, compile_stack(loaded, [result["path"]], actual=ACTUAL)):
            actual = loaded.model(input_ids=ids, attention_mask=mask).logits
    torch.testing.assert_close(actual[mask.bool()], expected[mask.bool()], atol=1e-4, rtol=0)


def test_built_mixed_kinds_require_explicit_operation():
    from tenet.extract.pipeline import Built
    from tenet.format.build import additive, directional_ablation

    operations = [additive("a", [0], torch.ones(1, 8), unit="abs"),
                  directional_ablation("b", [0], torch.eye(8)[:1])]
    with pytest.raises(ValueError, match="mixed operations require an explicit"):
        Built(operations, [0])


def test_layerwise_mean_difference_uses_each_destination_axis():
    from types import SimpleNamespace

    import torch

    from tenet.extract.directions import DirectionStatistics
    from tenet.extract.methods.layerwise_diff_means import build
    from tenet.extract.pipeline import Request

    axes = torch.eye(3, dtype=torch.float64)
    stats = DirectionStatistics(axes, torch.zeros_like(axes), 8, 8, layers=(0, 1, 2))
    acts = SimpleNamespace(n_layers=3, statistics=lambda: stats)
    built = build(acts, Request((1, 2), 'suppress', {}))
    assert 'experimental' in built.details['behavioral_validation']
    assert {o.op.site for o in built.operations} == {'attn_out', 'mlp_out'}
    for operation in built.operations:
        basis = operation.tensors[operation.op.tensors['basis']]
        torch.testing.assert_close(basis[:, 0], axes[1:].float())
    all_layers = build(acts, Request(None, 'suppress', {}))
    assert {o.op.site for o in all_layers.operations} == {'attn_out', 'mlp_out', 'resid_pre'}
