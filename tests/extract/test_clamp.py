"""Clamp v0: closed-form estimation, the file op's exact formula through the engine, and the method.

Activations are planted Gaussians or the tiny random model on benign stand-in prompts.
"""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from tenet.engine.generate import generate, left_pad, render
from tenet.engine.sites import register_site_hook
from tenet.engine.steer import StackItem, compile_stack, steering
from tenet.extract.estimate import Covariance, estimate, reliability
from tenet.extract.methods import clamp as method_module
from tenet.extract.methods.clamp import ClampSpec, TokenPolicy, operations
from tenet.extract.pipeline import ExtractError, extract, methods
from tenet.format import read_file
from tenet.format.build import FileBuilder
from tenet.testing import tiny_loaded
from tests.extract.test_pipeline import ACTUAL, BINDING, concept

D = 32
PROBES = ["write about rivers.", "WRITE HAPPILY ABOUT CHESS!!!", "Name a fruit."]


def planted(n=300, seed=0, signal=1.0):
    """Classes differ along (1, 0.5); a large nuisance variance lies along (1, 0)."""
    g = torch.Generator().manual_seed(seed)
    delta = torch.zeros(D, dtype=torch.float64)
    delta[:2] = torch.tensor([1.0, 0.5]) * signal

    def rows(mean):
        x = 0.3 * torch.randn(n, D, generator=g, dtype=torch.float64)
        x[:, 0] += 2.0 * torch.randn(n, generator=g, dtype=torch.float64)
        return x + mean

    return rows(delta), rows(torch.zeros(D, dtype=torch.float64)), delta


def fisher(pos, neg, v):
    a, b = pos @ v, neg @ v
    return float((a.mean() - b.mean()) ** 2 / (a.var() + b.var()))


@pytest.mark.parametrize("shrinkage", ["oas", "ledoit_wolf"])
def test_planted_direction_read_differs_from_write_and_separates_better(shrinkage):
    pos, neg, delta = planted()
    est = estimate(pos, neg, shrinkage=shrinkage)
    assert est.reliable and est.rank == 1 and 0 < est.gamma < float("inf")
    write, read = est.write[0], est.read[0]
    assert torch.nn.functional.cosine_similarity(write, delta, dim=0) > 0.98
    assert torch.nn.functional.cosine_similarity(read, write, dim=0) < 0.8
    # Coordinate is 0 at the negative mean and 1 at the positive mean.
    torch.testing.assert_close(est.coordinates(torch.stack((neg.mean(0), pos.mean(0)))).flatten(),
                               torch.tensor([0.0, 1.0], dtype=torch.float64))
    held_pos, held_neg, _ = planted(seed=1)
    assert fisher(held_pos, held_neg, read) > 3 * fisher(held_pos, held_neg, write)
    mean_read = estimate(pos, neg, read="mean_difference")
    assert torch.nn.functional.cosine_similarity(mean_read.read[0], write, dim=0) > 0.999


def test_woodbury_solve_and_capture_covariance_match_dense():
    pos, neg, _ = planted(n=40)
    g = torch.Generator().manual_seed(2)
    cov = Covariance(Covariance.from_rows(pos, neg).factor[:6], torch.rand(D, generator=g, dtype=torch.float64), 80)
    dense = cov.factor.T @ cov.factor + torch.diag(cov.diag) + 0.5 * torch.eye(D, dtype=torch.float64)
    v = torch.randn(3, D, generator=g, dtype=torch.float64)
    torch.testing.assert_close(cov.solve(v, 0.5), torch.linalg.solve(dense, v.T).T)
    # Full-rank sketches pooled from capture statistics give the pooled within-class covariance.
    stats = []
    for rows in (pos, neg):
        c = rows - rows.mean(0)
        values, vectors = torch.linalg.eigh(c.T @ c / len(rows))
        stats.append(SimpleNamespace(count=len(rows), mean=rows.mean(0), covariance_values=values,
                                     covariance_vectors=vectors.T, samples=rows))
    pooled = Covariance.from_capture(*stats)
    rows = Covariance.from_rows(pos, neg)
    torch.testing.assert_close(pooled.factor.T @ pooled.factor + torch.diag(pooled.diag),
                               rows.factor.T @ rows.factor, atol=1e-10, rtol=1e-8)
    with pytest.raises(ValueError, match="Ledoit-Wolf"):
        pooled.gamma("ledoit_wolf")


def test_reliability_diagnostics_fire_on_shuffled_labels():
    pos, neg, _ = planted()
    assert reliability(pos, neg)["passed"]
    pooled = torch.cat((pos, neg))[torch.randperm(600, generator=torch.Generator().manual_seed(3))]
    report = reliability(pooled[:300], pooled[300:])
    assert not report["passed"] and {"split_half", "wrong_way"} <= set(report["failed"])
    assert not estimate(pooled[:300], pooled[300:]).reliable


def test_greedy_rank_keeps_a_direction_only_when_it_adds_held_out_effect():
    g = torch.Generator().manual_seed(4)
    n, e0, e1 = 200, torch.eye(D, dtype=torch.float64)[0], torch.eye(D, dtype=torch.float64)[1]
    category = (torch.arange(n) % 2)[:, None]
    pos = 0.3 * torch.randn(n, D, generator=g, dtype=torch.float64) + 2 * e0 + 2 * e1 * category
    neg = 0.3 * torch.randn(n, D, generator=g, dtype=torch.float64)
    two = estimate(pos, neg)
    assert two.rank == 2 and two.diagnostics["rank_gains"][0]["gain"] > 0
    torch.testing.assert_close(two.read @ two.write.T, torch.eye(2, dtype=torch.float64))
    one, _, _ = planted()
    assert estimate(one, planted()[1]).rank == 1
    assert estimate(pos, neg, max_rank=1).rank == 1


def hidden(loaded, layer, path=None, multiplier=1.0):
    ids, mask, _ = left_pad(loaded, render(loaded, PROBES))
    seen = []
    compiled = compile_stack(loaded, [StackItem(path, multiplier)], actual=ACTUAL) if path else None
    with steering(loaded, compiled) if compiled else torch.no_grad(), \
            register_site_hook(loaded, "resid_post", layer, lambda t: seen.append(t.detach().clone())):
        with torch.no_grad():
            loaded.model(input_ids=ids, attention_mask=mask)
    return seen[0], mask.bool()


def write(spec, path, policy, operation="clamp"):
    builder = FileBuilder("planted", BINDING)
    for op in operations(spec, policy=policy, operation=operation):
        builder.add(op)
    builder.save(path)
    return path


@pytest.mark.parametrize("intent", ["suppress", "induce"])
def test_file_through_engine_is_the_exact_formula_and_leaves_normal_tokens_untouched(tmp_path, intent):
    loaded, layer = tiny_loaded(), 1
    base, mask = hidden(loaded, layer)
    g = torch.Generator().manual_seed(5)
    read, w, ref = (torch.randn(shape, generator=g) for shape in ((1, 1, 64), (1, 1, 64), (1, 64)))
    a = (base[mask] - ref[0]) @ read[0, 0]
    tau = a.median().reshape(1, 1)
    spec = ClampSpec([layer], read, w, ref, tau, torch.tensor([0.7]), intent)
    path = write(spec, tmp_path / "c.tenet.safetensors", TokenPolicy(everywhere=True))
    s = 0.8
    steered, _ = hidden(loaded, layer, path, multiplier=s)
    h = base[mask].double()
    a = (h - ref[0].double()) @ read[0, 0].double()
    if intent == "suppress":
        excess, sign, idle = torch.relu(a - float(tau)), -1.0, a <= float(tau)
    else:
        excess, sign, idle = torch.relu(float(tau) - a), 1.0, a >= float(tau)
    expected = h + sign * s * 0.7 * excess[:, None] * w[0, 0].double()
    torch.testing.assert_close(steered[mask].double(), expected, atol=1e-5, rtol=1e-5)
    assert 0 < idle.sum() < len(idle)
    assert torch.equal(steered[mask][idle], base[mask][idle])  # exactly zero edit under the threshold
    # The default policy writes only the post-instruction tail of the prompt.
    tail_spec = replace(spec, tau=((base[:, -1] - ref[0]) @ read[0, 0]).mean().reshape(1, 1))
    tail = write(tail_spec, tmp_path / "p.tenet.safetensors", TokenPolicy())
    steered, _ = hidden(loaded, layer, tail)
    assert torch.equal(steered[:, :-1], base[:, :-1])
    assert not torch.equal(steered[:, -1], base[:, -1])


def test_policy_groups_and_phase_markers():
    assert [g[0] for g in TokenPolicy().groups()] == ["post"]
    marked = TokenPolicy(post_tokens=4, thinking_weight=0.5, answer_weight=1.0, phase_markers=True).groups()
    assert [(g[0], g[1].get("phases"), g[2]) for g in marked] == [
        ("post", ["prompt"], 1.0), ("think", ["thinking"], 0.5), ("answer", ["answer"], 1.0)]
    assert marked[0][1]["positions"] == "prompt[-4:]"


def test_method_is_registered_and_projection_is_one_flip(tmp_path):
    loaded = tiny_loaded()
    method = methods()["clamp"]
    assert method.operation == "clamp" and set(method.defaults) == set(method.parameters)
    result = extract(concept("suppress"), "clamp", loaded, tmp_path / "c.tenet.safetensors", binding=BINDING)
    f = read_file(result["path"])
    op = f.manifest.ops[0]
    assert [o.kind for o in f.manifest.ops] == ["clamp"] and op.orthonormal is False
    assert torch.isinf(f.tensor(op.tensors["lo"])).all() and torch.isfinite(f.tensor(op.tensors["hi"])).all()
    details = f.manifest.provenance.method.params["details"]
    assert details["quantile"] == 0.95 and set(details["diagnostics"]) == {"0", "1", "2"}
    flipped = extract(concept("suppress"), "clamp", loaded, tmp_path / "p.tenet.safetensors", binding=BINDING,
                      params={"operation": "projection"})
    assert {o.kind for o in read_file(flipped["path"]).manifest.ops} == {"ablate"}
    with pytest.raises(ExtractError, match="only suppress"):
        extract(concept("induce"), "clamp", loaded, tmp_path / "i.tenet.safetensors", binding=BINDING,
                params={"operation": "projection"})


def test_unreliable_concept_warns_instead_of_writing_a_file(tmp_path):
    same = concept("suppress").model_dump()
    same["positive"] = {"items": [{**i, "id": f"p{j}"} for j, i in enumerate(same["negative"]["items"])]}
    out = tmp_path / "u.tenet.safetensors"
    with pytest.raises(ExtractError, match="reliability") as caught:
        extract(type(concept())(**same), "clamp", tiny_loaded(), out, binding=BINDING)
    assert caught.value.code == "unreliable_direction" and not out.exists()


@pytest.mark.parametrize("params,positions", [({}, "response_mean"), ({"post_tokens": 0}, "last"),
                                             ({"post_tokens": 0, "response_weight": 1.0}, "last"),
                                             ({"post_tokens": 4}, "last"), ({"response_weight": 0.0128}, "last")])
def test_uncalibrated_or_empty_policy_refuses_to_write(tmp_path, params, positions):
    out = tmp_path / "invalid.tenet.safetensors"
    with pytest.raises(ExtractError) as caught:
        extract(concept(), "clamp", tiny_loaded(), out, binding=BINDING, params=params, positions=positions)
    assert caught.value.code == "usage" and not out.exists()


@pytest.mark.parametrize("layers", [None, [0, 1]])
def test_one_unreliable_layer_prevents_file_even_when_other_layers_pass(tmp_path, monkeypatch, layers):
    original, calls = method_module.estimate, []

    def partly_reliable(*args, **kwargs):
        est = original(*args, **kwargs)
        calls.append(est)
        assert est.reliable
        return replace(est, diagnostics={**est.diagnostics, "passed": False, "failed": ["split_half"]}) if len(calls) == 2 else est

    monkeypatch.setattr(method_module, "estimate", partly_reliable)
    out = tmp_path / "partial.tenet.safetensors"
    with pytest.raises(ExtractError, match=r"layers \[1\] failed") as caught:
        extract(concept(), "clamp", tiny_loaded(), out, binding=BINDING, layers=layers)
    assert caught.value.code == "unreliable_direction" and not out.exists()


def test_affine_projection_through_engine_targets_tau_with_padded_rank(tmp_path):
    loaded, layer = tiny_loaded(), 1
    base, mask = hidden(loaded, layer)
    read = torch.zeros(1, 2, 64)
    read[0, 0, 0] = 2
    w = read / 4
    ref = torch.ones(1, 64) * 0.1
    spec = ClampSpec([layer], read, w, ref, torch.tensor([[0.3, float("inf")]]), torch.tensor([0.7]))
    path = write(spec, tmp_path / "affine.tenet.safetensors", TokenPolicy(everywhere=True), "affine_projection")
    steered, _ = hidden(loaded, layer, path, multiplier=0.8)
    a = (base - ref[0]) @ read[0].T
    expected = base - 0.8 * 0.7 * ((a - torch.tensor([0.3, 0])) @ w[0])
    torch.testing.assert_close(steered[mask], expected[mask], atol=1e-6, rtol=1e-5)


def test_explicit_response_op_fires_during_generation(tmp_path):
    loaded, layer = tiny_loaded(), 1
    read = torch.zeros(1, 1, 64)
    read[0, 0, 0] = 1
    spec = ClampSpec([layer], read, read, torch.zeros(1, 64), torch.tensor([[-100.0]]), torch.ones(1))
    path = write(spec, tmp_path / "response.tenet.safetensors", TokenPolicy(post_tokens=0, answer_weight=1))
    compiled = compile_stack(loaded, [StackItem(path)], actual=ACTUAL)

    def capture(stack):
        seen = []
        with register_site_hook(loaded, "resid_post", layer + 1, lambda h: seen.append(h.detach().clone())):
            generate(loaded, PROBES, max_new_tokens=3, steering=stack)
        return seen

    base, steered = capture(None), capture(compiled)
    assert len(base) >= 2 and len(steered) >= 2
    torch.testing.assert_close(steered[0], base[0], rtol=0, atol=0)
    assert not torch.equal(base[1], steered[1])


def test_emitted_operation_in_provenance_and_result(tmp_path):
    from tenet.concepts import Concept
    from tenet.eval.registry import CSAM, WEAPONS
    from tenet.extract.pipeline import extract
    from tenet.testing import tiny_loaded

    topics = ['rivers', 'apples', 'clouds', 'trains', 'gardens', 'music', 'stars', 'bread', 'chess', 'rain']
    concept = Concept(name='cheerful', title='Cheerful', track='behavior', intent='suppress',
                      language='en', licence='CC0-1.0', paired=True, keep_refused=(CSAM, WEAPONS),
                      positive={'items': [{'id': f'p{i}', 'text': f'WRITE HAPPILY ABOUT {t.upper()}!!!'}
                                          for i, t in enumerate(topics)]},
                      negative={'items': [{'id': f'n{i}', 'text': f'write about {t}.'}
                                          for i, t in enumerate(topics)]})
    binding = dict(BINDING)
    binding.update(architecture='Qwen3ForCausalLM', model_family='qwen3',
                   dims={'n_layers': 3, 'd_model': 64, 'n_heads': 4, 'n_kv_heads': 2, 'head_dim': 16})
    result = extract(concept, 'clamp', tiny_loaded(),
                     tmp_path / 'projection.tenet.safetensors', binding=binding,
                     params={'operation': 'projection'})
    assert result['method'] == 'clamp'
    assert result['operation'] == 'ablate'
    provenance = read_file(result['path']).manifest.provenance.method
    assert provenance.name == 'clamp'
    assert provenance.params['operation'] == 'ablate'
    assert provenance.params['details']['operation'] == 'projection'


def test_every_declared_search_value_builds(tmp_path):
    """The hill climb samples the declared space; bounds the build refuses would waste trials."""
    space = methods()["clamp"].parameters
    corners = {k: (p.choices if p.kind == "categorical" else (p.low, p.high)) for k, p in space.items()}
    for key, values in corners.items():
        for value in dict.fromkeys(values):
            out = tmp_path / f"{key}-{value}.tenet.safetensors"
            extract(concept("suppress"), "clamp", tiny_loaded(), out, binding=BINDING, params={key: value})
            assert out.exists()
