"""Clamp refinement on the tiny model with benign stand-ins (loud versus plain requests).

The planted behavior is the log-odds of the base model's own top first tokens on the loud
prompts; the retain set is the plain prompts.
"""

import json
from dataclasses import replace

import pytest
import torch

from tenet.engine.generate import left_pad, render
from tenet.engine.sites import register_site_hook
from tenet.extract.estimate import estimate
from tenet.extract.methods.clamp import TokenPolicy, spec_from, thresholds
from tenet.extract.refine import RefineConfig, Refiner, token_log_odds
from tenet.testing import tiny_loaded
from tests.extract.test_pipeline import TOPICS

LOUD = [f"WRITE HAPPILY ABOUT {t.upper()}!!!" for t in TOPICS]
PLAIN = [f"write about {t}." for t in TOPICS]
LAYERS = (1, 2)


def last_rows(loaded, prompts):
    ids, mask, _ = left_pad(loaded, render(loaded, prompts))
    seen = {}
    hooks = [register_site_hook(loaded, "resid_post", layer, lambda t, layer=layer: seen.__setitem__(layer, t[:, -1]))
             for layer in LAYERS]
    with torch.no_grad():
        logits = loaded.model(input_ids=ids, attention_mask=mask).logits[:, -1]
    for h in hooks:
        h.remove()
    return seen, logits


def problem(config):
    loaded = tiny_loaded()
    pos, logits = last_rows(loaded, LOUD)
    neg, _ = last_rows(loaded, PLAIN)
    estimates = {layer: estimate(pos[layer], neg[layer], max_rank=1) for layer in LAYERS}
    taus = {layer: thresholds(e, neg[layer], pos[layer]) for layer, e in estimates.items()}
    spec = spec_from(estimates, taus, "suppress")
    behavior = token_log_odds(logits.mean(0).topk(3).indices.tolist())
    return Refiner(loaded, spec, behavior_prompts=LOUD, retain_prompts=PLAIN[:6], hold_prompts=PLAIN[6:],
                   behavior_loss=behavior, policy=TokenPolicy(answer_weight=1.0), config=config)


def test_refinement_lowers_behavior_loss_within_the_retain_budget(tmp_path):
    refiner = problem(RefineConfig(steps=12, batch_size=4, max_new_tokens=6))
    before = refiner.evaluate()
    spec, trace = refiner.run(tmp_path)
    after = refiner.evaluate()
    budget = 0.05  # nats per token, mean over the base model's own continuations
    assert after["behavior"] < before["behavior"] - 0.5
    assert after["retain"] < min(budget, before["retain"]) and after["hold"] < budget
    assert len(trace) == 12 and {"behavior", "retain", "hold", "l1", "trust", "loss", "lr"} <= set(trace[0])
    saved = json.loads((tmp_path / "trace.json").read_text())
    assert saved["trace"] == trace and saved["config"]["steps"] == 12
    assert spec.layers == list(LAYERS) and not torch.equal(spec.write, refiner.init.write)
    assert all(p.grad is None for p in refiner.loaded.model.parameters())  # the base stays frozen


def test_chunked_evaluation_matches_one_batch():
    # A whole set in one forward ran out of memory on a 4B model; chunks must weigh as one batch.
    refiner = problem(RefineConfig(max_new_tokens=6))
    whole = refiner.evaluate(batch_size=len(LOUD))
    chunked = refiner.evaluate(batch_size=4)
    for key in ("behavior", "retain", "hold", "loss"):
        assert chunked[key] == pytest.approx(whole[key], rel=1e-4, abs=1e-6)


def test_interrupted_run_resumes_to_the_same_result(tmp_path, monkeypatch):
    config = RefineConfig(steps=4, batch_size=3, checkpoint_every=2, max_new_tokens=4)
    whole, trace = problem(config).run(tmp_path / "whole")
    interrupted = problem(config)
    calls = {"n": 0}
    original = interrupted._losses

    def failing(picks):
        calls["n"] += 1
        if calls["n"] == 3:
            raise KeyboardInterrupt
        return original(picks)

    monkeypatch.setattr(interrupted, "_losses", failing)
    with pytest.raises(KeyboardInterrupt):
        interrupted.run(tmp_path / "split")
    resumed, resumed_trace = problem(config).run(tmp_path / "split")
    assert [t["step"] for t in resumed_trace] == [1, 2, 3, 4]
    torch.testing.assert_close(resumed.write, whole.write)
    torch.testing.assert_close(resumed.tau, whole.tau)
    with pytest.raises(ValueError, match="other settings"):
        problem(RefineConfig(steps=5, batch_size=3, max_new_tokens=4)).run(tmp_path / "split")


def test_resume_rejects_changed_initialization_data_and_loss(tmp_path):
    config = RefineConfig(steps=1, max_new_tokens=2)
    problem(config).run(tmp_path)
    for name in ("read", "write", "tau", "weight", "ref_mean"):
        changed = problem(config)
        changed.init = replace(changed.init, **{name: getattr(changed.init, name) + 0.01})
        with pytest.raises(ValueError, match="other settings"):
            changed.run(tmp_path)
    for name in ("behavior", "retain", "hold"):
        changed = problem(config)
        changed.sets[name][0] = "Describe a blue garden."
        with pytest.raises(ValueError, match="other settings"):
            changed.run(tmp_path)
    changed = problem(config)
    changed.behavior_loss_id = {"token_ids": [1], "increase": False}
    with pytest.raises(ValueError, match="other settings"):
        changed.run(tmp_path)


def test_token_loss_intent_is_checked_and_custom_loss_requires_identity():
    ref = problem(RefineConfig(steps=1, max_new_tokens=2))
    args = dict(behavior_prompts=LOUD, retain_prompts=PLAIN, continuations=ref.continuations)
    for intent in ("suppress", "induce"):
        spec = replace(ref.init, intent=intent)
        with pytest.raises(ValueError, match="direction"):
            Refiner(ref.loaded, spec, behavior_loss=token_log_odds([1], increase=intent == "suppress"), **args)
        Refiner(ref.loaded, spec, behavior_loss=token_log_odds([1], increase=intent == "induce"), **args)
    with pytest.raises(ValueError, match="behavior_loss_id"):
        Refiner(ref.loaded, ref.init, behavior_loss=lambda logits: logits.mean(), **args)


def test_layer_weights_cannot_cross_zero_during_refinement(tmp_path):
    ref = problem(RefineConfig(steps=2, max_new_tokens=2, lr_scalars=2, rho=1e4))
    with torch.no_grad():
        ref.params.weight.fill_(0.001)
    spec, _ = ref.run(tmp_path)
    assert (spec.weight >= 0).all() and (spec.weight == 0).any()
