"""The vLLM table kernel against the Transformers reference, on the tiny models (CPU)."""

import pytest
import torch

from tenet.engine.sites import register_site_hook
from tenet.engine.steer import SteerError, compile_stack, steering
from tenet.format import build as B
from tenet.format.binding import actual_binding
from tenet.format.io import read_file
from tenet.serve.vllm.tables import Capacity, Tables, check_file, fill_factors, group_factor, lower
from tenet.testing import tiny_loaded

D, P, T = 64, 6, 10
LOCATIONS = [("resid_pre", 0), ("resid_post", 0), ("resid_post", 1), ("resid_post", 2)]


def rand(*shape, seed=0):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed))


def rows(k, seed):
    return torch.linalg.qr(rand(D, k, seed=seed))[0].T.contiguous()


OPS = {
    "push": lambda: B.additive("push", [1], 2 * rand(1, D, seed=1), unit="abs",
                             strength={"default": 1.0, "min": 0.0, "max": 2.0},
                             apply={"positions": "generated[*]"},
                             schedule={"type": "exp_decay", "half_life": 2.0, "floor": 0.25}),
    "erase": lambda: B.directional_ablation("erase", [0], rows(1, 2), ref_mean=0.1 * rand(1, D, seed=3),
                                          write=0.5 * rand(1, D, seed=4)),
    "pin": lambda: B.clamp("pin", [1], rows(2, 5)[None], torch.full((1, 2), -0.1), torch.full((1, 2), 0.1),
                         apply={"positions": "prompt[*]"}, strength={"default": 1.0, "min": 0.0}),
    "set": lambda: B.affine("set", [2], rows(1, 6)[None], torch.zeros(1, 1, D), torch.full((1, 1), 1.5)),
    "front": lambda: B.additive("front", [0], rand(1, D, seed=7), unit="abs", site="resid_pre",
                              apply={"positions": "prompt[-1]+1"}),
}


def make_files(loaded, tmp_path, monkeypatch, names=tuple(OPS)):
    """Save the tiny base, bind to it and write one file per op; return (actual, binding, dir)."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    for part in (loaded.model, loaded.tokenizer):
        part.save_pretrained(tmp_path / "base")
    loaded.model.config._name_or_path = str(tmp_path / "base")
    actual = actual_binding(loaded)
    binding = {k: getattr(actual, k) for k in ("weights_digest", "tokenizer_digest",
               "chat_template_digest", "dims", "source", "architecture", "model_family")}
    (directory := tmp_path / "files").mkdir()
    for name in names:
        B.FileBuilder(name, binding).add(OPS[name]()).save(directory / f"{name}.tenet.safetensors")
    return actual, binding, directory


@pytest.mark.parametrize("family", ["qwen3", "qwen3_5"])
def test_mixed_batch_rows_match_each_row_alone(tmp_path, monkeypatch, family):
    """Different stacks in one batch, on shuffled slots: each row equals its stack alone."""
    loaded = tiny_loaded(family)
    actual, _, files = make_files(loaded, tmp_path, monkeypatch)
    path = {n: files / f"{n}.tenet.safetensors" for n in OPS}
    stacks = [["push"], None, ["pin", "set"], ["erase", "push", "front"], ["set"]]
    compiled = [s and compile_stack(loaded, [path[n] for n in s], actual=actual) for s in stacks]
    capacity = Capacity(LOCATIONS, D, slots=6)
    tables, slots = Tables(capacity, "cpu", 64), [3, 0, 1, 5, 2]
    lowered = [c and lower(c, capacity) for c in compiled]
    for slot, low in [(s, low) for s, low in zip(slots, lowered) if low]:
        tables.put(slot, low)
    fill_factors(tables.factor[: len(stacks) * T],
                 [(r * T, T, 0, P, slots[r], low) for r, low in enumerate(lowered) if low], capacity.groups)
    text = ["abcdefghij", "klmnopqrst", "uvwxyzabcd", "0123456789", "ABCDEFGHIJ"]
    ids = torch.tensor([loaded.tokenizer.encode(t) for t in text])
    assert ids.shape == (len(stacks), T)

    def hook(i):
        def fn(h):
            flat = h.reshape(-1, D)
            return (flat.float() + tables.delta(i, flat)).reshape(h.shape).to(h.dtype)
        return fn

    handles = [register_site_hook(loaded, s, n, hook(i)) for i, (s, n) in enumerate(capacity.locations)]
    with torch.no_grad():
        batched = loaded.model(input_ids=ids).logits
        for handle in handles:
            handle.remove()
        plain = loaded.model(input_ids=ids).logits
        for r, c in enumerate(compiled):
            if c is None:
                assert torch.equal(batched[r], plain[r])
                continue
            with steering(loaded, c, prompt_lengths=[P]):
                alone = loaded.model(input_ids=ids[r : r + 1]).logits[0]
            assert (alone - plain[r]).abs().max() > 1e-3, "the stack must change this row"
            torch.testing.assert_close(batched[r], alone, atol=2e-5, rtol=2e-5)
    x = 50 * rand(len(stacks) * T, D, seed=9)
    i = tables.index["resid_post", 1]
    assert not tables.delta(i, x)[T : 2 * T].any()  # the unsteered row gets an exact zero
    for slot in slots[2:]:
        tables.put(slot, None)
    assert tables.delta(i, x)[:T].any() and not tables.delta(i, x)[T:].any()  # cleared slots


def test_chunked_positions_give_the_same_factors(tmp_path, monkeypatch):
    loaded = tiny_loaded()
    actual, _, files = make_files(loaded, tmp_path, monkeypatch)
    compiled = compile_stack(loaded, [files / f"{n}.tenet.safetensors" for n in ("push", "pin", "front")],
                             actual=actual)
    for key in lower(compiled, Capacity(LOCATIONS, D)).groups:
        whole = group_factor(key, P, 0, 12)
        chunks = torch.cat([group_factor(key, P, a, b - a) for a, b in ((0, 4), (4, 7), (7, 8), (8, 12))])
        assert torch.equal(whole, chunks) and whole.any()


def test_unsupported_ops_and_capacity_are_refused_by_name(tmp_path, monkeypatch):
    loaded = tiny_loaded()
    actual, binding, files = make_files(loaded, tmp_path, monkeypatch, names=("pin", "set"))
    for name, operation in (("gate", B.conditional_gate(OPS["push"](), "g", rand(D, seed=8))),
                            ("heads", B.attention_head("heads", [1], rand(1, 4, 16), torch.ones(1, 4, dtype=torch.uint8))),
                            ("live", B.additive("live", [1], rand(1, D), unit="resid_norm_rel_live"))):
        B.FileBuilder(name, binding).add(operation).save(tmp_path / f"{name}.tenet.safetensors")
        with pytest.raises(SteerError, match="unsupported_by_vllm"):
            check_file(read_file(tmp_path / f"{name}.tenet.safetensors"))
    compiled = compile_stack(loaded, [files / "pin.tenet.safetensors", files / "set.tenet.safetensors"],
                             actual=actual)
    for capacity, message in ((Capacity(LOCATIONS[:2], D), "not a steerable location"),
                              (Capacity(LOCATIONS, D, rank=1), "has rank 2"),
                              (Capacity(LOCATIONS, D, groups=1), "position groups")):
        with pytest.raises(SteerError, match=message):
            lower(compiled, capacity)


def test_vllm_refuses_unsteered_prompt_before_lowering(tmp_path, monkeypatch):
    loaded = tiny_loaded()
    actual, binding, _ = make_files(loaded, tmp_path, monkeypatch, names=())
    operation = B.conditional_gate(OPS["front"](), "g", rand(D), layer=2,
                                   read="unsteered_prompt")
    path = tmp_path / "gated.tenet.safetensors"
    B.FileBuilder("gated", binding).add(operation).save(path)
    with pytest.raises(SteerError, match="unsupported_gate_read") as exc:
        check_file(read_file(path))
    assert exc.value.code == "unsupported_gate_read"
    compiled = compile_stack(loaded, [path], actual=actual)
    with pytest.raises(SteerError, match="unsupported_gate_read"):
        lower(compiled, Capacity(LOCATIONS, D))



def test_worker_steps_reuse_padding_chunking_and_residual(tmp_path, monkeypatch):
    from types import SimpleNamespace as NS

    from tenet.serve.vllm import runtime
    from tenet.serve.vllm.tables import Config, payload

    loaded = tiny_loaded()
    actual, _, files = make_files(loaded, tmp_path, monkeypatch)
    from tenet.engine import models
    monkeypatch.setitem(models.MODELS, loaded.spec.name, loaded.spec)
    config = Config(loaded.spec.name, str(tmp_path / "base"), str(files), Capacity(LOCATIONS, D, slots=2))
    vc = NS(parallel_config=NS(tensor_parallel_size=1, pipeline_parallel_size=1), speculative_config=None,
            model_config=NS(enforce_eager=True), scheduler_config=NS(max_num_batched_tokens=32, max_num_seqs=1))
    worker = runtime.Worker(config, vc, "cpu")
    monkeypatch.setattr(runtime, "STATE", worker)
    compiled = {}
    for name in ("push", "erase", "front"):
        f = read_file(files / f"{name}.tenet.safetensors")
        text = payload([(f"{name}.tenet.safetensors", f.digests.behavior_digest, 1)])
        worker.add(name, NS(extra_args={"tenet": text}), P)
        compiled[name] = compile_stack(loaded, [f], actual=actual)
    ids = torch.tensor([loaded.tokenizer.encode("abcdefghij")])
    with torch.no_grad():
        for name, start, count, residual_present in [("push", 0, 4, False), ("push", 4, 6, True),
                                                     ("erase", 0, T, True), ("front", 0, T, False),
                                                     (None, 0, T, True), (None, 0, T, False)]:
            batch = NS(req_ids=["plain", name or "also-plain"], query_start_loc_np=[0, 2],
                       num_scheduled_tokens=[2, count], num_computed_tokens_np=[0, start],
                       num_tokens_after_padding=count + 5)
            worker.prepare(batch)
            assert not worker.tables.factor[:2].any()
            assert not worker.tables.factor[count + 2:count + 5].any()
            def hook(site, layer, start=start, count=count, residual_present=residual_present):
                def apply(h):
                    flat = torch.cat([h.new_zeros(2, D), h.reshape(-1, D)[start:start + count],
                                      h.new_zeros(3, D)])
                    hidden, residual = (flat * 0.25, flat * 0.75) if residual_present else (flat, None)
                    a, b = runtime._steer(site, layer, hidden, residual)
                    out = h.clone().reshape(-1, D)
                    edited = a if b is None else a + b
                    assert not edited[:2].any() and not edited[-3:].any()
                    out[start:start + count] = edited[2:-3]
                    return out.reshape(h.shape)
                return apply
            handles = [register_site_hook(loaded, s, n, hook(s, n)) for s, n in LOCATIONS]
            got = loaded.model(input_ids=ids).logits
            for handle in handles:
                handle.remove()
            # Restrict the reference's masks to this chunk; run the full sequence for causal context.
            from copy import deepcopy
            from dataclasses import replace
            ref = deepcopy(compiled[name]) if name else compile_stack(loaded, [], actual=actual)
            class Chunk:
                def __init__(self, selector):
                    self.selector = selector

                def mask(self, prompt_len, total, *, device=None, start=start, count=count):
                    mask = self.selector.mask(prompt_len, total, device=device)
                    mask[:start], mask[start + count:] = False, False
                    return mask
            for ops in ref.plan.values():
                for i, op in enumerate(ops):
                    ops[i] = replace(op, mask_key=replace(op.mask_key, selector=Chunk(op.mask_key.selector)))
            with steering(loaded, ref, prompt_lengths=[P]):
                expected = loaded.model(input_ids=ids).logits
            torch.testing.assert_close(got, expected, atol=2e-5, rtol=2e-5)
        assert not worker.tables.factor.any()

    worker.requests.pop("push", None)  # vLLM removes and re-adds on preemption
    worker.add("push", NS(extra_args={"tenet": next(t for t in worker.lowered if "push" in t)}), P)
    with pytest.raises(AssertionError, match="original prompt length"):
        worker.add("push", NS(extra_args={"tenet": next(t for t in worker.lowered if "push" in t)}), P + 1)

    vc.scheduler_config.max_num_seqs = 2
    with pytest.raises(RuntimeError, match="table slots"):
        runtime.Worker(config, vc, "cpu")
