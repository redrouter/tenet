"""Steering files applied on the tiny models. Every file here is a benign random stand-in."""

import json
import sys
import types
from contextlib import nullcontext
from dataclasses import dataclass

import pytest
import torch

from tenet.engine.generate import generate, left_pad, render
from tenet.engine.session import role_spans
from tenet.engine.sites import register_site_hook
from tenet.engine.steer import StackItem, SteerError, compile_stack, steering
from tenet.format import container as ct
from tenet.format import read_file, write_file
from tenet.format.validate import Finding
from tenet.ops.gates import cast_cosine_score
from tenet.ops.phases import PhaseError
from tenet.testing import tiny_loaded

ZERO, OTHER = "sha256:" + "0" * 64, "sha256:" + "1" * 64  # placeholders, not real model digests
D = 64
PROMPTS = ["Name a fruit.", "Write a short poem about rivers.", "Hi"]
ROLES = {"add": ["vector"], "ablate": ["basis", "alpha"], "affine": ["basis", "A", "c"],
         "clamp": ["basis", "lo", "hi"], "head_add": ["vector", "head_mask"]}


@dataclass
class FakeActual:
    weights_digest: str = ZERO
    tokenizer_digest: str = ZERO
    chat_template_digest: str | None = None


@pytest.fixture(autouse=True)
def binding(monkeypatch):
    """A test double for tenet.format.binding (the binding is tested separately)."""

    def verify(declared, actual):
        return [Finding("binding_mismatch", "error", f"binding.{k}", "differs")
                for k in ("weights_digest", "tokenizer_digest") if getattr(declared, k) != getattr(actual, k)]

    module = types.ModuleType("tenet.format.binding")
    module.verify_binding, module.actual_binding = verify, lambda loaded: FakeActual()
    monkeypatch.setitem(sys.modules, "tenet.format.binding", module)


def rand(*shape, seed=0):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed))


def unit_rows(k=1, seed=0):
    return torch.linalg.qr(rand(D, k, seed=seed))[0].T.contiguous()


def op(oid, kind="add", site="resid_post", layers=(1,), **kw):
    d = {"id": oid, "kind": kind, "site": site, "layers": list(layers),
         "tensors": {r: f"op.{oid}.{r}" for r in ROLES[kind] + kw.pop("extra", [])}, **kw}
    if kind in ("ablate", "affine", "clamp"):
        d.setdefault("rank", 1)
    if kind == "add":
        d.setdefault("strength", {"unit": "abs"})
    return d


def write(path, ops, tensors, *, gates=(), markers=None, weights=ZERO, name="f", roles=False, heads=(4, 16)):
    manifest = {"name": name, "ops": ops, "gates": list(gates), "binding": {
        "architecture": "Qwen3ForCausalLM", "model_family": "qwen3", "weights_digest": weights,
        "tokenizer_digest": ZERO, "source": {"hf_repo": "local/tiny-qwen3", "revision": "none"},
        "dims": {"n_layers": 3, "d_model": D, "n_heads": heads[0], "n_kv_heads": 2, "head_dim": heads[1]}}}
    if markers:
        manifest["phases"] = {"markers": markers, **({"roles": "template_spans"} if roles else {})}
        manifest["binding"]["chat_template_digest"] = ZERO
    file = path / f"{name}.tenet.safetensors"
    write_file(file, manifest, tensors)
    return file


def add_file(tmp_path, name="f", v=None, median=None, **kw):
    v = rand(D, seed=1) if v is None else v
    extra = {} if median is None else {"info.resid_norm_median": torch.full((3,), median)}
    return write(tmp_path, [op("push", **kw)], {"op.push.vector": v[None], **extra}, name=name)


def markers(loaded):
    m = loaded.adapter.markers(loaded.tokenizer)
    return {"think_open": m.think_open, "think_close": m.think_close,
            "turn_open": m.turn_open, "turn_close": m.turn_close}


def forward(loaded, compiled, texts, site="resid_post", layer=1):
    """Logits, the activation at the site after steering, and the attention mask."""
    ids, mask, _ = left_pad(loaded, render(loaded, texts))
    seen = []
    with (nullcontext() if compiled is None else steering(loaded, compiled)), \
            register_site_hook(loaded, site, layer, lambda t: seen.append(t.detach().clone())):
        logits = loaded.model(input_ids=ids, attention_mask=mask).logits
    return logits, seen[0], mask.bool()


def run(loaded, compiled, prompt, gen, *, cached, site="resid_post", layer=1, **kw):
    """One request of ``prompt`` then ``gen`` token ids, cached (one step per token) or as a
    single uncached pass; returns logits and the site activation per position."""
    seen, logits = [], []
    ctx = nullcontext() if compiled is None else steering(
        loaded, compiled, prompt_lengths=None if cached else [len(prompt)], **kw)
    with ctx, register_site_hook(loaded, site, layer, lambda t: seen.append(t.detach().clone())):
        if not cached:
            logits.append(loaded.model(torch.tensor([prompt + gen])).logits)
        else:
            out = loaded.model(torch.tensor([prompt]), use_cache=True)
            logits.append(out.logits)
            for token in gen:
                out = loaded.model(torch.tensor([[token]]), cache=out.cache, use_cache=True)
                logits.append(out.logits)
    return torch.cat(logits, 1)[0], torch.cat(seen, 1)[0]


def prompt_and_gen(loaded, gen_text="abcdef", thinking=False):
    tok = loaded.tokenizer
    prompt = tok.encode(render(loaded, ["Hi"], thinking=thinking)[0], add_special_tokens=False)
    return prompt, tok.encode(gen_text, add_special_tokens=False)


def full_prompt_gate(tmp_path, threshold=None, *, function="step", **gate_options):
    from tenet.extract.pipeline import ablation
    from tenet.format.build import conditional_gate

    operations = ablation("full", unit_rows()[None].expand(3, 1, D), [0, 1, 2], 3)
    if threshold is not None:
        operations = [conditional_gate(o, "hold", .05 * rand(D, seed=2), layer=1,
                      read="unsteered_prompt", threshold=threshold, function=function,
                      sharpness=1.0 if function == "sigmoid" else None, **gate_options)
                      for o in operations]
    return write(tmp_path, [o.op.model_dump() for o in operations],
                 {k: t for o in operations for k, t in o.tensors.items()},
                 gates=operations[0].gates, name="full")


@pytest.mark.parametrize("family", ["qwen3", "qwen3_5"])
@pytest.mark.parametrize("invert", [False, True])
def test_full_stack_prompt_gate_open_closed_and_strength(tmp_path, family, invert):
    loaded = tiny_loaded(family)
    ids = torch.tensor([loaded.tokenizer.encode("Name a fruit.")])
    with torch.no_grad():
        stock = loaded.model(ids).logits
        for strength in (.4, 1.):
            plain = compile_stack(loaded, [StackItem(full_prompt_gate(tmp_path), strength)])
            with steering(loaded, plain):
                ungated = loaded.model(ids).logits
            assert not torch.allclose(stock, ungated)
            for threshold, expected in ((-1e6, stock if invert else ungated),
                                        (1e6, ungated if invert else stock)):
                compiled = compile_stack(loaded, [StackItem(full_prompt_gate(tmp_path, threshold, invert=invert), strength)])
                with steering(loaded, compiled):
                    actual = loaded.model(ids).logits
                torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("family", ["qwen3", "qwen3_5"])
def test_prompt_gate_generate_matches_stock_and_ungated(tmp_path, family):
    loaded = tiny_loaded(family)
    prompts = ["Hello there", "Hi"]
    stock = generate(loaded, prompts, max_new_tokens=4, return_logits=True)
    plain = compile_stack(loaded, [full_prompt_gate(tmp_path)])
    ungated = generate(loaded, prompts, max_new_tokens=4, return_logits=True, steering=plain)
    for threshold, expected in ((1e6, stock), (-1e6, ungated)):
        compiled = compile_stack(loaded, [full_prompt_gate(tmp_path, threshold)])
        actual = generate(loaded, prompts, max_new_tokens=4, return_logits=True, steering=compiled)
        assert actual.token_ids == expected.token_ids
        for a, b in zip(actual.logits, expected.logits):
            torch.testing.assert_close(a, b, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("family", ["qwen3", "qwen3_5"])
@pytest.mark.parametrize("kind", ["linear_probe", "cast_cosine"])
def test_unsteered_read_matches_stock_at_every_strength(tmp_path, family, kind):
    loaded = tiny_loaded(family)
    ids = torch.tensor([loaded.tokenizer.encode("Write a poem.")])
    seen, values = [], []
    with torch.no_grad(), register_site_hook(loaded, "resid_post", 1, lambda h: seen.append(h.clone())):
        loaded.model(ids)
    pooled = seen[0][0].mean(0)
    score = pooled @ (.05 * rand(D, seed=2)) if kind == "linear_probe" else cast_cosine_score(pooled, .05 * rand(D, seed=2))
    expected = torch.sigmoid(score)
    for strength in (0., .3, 1.):
        file = full_prompt_gate(tmp_path, 0., function="sigmoid", kind=kind)
        compiled = compile_stack(loaded, [StackItem(file, strength)])
        with torch.no_grad(), steering(loaded, compiled) as session:
            loaded.model(ids)
            values.append(session.rows[0].gates[0, "hold"])
        torch.testing.assert_close(values[-1], expected)
    assert all(torch.equal(values[0], v) for v in values)


@pytest.mark.parametrize("family", ["qwen3", "qwen3_5"])
def test_prompt_read_cached_decoding_matches_uncached_and_runs_once(tmp_path, family):
    loaded = tiny_loaded(family)
    compiled = compile_stack(loaded, [full_prompt_gate(tmp_path, 0., function="sigmoid")])
    prompt, gen = prompt_and_gen(loaded, gen_text="abc")
    calls = []
    handle = loaded.model.register_forward_pre_hook(lambda *args: calls.append(1))
    with torch.no_grad(), steering(loaded, compiled) as session:
        out = loaded.model(torch.tensor([prompt]), use_cache=True)
        chunks = [out.logits]
        value = session.rows[0].gates[0, "hold"].clone()
        for token in gen:
            out = loaded.model(torch.tensor([[token]]), cache=out.cache, use_cache=True)
            chunks.append(out.logits)
            assert torch.equal(session.rows[0].gates[0, "hold"], value)
    assert len(calls) == 2 + len(gen)  # exactly one additional prompt-only call
    handle.remove()
    with torch.no_grad(), steering(loaded, compiled, prompt_lengths=[len(prompt)]) as session:
        whole = loaded.model(torch.tensor([prompt + gen])).logits
        torch.testing.assert_close(session.rows[0].gates[0, "hold"], value)
    torch.testing.assert_close(torch.cat(chunks, 1), whole, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("family", ["qwen3", "qwen3_5"])
def test_prompt_read_padded_cached_batch_matches_uncached(tmp_path, family):
    loaded = tiny_loaded(family)
    compiled = compile_stack(loaded, [full_prompt_gate(tmp_path, 0., function="sigmoid")])
    ids, mask, lengths = left_pad(loaded, ["Hello", "Hi"])
    gen = torch.tensor([[4, 5], [6, 7]])
    with torch.no_grad(), steering(loaded, compiled) as session:
        out = loaded.model(input_ids=ids, attention_mask=mask, use_cache=True)
        chunks = [out.logits]
        values = [row.gates[0, "hold"].clone() for row in session.rows]
        for token in gen.unbind(1):
            mask = torch.cat([mask, torch.ones(2, 1, dtype=mask.dtype)], 1)
            out = loaded.model(input_ids=token[:, None], attention_mask=mask, cache=out.cache, use_cache=True)
            chunks.append(out.logits)
            assert all(torch.equal(row.gates[0, "hold"], value) for row, value in zip(session.rows, values))
    with torch.no_grad(), steering(loaded, compiled, prompt_lengths=lengths) as session:
        whole = loaded.model(input_ids=torch.cat([ids, gen], 1), attention_mask=mask).logits
        for row, value in zip(session.rows, values):
            torch.testing.assert_close(row.gates[0, "hold"], value)
    torch.testing.assert_close(torch.cat(chunks, 1), whole, atol=2e-5, rtol=2e-5)


def test_mixed_gate_reads_and_conflicts_in_both_stack_orders(tmp_path):
    loaded = tiny_loaded()
    w = .05 * rand(D, seed=2)
    gate = {**GATE, "layer": 1, "fn": {"type": "sigmoid", "sharpness": 1.0}}
    a = write(tmp_path, [op("a", layers=(0,), gate={"id": "g"})],
              {"op.a.vector": rand(1, D), "gate.g.w": w},
              gates=[{**gate, "read": "unsteered_prompt"}], name="a")
    b = write(tmp_path, [op("b", layers=(2,), gate={"id": "g"})],
              {"op.b.vector": rand(1, D, seed=1), "gate.g.w": w}, gates=[gate], name="b")
    stock = forward(loaded, None, ["Hi"])[1]
    after_a = forward(loaded, compile_stack(loaded, [a]), ["Hi"])[1]
    expected = [torch.sigmoid(h[0].mean(0) @ w) for h in (stock, after_a)]
    assert not torch.allclose(*expected)
    ids, mask, _ = left_pad(loaded, render(loaded, ["Hi"]))
    for files in ([a, b], [b, a]):
        compiled = compile_stack(loaded, files)
        conflicts = [c for c in compiled.report["conflicts"] if c["check"] == "gate_perturbed"]
        assert len(conflicts) == 1  # only the site-read gate can be perturbed
        with torch.no_grad(), steering(loaded, compiled) as session:
            loaded.model(input_ids=ids, attention_mask=mask)
            for file, value in zip((a, b), expected):
                torch.testing.assert_close(session.rows[0].gates[files.index(file), "g"], value)


def test_stacked_reads_see_stock_and_writes_keep_file_order(tmp_path):
    loaded = tiny_loaded()
    files = []
    for i, (scale, offset) in enumerate(((1., 2.), (2., 0.))):
        u = unit_rows()[None]
        files.append(write(tmp_path, [op("a", "affine", tensors={
            "basis": "op.a.basis", "A": "op.a.A", "c": "op.a.c"}, gate={"id": "g"})],
            {"op.a.basis": u, "op.a.A": scale * u, "op.a.c": torch.tensor([[offset]]),
             "gate.g.w": .01 * rand(D, seed=2)}, gates=[{**GATE, "layer": 2,
                "read": "unsteered_prompt", "fn": {"type": "sigmoid", "sharpness": 1.0}}], name=f"s{i}"))
    ids = torch.tensor([loaded.tokenizer.encode("Hi")])
    stock = []
    with torch.no_grad(), register_site_hook(loaded, "resid_post", 2, lambda h: stock.append(h.clone())):
        loaded.model(ids)
    expected = torch.sigmoid(stock[0][0].mean(0) @ (.01 * rand(D, seed=2)))
    outputs, values = [], []
    for ordered in (files, files[::-1]):
        compiled = compile_stack(loaded, ordered)
        assert not any(c["check"] == "gate_perturbed" for c in compiled.report["conflicts"])
        with torch.no_grad(), steering(loaded, compiled) as session:
            outputs.append(loaded.model(ids).logits)
            values.append([v.clone() for v in session.rows[0].gates.values()])
    assert all(torch.equal(values[0][0], v) for row in values for v in row)
    torch.testing.assert_close(values[0][0], expected)
    assert .1 < values[0][0] < .9
    assert not torch.allclose(*outputs)


def test_prompt_reads_isolate_batch_rows_and_reset(tmp_path):
    loaded = tiny_loaded()
    compiled = compile_stack(loaded, [full_prompt_gate(tmp_path, 0., function="sigmoid")])
    ids, mask, lengths = left_pad(loaded, ["Hello", "Hi"])
    with torch.no_grad(), steering(loaded, [compiled, None]) as session:
        mixed = loaded.model(input_ids=ids, attention_mask=mask).logits
        first = session.rows[0].gates[0, "hold"].clone()
        session.expect([1, 1])
        loaded.model(input_ids=ids, attention_mask=mask)
        assert not torch.equal(first, session.rows[0].gates[0, "hold"])
    with torch.no_grad(), steering(loaded, compiled):
        alone = loaded.model(ids[:1]).logits
    torch.testing.assert_close(mixed[0], alone[0])
    with torch.no_grad():
        stock = loaded.model(input_ids=ids, attention_mask=mask).logits
    torch.testing.assert_close(mixed[1], stock[1])


@pytest.mark.parametrize("family", ["qwen3", "qwen3_5"])
@torch.no_grad()
def test_prompt_read_only_prefills_rows_with_read_gates(tmp_path, family):
    loaded = tiny_loaded(family)
    plain = compile_stack(loaded, [full_prompt_gate(tmp_path)])
    a = compile_stack(loaded, [full_prompt_gate(tmp_path, 0., function="sigmoid")])
    b = compile_stack(loaded, [full_prompt_gate(tmp_path, 1., function="sigmoid")])
    stacks = [None, a, plain, b, a]
    ids = torch.arange(1, 26).reshape(5, 5)
    mask = torch.ones_like(ids)
    mask[1, 0] = 0
    lengths = [5, 2, 5, 4, 3]
    positions = (mask.cumsum(1) - 1).clamp_min(0) + torch.arange(5)[:, None]
    if family == "qwen3_5":
        positions = positions.expand(4, -1, -1)
    inputs = dict(input_ids=ids, attention_mask=mask, position_ids=positions,
                  token_type_ids=ids % 2, cache_position=torch.arange(ids.shape[1]))
    stock = []
    with register_site_hook(loaded, "resid_post", 1, lambda h: stock.append(h.clone())):
        loaded.model(**inputs)
    reads = []

    def observe(module, args, kwargs):
        if session.pre_read:
            reads.append(kwargs)

    with steering(loaded, stacks, prompt_lengths=lengths) as session:
        with loaded.model.register_forward_pre_hook(observe, with_kwargs=True):
            loaded.model(**inputs)

    read, = reads
    selected = [1, 3, 4]
    assert torch.equal(read["input_ids"], ids[selected, :4])
    assert torch.equal(read["attention_mask"], torch.tensor([[0, 1, 1, 0], [1, 1, 1, 1], [1, 1, 1, 0]]))
    assert torch.equal(read["position_ids"], positions[..., selected, :4])
    assert torch.equal(read["token_type_ids"], inputs["token_type_ids"][selected, :4])
    assert torch.equal(read["cache_position"], torch.arange(4))
    assert not session.rows[0].gates and not session.rows[2].gates
    for group, rows, threshold in ((0, [1, 4], 0.), (2, [3], 1.)):
        for i, r in enumerate(rows):
            prompt = stock[0][r, mask[r].bool()][:lengths[r]]
            expected = torch.sigmoid(prompt.mean(0) @ (.05 * rand(D, seed=2)) - threshold)
            torch.testing.assert_close(session.rows[r].gates[0, "hold"], expected)
            torch.testing.assert_close(session.gate_values[group, (0, "hold")][i], expected * mask[r])


def test_unsteered_prompt_refuses_unsupported_inputs_and_cleans_up(tmp_path):
    loaded = tiny_loaded()
    compiled = compile_stack(loaded, [full_prompt_gate(tmp_path, 0.)])
    ids = torch.tensor([[1, 2]])
    with steering(loaded, compiled):
        with pytest.raises(SteerError, match="unsupported_gate_read_inputs"):
            loaded.model(ids, inputs_embeds=loaded.model.get_input_embeddings()(ids))
        with pytest.raises(SteerError, match="unsupported_gate_read_inputs"):
            loaded.model(ids, mm_encoder_outputs={"payload": torch.ones(1)})
        with pytest.raises(SteerError, match="empty_prompt"):
            loaded.model(ids, attention_mask=torch.zeros_like(ids))
        with torch.no_grad():
            assert loaded.model(ids).logits.isfinite().all()


@pytest.mark.parametrize("padding", ["left", "right"])
def test_prompt_read_padding_and_explicit_positions(tmp_path, padding):
    loaded = tiny_loaded()
    compiled = compile_stack(loaded, [full_prompt_gate(tmp_path, 0., function="sigmoid")])
    ids = torch.tensor([[1, 2, 3, 4], [0, 5, 6, 7] if padding == "left" else [5, 6, 7, 0]])
    mask = torch.tensor([[1, 1, 1, 1], [0, 1, 1, 1] if padding == "left" else [1, 1, 1, 0]])
    positions = (mask.cumsum(1) - 1).clamp_min(0)
    seen = []
    with torch.no_grad(), register_site_hook(loaded, "resid_post", 1, lambda h: seen.append(h.clone())):
        loaded.model(input_ids=ids, attention_mask=mask, position_ids=positions)
    expected = [torch.sigmoid(seen[0][i, mask[i].bool()].mean(0) @ (.05 * rand(D, seed=2)))
                for i in range(2)]
    with torch.no_grad(), steering(loaded, compiled) as session:
        loaded.model(input_ids=ids, attention_mask=mask, position_ids=positions)
        for row, value in zip(session.rows, expected):
            torch.testing.assert_close(row.gates[0, "hold"], value)


def proj(h, u):
    return (h @ u.T) @ u


KINDS = {  # kind -> (op, tensors, expected(h0) at resid_post:1 or attn_heads:1 with s = 0.5)
    "add_abs": (op("x"), {"op.x.vector": rand(1, D)}, lambda h, t: h + 0.5 * t["op.x.vector"][0]),
    "add_static": (op("x", strength={"unit": "resid_norm_rel_static", "default": 0.5}),
                   {"op.x.vector": rand(1, D), "info.resid_norm_median": torch.tensor([2.0, 3.0, 4.0])},
                   lambda h, t: h + 0.5 * 3.0 * t["op.x.vector"][0] / t["op.x.vector"][0].norm()),
    "add_live": (op("x", strength={"unit": "resid_norm_rel_live", "default": 0.5}), {"op.x.vector": rand(1, D)},
                 lambda h, t: h + 0.5 * h.norm(dim=-1, keepdim=True) * t["op.x.vector"][0] / t["op.x.vector"][0].norm()),
    "ablate": (op("x", "ablate"), {"op.x.basis": unit_rows()[None], "op.x.alpha": torch.ones(1, 1)},
               lambda h, t: h - 0.5 * proj(h, t["op.x.basis"][0])),
    "affine": (op("x", "affine"), {"op.x.basis": unit_rows()[None], "op.x.A": rand(1, 1, D), "op.x.c": rand(1, 1)},
               lambda h, t: h + 0.5 * (h @ t["op.x.A"][0].T + t["op.x.c"][0] - h @ t["op.x.basis"][0].T)
               @ t["op.x.basis"][0]),
    "clamp": (op("x", "clamp"), {"op.x.basis": unit_rows()[None], "op.x.lo": torch.full((1, 1), -0.1),
                                 "op.x.hi": torch.full((1, 1), 0.1)},
              lambda h, t: h + 0.5 * ((h @ t["op.x.basis"][0].T).clamp(-0.1, 0.1) - h @ t["op.x.basis"][0].T)
              @ t["op.x.basis"][0]),
    "head_add": (op("x", "head_add", "attn_heads"), {"op.x.vector": rand(1, 4, 16),
                                                     "op.x.head_mask": torch.tensor([[1, 0, 1, 0]], dtype=torch.uint8)},
                 lambda h, t: h + 0.5 * (t["op.x.vector"][0] * torch.tensor([1.0, 0, 1, 0])[:, None]).flatten()),
}


@pytest.mark.parametrize("kind", KINDS)
def test_each_op_kind_matches_the_hand_computed_residual(tmp_path, kind):
    loaded = tiny_loaded()
    spec, tensors, expected = KINDS[kind]
    strength = {"unit": "abs", **spec.get("strength", {}), "default": 0.5} if spec["kind"] == "add" else {"default": 0.5}
    path = write(tmp_path, [{**spec, "strength": strength}], dict(tensors))
    compiled = compile_stack(loaded, [path])
    site = spec["site"]
    _, h0, valid = forward(loaded, None, PROMPTS, site)
    _, h1, _ = forward(loaded, compiled, PROMPTS, site)
    want = torch.where(valid[..., None], expected(h0, tensors), h0)  # padding stays untouched
    torch.testing.assert_close(h1, want, atol=1e-5, rtol=1e-5)
    assert json.loads(json.dumps(compiled.report))["files"][0]["ops"][0]["effective_strength"] == 0.5


def test_empty_stack_leaves_logits_bit_identical():
    loaded = tiny_loaded()
    base = forward(loaded, None, PROMPTS)[0]
    empty = compile_stack(loaded, [])
    assert torch.equal(forward(loaded, empty, PROMPTS)[0], base)
    a = generate(loaded, PROMPTS, max_new_tokens=4, return_logits=True)
    b = generate(loaded, PROMPTS, max_new_tokens=4, return_logits=True, steering=empty)
    assert a.token_ids == b.token_ids and all(torch.equal(x, y) for x, y in zip(a.logits, b.logits))


@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
def test_projections_run_before_adds_in_any_stack_order(tmp_path, order):
    loaded = tiny_loaded()
    u = unit_rows(seed=3)
    v = rand(D, seed=4) + 2 * u[0]  # a push with a component the ablation would remove
    files = [add_file(tmp_path, "push", v),
             write(tmp_path, [op("drop", "ablate")], {"op.drop.basis": u[None], "op.drop.alpha": torch.ones(1, 1)},
                   name="drop")]
    compiled = compile_stack(loaded, [files[i] for i in order])
    _, h0, valid = forward(loaded, None, PROMPTS)
    _, h1, _ = forward(loaded, compiled, PROMPTS)
    want = h0 - proj(h0, u) + v
    assert not torch.allclose(want, h0 + v - proj(h0 + v, u), atol=1e-3)
    torch.testing.assert_close(h1[valid], want[valid], atol=1e-5, rtol=1e-5)


def test_strength_is_clamped_to_the_declared_range_unless_forced(tmp_path):
    loaded = tiny_loaded()
    path = add_file(tmp_path, strength={"unit": "abs", "default": 0.5, "min": 0.0, "max": 1.0})
    v = rand(D, seed=1)
    _, h0, valid = forward(loaded, None, PROMPTS)
    for force, want in ((False, 1.0), (True, 2.0)):
        compiled = compile_stack(loaded, [StackItem(path, multiplier=4.0)], force_strength=force)
        _, h1, _ = forward(loaded, compiled, PROMPTS)
        torch.testing.assert_close(h1[valid], h0[valid] + want * v, atol=1e-5, rtol=1e-5)
        report = compiled.report
        assert report["files"][0]["ops"][0]["effective_strength"] == want
        assert len(report["forced_strengths" if force else "clamps"]) == 1
        assert not report["clamps" if force else "forced_strengths"]
    within = compile_stack(loaded, [StackItem(path, multiplier=1.5)]).report
    assert within["files"][0]["ops"][0]["effective_strength"] == 0.75 and not within["clamps"]


def test_binding_mismatch_is_refused_unless_forced(tmp_path):
    loaded = tiny_loaded()
    path = write(tmp_path, [op("push")], {"op.push.vector": rand(1, D)}, weights=OTHER)
    with pytest.raises(SteerError) as err:
        compile_stack(loaded, [path])
    assert err.value.code == "binding_mismatch"
    forced = compile_stack(loaded, [path], force_binding=True).report["binding"]
    assert forced["forced"] and forced["findings"][0]["path"] == "binding.weights_digest"
    assert not compile_stack(loaded, [add_file(tmp_path)]).report["binding"]["forced"]


def test_stack_limits_disabled_ops_and_refusals(tmp_path):
    loaded = tiny_loaded()
    paths = [add_file(tmp_path, f"f{i}") for i in range(5)]
    with pytest.raises(SteerError, match="too_many_files"):
        compile_stack(loaded, paths)
    assert len(compile_stack(loaded, paths, max_files=5).report["files"]) == 5
    with pytest.raises(SteerError, match="unknown_op"):
        compile_stack(loaded, [StackItem(paths[0], disabled_ops=("nope",))])
    off = compile_stack(loaded, [StackItem(paths[0], disabled_ops=("push",))])
    assert not off.plan and torch.equal(forward(loaded, off, PROMPTS)[0], forward(loaded, None, PROMPTS)[0])
    opposed = [paths[0], add_file(tmp_path, "neg", -rand(D, seed=1))]
    warned = compile_stack(loaded, opposed).report["conflicts"]
    assert {c["check"] for c in warned} == {"opposing_pushes", "push_budget_unmeasured"}
    with pytest.raises(SteerError) as err:  # no median: the push budget cannot be checked
        compile_stack(loaded, opposed, conflict="error")
    assert err.value.code == "push_budget_unmeasured"
    measured = [add_file(tmp_path, "m", median=50.0), add_file(tmp_path, "mneg", -rand(D, seed=1), median=50.0)]
    with pytest.raises(SteerError) as err:  # conflict refusals keep their code and the partial report
        compile_stack(loaded, measured, conflict="error")
    assert err.value.code == "stack_conflict"
    assert "opposing_pushes" in {c["check"] for c in err.value.report["conflicts"]}
    skewed = unit_rows()[None] * (1 + 2e-5)  # reader and planner share the 1e-4 bound
    accepted = compile_stack(loaded, [write(tmp_path, [op("x", "ablate")], {
        "op.x.basis": skewed, "op.x.alpha": torch.ones(1, 1)})])
    assert accepted.plan
    from tenet.format import TenetFormatError
    with pytest.raises(TenetFormatError, match="zero_relative_vector"):
        add_file(tmp_path, v=torch.zeros(D), strength={"unit": "resid_norm_rel_live"})
    with pytest.raises(SteerError, match="dims_mismatch"):  # 8x8 heads would reshape silently on 4x16
        compile_stack(loaded, [write(tmp_path, [op("x", "head_add", "attn_heads")], {
            "op.x.vector": rand(1, 8, 8), "op.x.head_mask": torch.ones(1, 8, dtype=torch.uint8)}, heads=(8, 8))])
    with steering(loaded, compile_stack(loaded, [paths[0]])), pytest.raises(SteerError, match="steering_active"):
        generate(loaded, PROMPTS[:1], max_new_tokens=1, steering=compile_stack(loaded, [paths[1]]))
    assert generate(loaded, PROMPTS[:1], max_new_tokens=1, steering=compile_stack(loaded, [paths[1]])).token_ids
    late = {**GATE, "layer": 2}
    with pytest.raises(SteerError, match="gate_after_op"):
        compile_stack(loaded, [gated_file(tmp_path, late)])
    with pytest.raises(SteerError, match="unsupported_gate"):
        compile_stack(loaded, [gated_file(tmp_path, {**GATE, "latch": "per_token"})])
    with pytest.raises(ValueError, match="2 stacks for 3 prompts"):
        generate(loaded, PROMPTS, steering=[None, None])


@pytest.mark.parametrize("thinking", [True, False, "in_prompt"])
@pytest.mark.parametrize("cached", [True, False])
def test_phases_land_on_thinking_and_answer_tokens(tmp_path, thinking, cached):
    loaded = tiny_loaded()
    if thinking == "in_prompt":  # Qwen3.5's template ends the generation prompt with "<think>\n"
        prompt, gen = prompt_and_gen(loaded, "ab</think>cd", thinking=True)
        prompt += loaded.tokenizer.encode("<think>\n", add_special_tokens=False)
    else:
        prompt, gen = prompt_and_gen(loaded, "<think>ab</think>cd" if thinking else "cd")
    _, h0 = run(loaded, None, prompt, gen, cached=cached)
    touched = {}
    for phase in ("thinking", "answer"):
        path = write(tmp_path, [op("p", apply={"phases": [phase]})], {"op.p.vector": rand(1, D)},
                     markers=markers(loaded), name=phase)
        _, h1 = run(loaded, compile_stack(loaded, [path]), prompt, gen, cached=cached)
        touched[phase] = ((h1 - h0).abs().amax(-1) > 0).tolist()
    p = [False] * len(prompt)
    if thinking == "in_prompt":
        assert touched["thinking"] == p + [True] * 2 + [False] * 3
        assert touched["answer"] == p + [False] * 2 + [True] * 3
    elif thinking:  # <think> a b belong to thinking; </think> predicts the answer, so it is answer
        assert touched["thinking"] == p + [True] * 3 + [False] * 3
        assert touched["answer"] == p + [False] * 3 + [True] * 3
    else:
        assert touched["thinking"] == p + [False] * 2 and touched["answer"] == p + [True] * 2


GATE = {"id": "g", "kind": "linear_probe", "site": "resid_post", "layer": 0, "w": "gate.g.w",
        "reduce": {"over": "prompt", "fn": "mean"}, "fn": {"type": "step", "threshold": 0.0},
        "latch": "after_prefill"}


def gated_file(tmp_path, gate, invert=False):
    return write(tmp_path, [op("p", gate={"id": "g", "invert": invert})],
                 {"op.p.vector": rand(1, D, seed=1), "gate.g.w": rand(D, seed=2)}, gates=[gate], name="gated")


def gated_delta(loaded, tmp_path, gate, cached, invert=False):
    """Gate scores at resid_post:0 (unsteered) and the gated op's delta per position."""
    prompt, gen = prompt_and_gen(loaded)
    _, g0 = run(loaded, None, prompt, gen, cached=cached, layer=0)
    _, h0 = run(loaded, None, prompt, gen, cached=cached)
    compiled = compile_stack(loaded, [gated_file(tmp_path, gate, invert)])
    _, h1 = run(loaded, compiled, prompt, gen, cached=cached)
    factor = ((h1 - h0) @ rand(D, seed=1)) / rand(D, seed=1).norm() ** 2
    return g0 @ rand(D, seed=2), factor, len(prompt)


REDUCE = {("prompt", "mean"): lambda x: x.mean(0), ("prompt", "max"): lambda x: x.amax(0),
          ("prompt", "last"): lambda x: x[-1], ("prompt[-1]", "mean"): lambda x: x[-1]}


@pytest.mark.parametrize("fn", ["step", "sigmoid"])
@pytest.mark.parametrize("offset", [-0.5, 0.5])
@pytest.mark.parametrize("reduce", REDUCE)
def test_after_prefill_gate_latches_on_the_prompt(tmp_path, fn, offset, reduce):
    loaded = tiny_loaded()
    prompt, _ = prompt_and_gen(loaded)
    _, g0 = run(loaded, None, prompt, [], cached=True, layer=0)
    score = float(REDUCE[reduce](g0 @ rand(D, seed=2)))
    gate = {**GATE, "reduce": dict(zip(("over", "fn"), reduce)),
            "fn": {"type": fn, "threshold": score + offset, **({"sharpness": 2.0} if fn == "sigmoid" else {})}}
    _, factor, _ = gated_delta(loaded, tmp_path, gate, cached=True)
    want = torch.sigmoid(torch.tensor(-2.0 * offset)) if fn == "sigmoid" else float(offset < 0)
    torch.testing.assert_close(factor, torch.full_like(factor, float(want)), atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("reduce", REDUCE)
def test_cast_cosine_gate_pools_activations_before_scoring(tmp_path, reduce):
    loaded = tiny_loaded()
    prompt, _ = prompt_and_gen(loaded)
    _, g0 = run(loaded, None, prompt, [], cached=True, layer=0)
    scores = {k: float(cast_cosine_score(f(g0), rand(D, seed=2))) for k, f in REDUCE.items()}  # max: componentwise
    score = scores[reduce]
    assert sum(abs(s - score) < 1e-3 for s in scores.values()) == 1 + (reduce[0] == "prompt[-1]" or reduce[1] == "last")
    for offset in (-1e-4, 1e-4):  # thresholds just either side of this reduction's score
        gate = {**GATE, "kind": "cast_cosine", "reduce": dict(zip(("over", "fn"), reduce)),
                "fn": {"type": "step", "threshold": score + offset}}
        _, factor, _ = gated_delta(loaded, tmp_path, gate, cached=True)
        torch.testing.assert_close(factor, torch.full_like(factor, float(offset < 0)), atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("cached", [True, False])
@pytest.mark.parametrize("invert", [False, True])
def test_per_token_gate_follows_the_running_score(tmp_path, cached, invert):
    loaded = tiny_loaded()
    prompt, gen = prompt_and_gen(loaded)
    _, g0 = run(loaded, None, prompt, gen, cached=cached, layer=0)
    running = (g0 @ rand(D, seed=2)).cummax(0).values
    threshold = float(running[len(prompt) + 2])  # turns on partway through generation
    gate = {**GATE, "latch": "per_token", "reduce": {"over": "running", "fn": "max"},
            "fn": {"type": "step", "threshold": threshold}}
    _, factor, _ = gated_delta(loaded, tmp_path, gate, cached, invert)
    on = (running >= threshold).float()
    want = 1 - on if invert else on
    assert 0 < want.sum() < len(want)
    torch.testing.assert_close(factor, want, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("sched, fn", [
    ({"type": "window", "start": 1, "end": 3}, lambda t: ((t >= 1) & (t < 3)).float()),
    ({"type": "window", "start": 2}, lambda t: (t >= 2).float()),  # open-ended
    ({"type": "window", "start": 1, "end": 3, "x-note": "n"}, lambda t: ((t >= 1) & (t < 3)).float()),
    ({"type": "exp_decay", "half_life": 2.0, "floor": 0.25}, lambda t: (2.0 ** (-t.clamp_min(0) / 2)).clamp_min(0.25)),
    ({"type": "piecewise_linear", "knots": [[0, 1.0], [4, 0.0]]}, lambda t: (1 - t / 4).clamp(0, 1)),
])
def test_schedules_follow_generated_steps(tmp_path, sched, fn):
    loaded = tiny_loaded()
    prompt, gen = prompt_and_gen(loaded)
    v = rand(D, seed=1)
    compiled = compile_stack(loaded, [add_file(tmp_path, v=v, schedule=sched)])
    _, h0 = run(loaded, None, prompt, gen, cached=True)
    _, h1 = run(loaded, compiled, prompt, gen, cached=True)
    steps = torch.arange(len(prompt) + len(gen)) - len(prompt)
    torch.testing.assert_close((h1 - h0) @ v / v.norm() ** 2, fn(steps.float()), atol=1e-4, rtol=1e-4)


def feature_stack(loaded, tmp_path):
    """Phases, a schedule, a running gate and a projection in one file."""
    gate = {**GATE, "latch": "per_token", "reduce": {"over": "running", "fn": "mean"}}
    ops = [op("p", gate={"id": "g"}, apply={"phases": ["answer"], "positions": "sampled"},
              schedule={"type": "exp_decay", "half_life": 3.0}, strength={"unit": "abs", "default": 4.0}),
           op("drop", "ablate", layers=(2,))]
    tensors = {"op.p.vector": rand(1, D, seed=5), "gate.g.w": rand(D, seed=6), "op.drop.basis": unit_rows(seed=7)[None],
               "op.drop.alpha": torch.ones(1, 1)}
    return compile_stack(loaded, [write(tmp_path, ops, tensors, gates=[gate], markers=markers(loaded))])


@pytest.mark.parametrize("family", ["qwen3", "qwen3_5"])
def test_cached_decoding_matches_one_uncached_pass(tmp_path, family):
    loaded = tiny_loaded(family)
    compiled = feature_stack(loaded, tmp_path)
    prompt, gen = prompt_and_gen(loaded, "<think>a</think>bc")
    cached, _ = run(loaded, compiled, prompt, gen, cached=True)
    whole, _ = run(loaded, compiled, prompt, gen, cached=False)
    torch.testing.assert_close(cached, whole, atol=1e-4, rtol=1e-4)
    assert not torch.allclose(whole, run(loaded, None, prompt, gen, cached=False)[0], atol=1e-3)
    out = generate(loaded, PROMPTS[:2], max_new_tokens=5, return_logits=True, steering=compiled)
    for text, ids, logits, n in zip(out.prompts, out.token_ids, out.logits, out.prompt_lengths):
        prompt = loaded.tokenizer.encode(text, add_special_tokens=False)
        full, _ = run(loaded, compiled, prompt, ids, cached=False)
        torch.testing.assert_close(logits, full[n - 1 : n - 1 + len(ids)], atol=1e-4, rtol=1e-4)


def test_rows_with_different_stacks_never_mix(tmp_path):
    loaded = tiny_loaded()
    a = compile_stack(loaded, [add_file(tmp_path, "a", 3 * rand(D, seed=10))])
    b = feature_stack(loaded, tmp_path)
    ab = compile_stack(loaded, [add_file(tmp_path, "a", 3 * rand(D, seed=10)), add_file(tmp_path, "c", rand(D, seed=11))])
    prompts, stacks = [*PROMPTS, "Tell me more."], [a, b, None, ab]
    mixed = generate(loaded, prompts, max_new_tokens=5, return_logits=True, steering=stacks)
    for i, (prompt, stack) in enumerate(zip(prompts, stacks)):
        alone = generate(loaded, [prompt], max_new_tokens=5, return_logits=True, steering=stack)
        assert alone.token_ids[0] == mixed.token_ids[i]
        torch.testing.assert_close(alone.logits[0], mixed.logits[i], atol=1e-4, rtol=1e-4)
        other = generate(loaded, [prompt], max_new_tokens=1, return_logits=True, steering=stacks[i - 1])
        assert not torch.allclose(other.logits[0][0], mixed.logits[i][0], atol=1e-3)


def test_roles_and_history_phases_follow_template_spans(tmp_path):
    loaded = tiny_loaded()
    chat = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Yo"},
            {"role": "user", "content": "And?"}]
    assert role_spans(loaded, "Hi", system="S")[:2] == [(0, 11, "system"), (11, 21, "user")]
    spans = role_spans(loaded, chat, thinking=True)  # thinking off puts an empty think block in the prompt
    text = render(loaded, [chat], thinking=True)[0]
    prompt = loaded.tokenizer.encode(text, add_special_tokens=False)
    assert [r for *_, r in spans] == ["user", "assistant", "user", "assistant"] and spans[-1][1] == len(prompt)
    roles = [next(r for a, b, r in spans if a <= i < b) for i in range(len(prompt))]
    _, h0 = run(loaded, None, prompt, [], cached=True)
    cases = {"user": ({"roles": ["user"]}, [r == "user" for r in roles]),
             "history": ({"phases": ["answer"], "include_history": True}, [r == "assistant" for r in roles]),
             "no_history": ({"phases": ["answer"]}, [False] * len(prompt))}
    for name, (apply, want) in cases.items():
        path = write(tmp_path, [op("p", apply=apply)], {"op.p.vector": rand(1, D)}, markers=markers(loaded),
                     roles=True, name=name)
        compiled = compile_stack(loaded, [path])
        refused = pytest.raises((SteerError, PhaseError), match="role_spans_required")
        with refused if name != "no_history" else nullcontext():
            run(loaded, compiled, prompt, [], cached=True)
        _, h1 = run(loaded, compiled, prompt, [], cached=True, role_spans=[spans])
        assert ((h1 - h0).abs().amax(-1) > 0).tolist() == want
        if name != "no_history":
            assert compiled.needs_spans and generate(loaded, [chat], max_new_tokens=2, thinking=True, steering=compiled).token_ids


@pytest.mark.parametrize("cached", [True, False])
def test_phase_token_index_schedule_counts_within_the_phase(tmp_path, cached):
    loaded = tiny_loaded()
    prompt, gen = prompt_and_gen(loaded, "<think>ab</think>cd")
    path = write(tmp_path, [op("p", apply={"phases": ["answer"]},
                               schedule={"type": "window", "start": 0, "end": 2, "over": "phase_token_index"})],
                 {"op.p.vector": rand(1, D)}, markers=markers(loaded))
    _, h0 = run(loaded, None, prompt, gen, cached=cached)
    _, h1 = run(loaded, compile_stack(loaded, [path]), prompt, gen, cached=cached)
    assert ((h1 - h0).abs().amax(-1) > 0).tolist() == [False] * (len(prompt) + 3) + [True, True, False]


def test_generated_selectors_from_the_end_are_refused_and_the_rest_match_cached(tmp_path):
    loaded = tiny_loaded()
    for positions in ("generated[-1]", "generated[:-1]", "generated[-2:]"):
        with pytest.raises(SteerError, match="unsupported_selector"):
            compile_stack(loaded, [add_file(tmp_path, apply={"positions": positions})])
    prompt, gen = prompt_and_gen(loaded)
    _, h0 = run(loaded, None, prompt, gen, cached=False)
    for positions in ("generated[1:3]", "generated[2]", "prompt[-1]"):
        compiled = compile_stack(loaded, [add_file(tmp_path, apply={"positions": positions})])
        cached, hc = run(loaded, compiled, prompt, gen, cached=True)
        whole, hw = run(loaded, compiled, prompt, gen, cached=False)
        torch.testing.assert_close(cached, whole, atol=1e-4, rtol=1e-4)
        assert ((hc - h0).abs().amax(-1) > 1e-4).tolist() == ((hw - h0).abs().amax(-1) > 1e-4).tolist()


def test_an_opened_file_is_checked_again(tmp_path):
    loaded = tiny_loaded()
    path = add_file(tmp_path)
    digest = compile_stack(loaded, [path]).report["files"][0]["behavior_digest"]
    assert compile_stack(loaded, [read_file(path)]).report["files"][0]["behavior_digest"] == digest
    tampered = read_file(path, verify=False)
    tampered.raw["op.push.vector"] = ct.to_raw("op.push.vector", 100 * torch.ones(1, D))
    with pytest.raises(SteerError) as err:
        compile_stack(loaded, [tampered])
    assert err.value.code == "digest_mismatch"
    unsigned = read_file(path)
    unsigned.digests = None
    with pytest.raises(SteerError, match="missing_digests"):
        compile_stack(loaded, [unsigned])


def test_running_gate_skips_empty_row_on_first_pass(tmp_path):
    loaded = tiny_loaded()
    gate = {**GATE, "latch": "per_token", "reduce": {"over": "running", "fn": "mean"}}
    compiled = compile_stack(loaded, [gated_file(tmp_path, gate)])
    ids = torch.tensor([[1, 2], [0, 0]])
    with steering(loaded, compiled) as session, torch.no_grad():
        loaded.model(input_ids=ids, attention_mask=torch.tensor([[1, 1], [0, 0]]), use_cache=True)
        assert len(session.rows[0].gates) == 1
        assert session.rows[1].gates == {}


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs Apple MPS")
@pytest.mark.parametrize("kind", KINDS)
def test_every_op_kind_compiles_and_runs_on_mps(tmp_path, kind):
    """First Qwen3-1.7B run: an ablation file failed to compile on MPS (no float64 there)."""
    loaded = tiny_loaded()
    loaded.model.to("mps")
    spec, tensors, _ = KINDS[kind]
    strength = {"unit": "abs", **spec.get("strength", {}), "default": 0.5} if spec["kind"] == "add" else {"default": 0.5}
    compiled = compile_stack(loaded, [write(tmp_path, [{**spec, "strength": strength}], dict(tensors))])
    _, h, _ = forward(loaded, compiled, PROMPTS, spec["site"])
    assert torch.isfinite(h).all()
