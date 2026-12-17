"""The worked example in spec/tenet-format.md is a normalized manifest that the reference reader accepts."""

import json
import re
from pathlib import Path

import torch

from tenet.format import canonicalize, read_file, write_file

SPEC = Path(__file__).resolve().parents[2] / "spec" / "tenet-format.md"
FENCE = re.compile(r"<!-- example-manifest -->\s*```json\n(.*?)```", re.S)


def spec_example() -> dict:
    blocks = FENCE.findall(SPEC.read_text(encoding="utf-8"))
    assert len(blocks) == 1, "the spec must carry exactly one marked example manifest"
    return json.loads(blocks[0])


def stand_in_tensors(m: dict) -> dict:
    """Benign random tensors with the dtypes and shapes the spec's tensor table gives for each role."""
    g = torch.Generator().manual_seed(0)
    dims = m["binding"]["dims"]
    d, heads, head_dim = dims["d_model"], dims["n_heads"], dims["head_dim"]
    out = {}
    for op in m["ops"]:
        n, k = len(op["layers"]), op.get("rank")
        for role, name in op["tensors"].items():
            if role == "basis":
                value = torch.stack([torch.linalg.qr(torch.randn(d, k, generator=g))[0].T for _ in range(n)])
            elif role in ("write", "A"):
                value = torch.randn(n, k, d, generator=g)
            elif role in ("alpha", "hi"):
                value = torch.ones(n, k)
            elif role == "lo":
                value = torch.full((n, k), -float("inf"))
            elif role == "c":
                value = torch.zeros(n, k)
            elif role == "ref_mean":
                value = torch.randn(n, d, generator=g)
            elif role == "head_mask":
                value = (torch.arange(heads) % 2).to(torch.uint8).repeat(n, 1)
            elif op["kind"] == "head_add":
                value = torch.randn(n, heads, head_dim, generator=g)
            else:
                value = torch.randn(n, d, generator=g).to(torch.bfloat16)
            out[name] = value.contiguous()
    for gate in m["gates"]:
        out[gate["w"]] = torch.randn(d, generator=g)
    out["info.resid_norm_median"] = torch.ones(dims["n_layers"])
    return out


def test_spec_example_is_normalized_and_validates(tmp_path):
    example = spec_example()
    assert "digests" not in example  # the writer computes them
    path = tmp_path / "example.tenet.safetensors"
    digests = write_file(path, example, stand_in_tensors(example))
    sf = read_file(path)
    assert sf.digests == digests
    stored = json.loads(sf.metadata["tenet"])
    assert stored.pop("digests") == digests.model_dump()
    assert stored == example  # every default is already spelled out, so the stored form is the example
    assert sf.metadata["tenet"] == canonicalize({**example, "digests": digests.model_dump()}).decode()
    assert [o.kind for o in sf.manifest.ops] == ["ablate", "clamp", "affine", "add", "head_add"]


DTYPES = {"F32": torch.float32, "BF16": torch.bfloat16, "U8": torch.uint8}


def section(number: str) -> str:
    """The text of one numbered top-level section of the spec."""
    text = SPEC.read_text(encoding="utf-8")
    start = text.index(f"\n## {number}. ")
    return text[start:text.index("\n## ", start + 1)]


def table_rows(text: str) -> list[list[str]]:
    rows = [[c.strip() for c in line.strip().strip("|").split("|")] for line in text.splitlines()
            if line.startswith("|") and not line.startswith("|---")]
    return rows[1:]


def test_example_tensor_table_matches_the_written_tensors():
    """Each row of the section 19 tensor table names tensors the example writes, with that dtype and shape."""
    example = spec_example()
    tensors = stand_in_tensors(example)
    table = section("19").split("| Tensor |")[1].split("\n\n")[0]
    listed = set()
    for names, dtype, shape in table_rows("| Tensor |" + table):
        for name in re.findall(r"`([^`]+)`", names):
            listed.add(name)
            assert tensors[name].dtype == DTYPES[dtype], name
            assert list(tensors[name].shape) == json.loads(shape), name
    assert listed == set(tensors)


def test_linear_probe_pools_scores_and_max_does_not_commute_with_the_probe():
    from tenet.ops.gates import linear_probe_score, reduce_activations, reduce_scores

    h = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    w = torch.tensor([1.0, -1.0])
    for fn in ("mean", "last"):
        pooled_scores = reduce_scores(linear_probe_score(h, w), "prompt", fn, 2)
        assert torch.allclose(pooled_scores, linear_probe_score(reduce_activations(h, "prompt", fn, 2), w))
    max_scores = reduce_scores(linear_probe_score(h, w), "prompt", "max", 2)
    assert max_scores != linear_probe_score(reduce_activations(h, "prompt", "max", 2), w)
    text = section("10")
    assert "scores are then pooled" in text and "but not for `max`" in text


def test_stack_binding_takes_derivatives_only_from_each_file():
    from tenet.ops.compose import StackError, check_bindings

    base, quant, tok = "sha256:" + "a" * 64, "sha256:" + "b" * 64, "sha256:" + "c" * 64
    listed = {"weights_digest": base, "derivatives": {"policy": "listed", "listed": [{"weights_digest": quant}]}}
    exact = {"weights_digest": base, "derivatives": {"policy": "exact"}}
    for binding, accepted in ((listed, True), (exact, False)):
        policy = binding["derivatives"]
        edges = [(binding["weights_digest"], e["weights_digest"]) for e in policy.get("listed", [])]
        try:
            check_bindings({"f": (binding["weights_digest"], tok)}, runtime_weights_digest=quant, derivatives=edges)
            assert accepted
        except StackError as error:
            assert not accepted and error.code == "STACK_BINDING_MISMATCH"
    text = section("11")
    assert "only from each file's own `binding.derivatives`" in text and "requires digest equality" in text


def test_control_vector_export_of_head_add_is_not_exact():
    """In a sequential pre-norm block the MLP reads the residual a head_add shifted, so a block-output add differs."""
    g = torch.Generator().manual_seed(0)
    h, attn, push = (torch.randn(4, generator=g) for _ in range(3))
    w1, w2 = torch.randn(8, 4, generator=g), torch.randn(4, 8, generator=g)

    def mlp(x):
        return w2 @ torch.relu(w1 @ torch.nn.functional.layer_norm(x, (4,)))

    source = h + (attn + push) + mlp(h + attn + push)
    exported = h + attn + mlp(h + attn) + push
    assert not torch.allclose(source, exported)
    rows = {r[0]: r for r in table_rows(section("17").split("### 17.2 Targets")[1])}
    exact = rows["**llama.cpp control vectors (GGUF)**"][1]
    assert "head_add" not in exact
    lora_exact, _, lora_refused = rows["**Rank-k LoRA (PEFT)**"][1:]
    assert "no bias and no normalization after it" in lora_exact
    assert "every selector except `all`" in lora_refused
