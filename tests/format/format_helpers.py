"""Benign stand-in steering files for format tests: tiny random tensors, placeholder digests."""

import copy
import json

import torch

from tenet.format.canonical import canonicalize
from tenet.format.container import parse, serialize
from tenet.format.digest import compute_digests

D, N_LAYERS = 8, 4
ZERO = "sha256:" + "0" * 64  # placeholder, not a real model digest

def orth(k: int, n: int = 2, seed: int = 0) -> torch.Tensor:  # [n, k, D], orthonormal rows
    g = torch.Generator().manual_seed(seed)
    return torch.stack([torch.linalg.qr(torch.randn(D, k, generator=g))[0].T.contiguous() for _ in range(n)])

def op(kind: str, oid: str, roles: list[str], **kw) -> dict:
    return {"id": oid, "kind": kind, "site": "resid_post", "layers": [1, 2],
            "tensors": {r: f"op.{oid}.{r}" for r in roles}, **kw}

def manifest(ops: list[dict], gates: list[dict] | None = None) -> dict:
    return {"name": "tiny-test", "license": "Apache-2.0", "gates": gates or [], "ops": ops, "binding": {
        "architecture": "TinyForCausalLM", "model_family": "tiny", "weights_digest": ZERO, "tokenizer_digest": ZERO,
        "source": {"hf_repo": "example/tiny", "revision": "main"},
        "dims": {"n_layers": N_LAYERS, "d_model": D, "n_heads": 2, "n_kv_heads": 1, "head_dim": 2}}}

GATE = {"id": "g1", "kind": "linear_probe", "site": "resid_post", "layer": 0, "w": "gate.g1.w",
        "reduce": {"over": "prompt", "fn": "mean"}, "fn": {"type": "sigmoid", "threshold": 0.0, "sharpness": 4.0},
        "latch": "after_prefill"}

def full() -> tuple[dict, dict]:  # one op of every kind plus a gate
    g = torch.Generator().manual_seed(1)
    r = lambda *s: torch.randn(*s, generator=g)  # noqa: E731
    ops = [op("add", "push", ["vector"], strength={"default": 0.1, "min": -0.3, "max": 0.3}, gate={"id": "g1"},
              schedule={"type": "piecewise_linear", "knots": [[0, 1.0], [64, 0.5]]}),
           op("ablate", "drop", ["basis", "alpha", "ref_mean"], rank=2, apply={"positions": "prompt[-1]+1"},
              **{"x-hint": "extensions are kept"}),
           op("affine", "edit", ["basis", "A", "c"], rank=1, learned=True),
           op("clamp", "cap", ["basis", "lo", "hi"], rank=1),
           op("head_add", "heads", ["vector", "head_mask"], site="attn_heads")]
    near = orth(2)
    near[0, 0, 0] += 5e-5  # within the 1e-4 orthonormality tolerance; must be stored as given
    tensors = {"op.push.vector": r(2, D).to(torch.bfloat16), "op.drop.basis": near,
               "op.drop.alpha": torch.ones(2, 2), "op.drop.ref_mean": r(2, D), "op.edit.basis": orth(1, seed=2),
               "op.edit.A": r(2, 1, D), "op.edit.c": r(2, 1), "op.cap.basis": orth(1, seed=3),
               "op.cap.lo": torch.full((2, 1), -float("inf")), "op.cap.hi": torch.ones(2, 1),
               "op.heads.vector": r(2, 2, 2), "op.heads.head_mask": torch.tensor([[1, 0], [0, 1]], dtype=torch.uint8),
               "gate.g1.w": r(D), "info.resid_norm_median": torch.ones(N_LAYERS)}
    return {**manifest(ops, [copy.deepcopy(GATE)]), "x-note": {"any": [1, 2]}}, tensors

def rewrite(path, edit) -> None:
    """Re-serialize a file after `edit(metadata, tensors)` mutates its parsed parts."""
    metadata, tensors = parse(path.read_bytes(), max_header_bytes=1 << 24)
    tensors = {k: v._replace(data=bytes(v.data)) for k, v in tensors.items()}
    edit(metadata, tensors)
    path.write_bytes(serialize(metadata, tensors))

def restamp(path, edit) -> None:
    """Like `rewrite`, but `edit(manifest_obj, tensors)` and then recompute the stored digests, as a second writer
    would: only the reader's own rules can refuse the result."""
    def apply(meta, tensors):
        obj = json.loads(meta["tenet"])
        edit(obj, tensors)
        obj["digests"] = compute_digests(obj, tensors).model_dump()
        meta["tenet"], meta["behavior_digest"] = canonicalize(obj).decode(), obj["digests"]["behavior_digest"]
    rewrite(path, apply)

def write_lora(path, factors: dict) -> dict:
    """Save PEFT-named LoRA factors ``{module: (A [r, in], B [out, r])}``; return a manifest entry."""
    import hashlib

    from safetensors.torch import save_file

    path.parent.mkdir(parents=True, exist_ok=True)
    save_file({f"base_model.model.{m}.lora_{r}.weight": t.contiguous() for m, ab in factors.items()
               for r, t in zip("AB", ab)}, str(path))
    rank = next(iter(factors.values()))[0].shape[0]
    return {"id": "companion", "kind": "lora", "path": f"{path.parent.name}/{path.name}",
            "sha256": "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest(), "rank": rank,
            "alpha": float(2 * rank), "target_modules": sorted(factors), "base_weights_digest": ZERO}
