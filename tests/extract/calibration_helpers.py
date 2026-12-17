"""Benign, offline calibration and per-layer edit tests."""
import hashlib

import torch

from tenet.extract.calibrate import (
    PROXY,
    calibration_block,
)
from tenet.format.binding import ActualBinding
from tenet.format.io import read_file, write_file


def benign_file(tmp_path, *, tiny=False, vector=None, name="source", kind="add"):
    """Hashes here identify synthetic fixtures, not a downloaded checkpoint."""
    width = 64 if tiny else 4
    digest = "sha256:" + hashlib.sha256(b"synthetic calibration fixture").hexdigest()
    binding = {"architecture": "Qwen3ForCausalLM", "model_family": "qwen3",
               "source": {"hf_repo": "local/synthetic", "revision": "test"},
               "weights_digest": digest, "tokenizer_digest": digest,
               "dims": {"d_model": width, "n_layers": 3, "n_heads": 4, "n_kv_heads": 2, "head_dim": 16}}
    tensors = {"op.edit.vector": torch.ones(2, width) if vector is None else vector}
    op = {"id": "edit", "kind": kind, "site": "resid_post", "layers": [0, 1],
          "strength": {"unit": "abs", "default": .1, "min": 0., "max": 1.},
          "tensors": {"vector": "op.edit.vector"}}
    if kind == "ablate":
        op.update(rank=2, strength={"unit": "alpha", "default": .5, "min": 0., "max": 1.},
                  tensors={"basis": "op.edit.basis", "alpha": "op.edit.alpha"})
        tensors = {"op.edit.basis": torch.eye(width)[:2].repeat(2, 1, 1), "op.edit.alpha": torch.ones(2, 2)}
    path = tmp_path / f"{name}.tenet.safetensors"
    write_file(path, {"name": name, "binding": binding, "ops": [op]}, tensors)
    return path


def actual_for(file):
    binding = read_file(file).manifest.binding
    return ActualBinding(**{k: getattr(binding, k) for k in (
        "architecture", "model_family", "source", "dims", "weights_digest", "tokenizer_digest", "chat_template_digest")})


def measured(doses, metrics, **kwargs):
    return calibration_block(doses, {k: [[y] for y in values] for k, values in metrics.items()},
                             behavior_direction="inc", **kwargs)


def inspect_report(source):
    return {"runs": [{"source": read_file(source).digests.behavior_digest, "layers": [0, 1],
                      "causal": {"provenance": {"refusal_opening_token_ids": []}, "values": [
                          {"applied_at_measured_position": True, "final_projection_shift_proxy": 1.,
                           "first_token_kl_nats": drift} for drift in (1., 4.)]}}]}


def block():
    return measured([0, 1, 2, 3], {PROXY: [0., .5, .8, .9], "kl": [0., .05, .1, .3]},
                             suite_digest="sha256:" + hashlib.sha256(b"synthetic suite").hexdigest(),
                             targets={"conservative": .4, "default": .7}, budgets={"kl": .15})
