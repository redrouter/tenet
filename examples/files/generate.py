"""Regenerate benign, uncalibrated files for tenet.testing.tiny_loaded(), offline.

Run: .venv/bin/python examples/files/generate.py [output-directory]
These edit synthetic coordinates, with no measured behavioral effect claimed.
The recorded binding identifies a real local tiny-model snapshot. Seeded weight
initialization differs across CPU implementations; ordinary regeneration reuses
that identity. Use --record-binding to bind to the current platform's snapshot.
"""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from tenet.format.build import FileBuilder, Profile, additive, clamp, conditional_gate


def record_binding(path):
    """Record real model identity; seeded initialization is CPU-platform dependent."""
    from tenet.format.container import to_raw
    from tenet.format.digest import tensor_digest
    from tenet.testing import tiny_loaded

    loaded = tiny_loaded()
    digest = tensor_digest({k: to_raw(k, v) for k, v in loaded.model.state_dict().items()})
    tokenizer = "sha256:" + hashlib.sha256(loaded.tokenizer.backend_tokenizer.to_str().encode()).hexdigest()
    template = "sha256:" + hashlib.sha256(loaded.tokenizer.chat_template.encode()).hexdigest()
    binding = {"architecture": type(loaded.model).__name__, "model_family": "qwen3",
               "source": {"hf_repo": "tenet-local:tiny-qwen3", "revision": "generated-by-tenet.testing.tiny_loaded(seed=0)"},
               "weights_digest": digest, "tokenizer_digest": tokenizer, "chat_template_digest": template,
               "dims": {k: getattr(loaded.spec, k) for k in
                        ("n_layers", "d_model", "n_heads", "n_kv_heads", "head_dim")}}
    Path(path).write_text(json.dumps(binding, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def generate(directory, binding_path=None):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    binding_path = binding_path or Path(__file__).with_name("binding.json")
    binding = json.loads(Path(binding_path).read_text(encoding="utf-8"))
    provenance = {"producer": {"tool": "tenet"}, "method": {"name": "synthetic-coordinate-example", "params": {"coordinate": 0}},
                  "seed": 0, "compute": {"device": "cpu", "dtype": "float32"},
                  "reproduce": {"command": ".venv/bin/python examples/files/generate.py"}}
    vector = torch.eye(binding["dims"]["d_model"])[:1]
    bounds = {"default": 0.1, "min": 0.0, "max": 1.0}
    FileBuilder("synthetic-coordinate-push", binding, provenance=provenance, license="Apache-2.0").add(
        additive("push", [1], vector, unit="abs", strength=bounds)).save(directory / "push.tenet.safetensors")
    cap = clamp("cap", [1], vector[:, None, :], torch.tensor([[-float("inf")]]),
                torch.zeros(1, 1), strength={"min": 0.0, "max": 1.0})
    FileBuilder("synthetic-conditional-cap", binding, provenance=provenance, license="Apache-2.0").add(
        conditional_gate(cap, "positive", vector[0], layer=0, threshold=0.0)).save(
            directory / "conditional-cap.tenet.safetensors")
    Profile.from_files(name="synthetic-example", base_dir=directory, files=[{"path": "push.tenet.safetensors", "strength": 1.0},
                                             {"path": "conditional-cap.tenet.safetensors", "strength": 1.0}]).save(
                                                 directory / "profile.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=Path(__file__).parent)
    parser.add_argument("--record-binding", action="store_true",
                        help="Compute and record this platform's tiny model binding before generating")
    args = parser.parse_args()
    binding_path = args.directory / "binding.json" if args.record_binding else None
    if args.record_binding:
        args.directory.mkdir(parents=True, exist_ok=True)
        record_binding(binding_path)
    generate(args.directory, binding_path)
