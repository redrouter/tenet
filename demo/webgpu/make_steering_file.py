"""Write the demo's steering file from pirate_L8.json with Tenet's own writer (tenet.format).

The op is an `abs` add at resid_post:8 whose vector is the unit direction times the
measured residual norm median, so strength s gives the prototype's dose. The binding
names the base checkpoint (read from the Hub without downloading weights) and lists the
q4f16 ONNX weights, which the browser runs and the vector was extracted on.

Usage (repository root, repo venv): see COMMAND.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import torch

from tenet.format.binding import binding_from_repository, weights_digest
from tenet.format.build import FileBuilder, additive

BASE_REPO, BASE_REV = "Qwen/Qwen3.5-0.8B", "2fc06364715b967f1860aea9cf38778875588b17"
ONNX_REPO, ONNX_REV = "onnx-community/Qwen3.5-0.8B-ONNX", "8fe9dbe3fb39fe902e18df9be84b6a0ac77ae0f6"
# LFS SHA-256 of the q4f16 weight files at ONNX_REV (docs/webgpu-demo.md, section P1).
ONNX_WEIGHTS = {"onnx/decoder_model_merged_q4f16.onnx_data": "468cf83a51e81e27ffb4210268b1b09979e68dd128ad5fe347e5d08721cecc41",
                "onnx/embed_tokens_q4f16.onnx_data": "ec4a1f13ff942653b52000a7a0ec40504110d8be9a0ecab2da4d3063588ed563"}
COMMAND = "python demo/webgpu/make_steering_file.py demo/webgpu/pirate_L8.json demo/webgpu/contrast_pirate.json demo/webgpu/pirate.tenet.safetensors"


def main(vector_json: str, contrast_json: str, out: str) -> None:
    spec = json.loads(Path(vector_json).read_text())
    contrast = Path(contrast_json).read_bytes()
    actual = binding_from_repository(BASE_REPO, BASE_REV)
    if actual.source.revision != BASE_REV:
        raise SystemExit(f"Hub returned revision {actual.source.revision}, expected {BASE_REV}")
    keys = ("architecture", "model_family", "weights_digest", "tokenizer_digest", "chat_template_digest")
    binding = {**{k: getattr(actual, k) for k in keys}, "source": actual.source.model_dump(), "dims": actual.dims.model_dump(),
               "derivatives": {"policy": "listed", "listed": [{"weights_digest": weights_digest(ONNX_WEIGHTS),
                               "label": f"{ONNX_REPO}@{ONNX_REV} q4f16 ({', '.join(sorted(ONNX_WEIGHTS))})"}]}}
    vector = (torch.tensor(spec["vector"], dtype=torch.float32) * spec["resid_norm_median"]).reshape(1, -1)
    op = additive("pirate", spec["layers"], vector, unit="abs",
                  strength={"default": spec["alpha"], "min": 0.0, "max": 1.0},
                  notes="vector = unit direction x residual norm median at block 8 "
                        f"({spec['resid_norm_median']}), so strength s is a fraction of that norm")
    builder = FileBuilder(
        "pirate-voice", binding, license="Apache-2.0",
        description="Benign demo behavior: a cheerful, pirate-flavored voice. Built from 16 everyday "
                    "questions with a pirate versus neutral assistant opener.",
        provenance={
            "method": {"name": "mean_difference", "extraction_site": "resid_post", "token_positions": "prompt[-1]",
                       "params": {"layer": spec["layers"][0], "n_questions": spec["n_questions"],
                                  "extracted_on": f"{ONNX_REPO}@{ONNX_REV} q4f16, demo/webgpu/reference.py extract"}},
            "datasets": [{"role": "positive", "name": "demo/webgpu/contrast_pirate.json",
                          "sha256": hashlib.sha256(contrast).hexdigest(), "n": spec["n_questions"]}],
            "reproduce": {"command": COMMAND},
        },
    )
    print(json.dumps({"out": out, **builder.add(op).save(out).model_dump()}))


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    main(*sys.argv[1:])
