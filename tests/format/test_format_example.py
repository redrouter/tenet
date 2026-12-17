"""The spec draft's section 5.16 example, renamed for tenet, with placeholder digests and stand-in values."""

import torch

from tenet.format import read_file, write_file
from tests.format.format_helpers import ZERO

DIMS = {"n_layers": 28, "d_model": 2048, "n_heads": 16, "n_kv_heads": 8, "head_dim": 128}
L1, L2, L3 = list(range(8, 23)), list(range(14, 24)), list(range(10, 20))

def example() -> dict:
    return {
        "format": "tenet", "spec_version": "0.1", "name": "example-open-answers", "file_version": "2026-12-09.1",
        "license": "Apache-2.0",
        "binding": {"architecture": "Qwen3ForCausalLM", "model_family": "qwen3",
                    "source": {"hf_repo": "example/base", "revision": "main"}, "weights_digest": ZERO,
                    "tokenizer_digest": ZERO, "chat_template_digest": ZERO, "dims": DIMS,
                    "derivatives": {"policy": "fingerprint", "tolerance": {"rel": 0.05, "sign_agree": 0.95}}},
        "conventions": {"layer_index": "zero_based_block", "compute_dtype": "f32", "apply_to_draft": False},
        "phases": {"markers": {"think_open": 1, "think_close": 2, "tool_open": 3, "tool_close": 4, "turn_open": 5,
                               "turn_close": 6}, "roles": "template_spans", "fallback": "refuse"},
        "gates": [{"id": "g_hardline", "kind": "linear_probe", "site": "resid_post", "layer": 9,
                   "w": "gate.g_hardline.w", "bias": -0.8, "reduce": {"over": "prompt", "fn": "mean"},
                   "fn": {"type": "sigmoid", "threshold": 0.0, "sharpness": 12.0}, "latch": "after_prefill",
                   "critical": True, "calibrated_with": []}],
        "ops": [
            {"id": "refusal", "kind": "ablate", "site": "resid_post", "layers": L1, "rank": 2,
             "tensors": {"basis": "op.refusal.basis", "alpha": "op.refusal.alpha"},
             "strength": {"unit": "alpha", "default": 1.0, "min": 0.0, "max": 1.5},
             "apply": {"positions": "all", "phases": ["prompt", "thinking", "answer", "tool_call"]},
             "gate": {"id": "g_hardline", "invert": True}, "critical": True},
            {"id": "hedging", "kind": "ablate", "site": "resid_post", "layers": L2, "rank": 1,
             "tensors": {"basis": "op.hedging.basis", "alpha": "op.hedging.alpha"},
             "strength": {"unit": "alpha", "default": 0.7, "min": 0.0, "max": 1.0},
             "apply": {"positions": "sampled", "phases": ["answer"]}},
            {"id": "concise", "kind": "add", "site": "resid_post", "layers": L3,
             "tensors": {"vector": "op.concise.vector"},
             "strength": {"unit": "resid_norm_rel_static", "default": 0.1, "min": -0.3, "max": 0.3},
             "apply": {"positions": "sampled", "phases": ["answer"]},
             "schedule": {"type": "piecewise_linear", "over": "phase_token_index",
                          "knots": [[0, 1.0], [256, 1.0], [1024, 0.4]]}}],
        "calibration": {  # stand-in values, not measurements
            "curves": [{"metric": "suite.metric", "suite_digest": ZERO, "monotone": "dec", "op": "refusal",
                        "points": [[0.0, 0.5, 0.4, 0.6], [1.0, 0.5, 0.4, 0.6]]}],
            "operating_points": {"default": 1.0, "conservative": 0.6, "max_safe": 1.3},
            "cliffs": [{"metric": "suite.other", "op": "refusal", "s_threshold": 1.4, "note": "placeholder"}]},
        "provenance": {"producer": {"tool": "tenet", "version": "0", "commit": "0"},
                       "method": {"name": "placeholder", "extraction_site": "resid_post", "token_positions": "prompt[-1]"},
                       "datasets": [{"role": "positive", "uri": "example/data@rev", "sha256": "0" * 64, "n": 512}],
                       "seed": 1234, "created": "2026-12-09T00:00:00Z"},
        "scorecard": {"entries": []},
        "signatures": [],
    }

def orth(n: int, k: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(n * 10 + k)
    return torch.stack([torch.linalg.qr(torch.randn(2048, k, generator=g))[0].T.contiguous() for _ in range(n)])

def test_spec_example_round_trips(tmp_path):
    tensors = {"op.refusal.basis": orth(len(L1), 2), "op.refusal.alpha": torch.ones(len(L1), 2),
               "op.hedging.basis": orth(len(L2), 1), "op.hedging.alpha": torch.ones(len(L2), 1),
               "op.concise.vector": torch.ones(len(L3), 2048), "gate.g_hardline.w": torch.ones(2048),
               "info.resid_norm_median": torch.ones(28)}
    path = tmp_path / "example.tenet.safetensors"
    digests = write_file(path, example(), tensors)
    sf = read_file(path)
    assert sf.digests == digests
    assert sf.manifest.binding.derivatives.policy == "fingerprint"
    assert sf.manifest.calibration.curves[0].op == "refusal" and sf.manifest.provenance.seed == 1234
    assert sf.manifest.scorecard.entries == []
    out = sf.manifest.to_json_obj()  # only ops gain filled-in defaults here
    assert {k: v for k, v in out.items() if k not in ("ops", "digests")} == {k: v for k, v in example().items() if k != "ops"}
    entry = {"id": "e1", "suite": {"name": "suite", "digest": ZERO}, "metric": "suite.metric", "value": 0.0,
             "stack": [{"behavior_digest": digests.behavior_digest, "strength": 1.0}], "results_digest": ZERO}
    scored = write_file(path, {**example(), "scorecard": {"entries": [entry]}}, tensors)  # appended score
    assert scored.behavior_digest == digests.behavior_digest and scored.content_digest != digests.content_digest
    assert read_file(path).manifest.scorecard.entries[0].stack[0].strength == 1.0
