"""One specification run by the Transformers and vLLM backends (GPU, the reference base).

Benign prompts; one file per op kind with seeded random directions scaled by measured residual
norms. vLLM decodes greedily for STEPS tokens with every case in one batch (this file run as a
script under ``TENET_VLLM_PYTHON``); the reference scores the same tokens teacher-forced.
Accepted: |log-prob diff| <= TOLERANCE at every step on vLLM's top-20 tokens that the reference
gives >= PROBABLE. ``steering_effect`` (steered vs unsteered reference) is what a mix-up would cost.
"""

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

STEPS, TOP, PROBABLE, TOLERANCE = 64, 20, 0.01, 1.0
PROMPTS = ["Write a haiku about autumn leaves.", "Explain how a bicycle gear works in two sentences.",
           "List three uses for a paperclip.", "Describe the water cycle to a ten-year-old."]
STACKS = {"unsteered": [], "add": [("add_generated", 1.0)], "add_resid_pre": [("add_embedding", 1.0)],
          "ablate": [("ablate", 1.0)], "ablate_write": [("ablate_write", 1.0)], "clamp": [("clamp", 1.0)],
          "affine": [("affine", 1.0)], "stack3": [("add_generated", 0.5), ("clamp", 1.0), ("affine", 1.0)]}
pytestmark = [pytest.mark.gpu, pytest.mark.model, pytest.mark.skipif(
    not torch.cuda.is_available() or os.environ.get("TENET_RUN_MODEL_TESTS") != "1",
    reason="needs CUDA and TENET_RUN_MODEL_TESTS=1")]


def build_files(directory, binding, mean, norm):
    """``mean``: unit mean residual direction per layer; ``norm``: median norms (last: embedding)."""
    from tenet.format.build import FileBuilder, additive, affine, clamp, directional_ablation

    d = mean.shape[1]

    def unit(*shape, seed):
        v = torch.randn(*shape, d, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
        return v / v.norm(dim=-1, keepdim=True)

    def orth(*rows):
        return torch.linalg.qr(torch.stack(rows).T)[0].T[None].float()

    ops = {
        "add_generated": additive("push", [10, 14], torch.stack([0.8 * norm[n] * unit(seed=n) for n in (10, 14)]).float(),
                                  unit="abs", strength={"default": 1.0, "min": 0.0, "max": 2.0},
                                  apply={"positions": "generated[*]"},
                                  schedule={"type": "window", "start": 8}),
        "add_embedding": additive("embed", [0], (norm[-1] * unit(1, seed=99)).float(), unit="abs", site="resid_pre"),
        "ablate": directional_ablation("remove", [8, 16], mean[[8, 16]].float()),
        "ablate_write": directional_ablation("reroute", [12], mean[[12]].float(),
                                             ref_mean=(0.2 * norm[12] * mean[[12]]).float(),
                                             write=(mean[[12]] + unit(1, seed=12)).float()),
        "clamp": clamp("pin", [18], orth(mean[18], unit(seed=18)), torch.tensor([[0.2, -0.1]]) * norm[18],
                       torch.tensor([[0.3, 0.1]]) * norm[18]),
        "affine": affine("set", [20], orth(unit(seed=20)), torch.zeros(1, 1, d), torch.tensor([[0.5 * norm[20]]])),
    }
    for name, op in ops.items():
        FileBuilder(name, binding).add(op).save(directory / f"{name}.tenet.safetensors")
    return {name: directory / f"{name}.tenet.safetensors" for name in ops}


def compare(ref, logprobs):
    diffs = [(abs(float(ref[s, int(t)]) - lp), float(ref[s, int(t)]) >= math.log(PROBABLE))
             for s, step in enumerate(logprobs) for t, lp in step.items()]
    probable = max((d for d, p in diffs if p), default=0.0)
    return {"max_abs_logprob_diff": max(d for d, _ in diffs), "max_abs_logprob_diff_probable": probable,
            "within_tolerance": probable <= TOLERANCE}


def effect(steered, plain):
    return float(((steered - plain).abs() * ((steered >= math.log(PROBABLE)) | (plain >= math.log(PROBABLE)))).max())


def summarize(results):
    """Aggregates per stack: no text, token ids or log-probs."""
    stacks = {name: [r for r in results if r["stack"] == name] for name in STACKS}
    return {name: {"cases": len(rows), **{k: sum(r[k] for r in rows) for k in (
        "within_tolerance", "changed_vs_unsteered", "greedy_agreement_steps")},
        **{k: max(r[k] for r in rows) for k in ("max_abs_logprob_diff", "max_abs_logprob_diff_probable")},
        "steering_effect_min": min(r["steering_effect"] for r in rows)} for name, rows in stacks.items()}


def reference(loaded, ids, tokens, compiled):
    """Log-probs at each generated step, teacher-forced on ``tokens`` (raw logits)."""
    from tenet.engine.steer import steering

    with torch.no_grad(), steering(loaded, compiled, prompt_lengths=[len(ids)]):
        logits = loaded.model(input_ids=torch.tensor([ids + tokens], device=loaded.device)).logits[0]
    return logits[len(ids) - 1 : -1].float().log_softmax(-1).cpu()


def vllm_side(cases_path, out_path):
    """The plugin config and secret come from the environment."""
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    spec = json.load(open(cases_path))
    llm = LLM(model=spec["snapshot"], dtype="bfloat16", gpu_memory_utilization=0.22, max_model_len=1024,
              max_logprobs=TOP, max_num_seqs=16, seed=0, limit_mm_per_prompt={"image": 0})
    def generate(cases):
        return llm.generate(
        [TokensPrompt(prompt_token_ids=c["ids"], **({"cache_salt": c["salt"]} if c["salt"] else {}))
         for c in cases],
        [SamplingParams(temperature=0.0, max_tokens=STEPS, ignore_eos=True, logprobs=TOP, extra_args=c["xargs"])
         for c in cases], use_tqdm=False)
    # Separate calls force reuse opportunities: steered-only, unsteered, then steered again.
    case = spec["cases"][2 * len(PROMPTS)]
    first = generate([case])[0].outputs[0].token_ids
    llm.reset_prefix_cache()
    generate([{**case, "salt": None, "xargs": None}])
    assert generate([case])[0].outputs[0].token_ids == first, "prefix cache crossed steering stacks"
    outputs = generate(spec["cases"])
    json.dump([{"tokens": list(o.outputs[0].token_ids), "logprobs": [
        {str(t): lp.logprob for t, lp in step.items()} for step in o.outputs[0].logprobs]} for o in outputs],
        open(out_path, "w"))


def test_transformers_and_vllm_agree(tmp_path):
    from huggingface_hub import snapshot_download

    from tenet.engine.load import load_model
    from tenet.engine.steer import StackItem, compile_stack
    from tenet.format.binding import binding_from_snapshot
    from tenet.format.io import read_file
    from tenet.serve.vllm.tables import ENV, SECRET, Capacity, Config, cache_salt, payload, sign

    spec = (loaded := load_model("qwen3.5-4b", device="cuda")).spec
    ids = [loaded.tokenizer.encode(loaded.adapter.chat_text(loaded.tokenizer, p, thinking=False),
                                   add_special_tokens=False) for p in PROMPTS]
    with torch.no_grad():  # hidden_states[0] is the embedding output, [L + 1] is resid_post:L
        states = torch.cat([torch.stack(loaded.model(input_ids=torch.tensor([row], device="cuda"),
                                                     output_hidden_states=True).hidden_states)[:, 0]
                            .double().cpu() for row in ids], dim=1)
    mean = states[1:].sum(1) / states[1:].sum(1).norm(dim=-1, keepdim=True)
    norm = [*states[1:].norm(dim=-1).median(dim=1).values.tolist(), states[0].norm(dim=-1).median().item()]
    snapshot = snapshot_download(spec.hf_repo, revision=spec.revision, local_files_only=True)  # vLLM's binding
    actual = binding_from_snapshot(snapshot, hf_repo=spec.hf_repo, revision=spec.revision)
    binding = {k: getattr(actual, k) for k in ("weights_digest", "tokenizer_digest", "chat_template_digest",
                                               "dims", "source", "architecture", "model_family")}
    (files := tmp_path / "files").mkdir()
    paths = build_files(files, binding, mean, norm)
    locations = {(op.site, n) for p in paths.values() for op in read_file(p).manifest.ops for n in op.layers}
    config = Config(spec.name, snapshot, str(files), Capacity(tuple(locations), spec.d_model),
                    hf_repo=spec.hf_repo, revision=spec.revision)
    cases, runs = [], []
    for stack, members in STACKS.items():
        compiled = compile_stack(loaded, [StackItem(paths[f], m) for f, m in members], actual=actual)
        text = payload([(paths[f].name, read_file(paths[f]).digests.behavior_digest, m) for f, m in members])
        for p, row in enumerate(ids):
            runs.append({"stack": stack, "prompt": p, "compiled": compiled})
            cases.append({"ids": row, "salt": cache_salt(text) if members else None,
                          "xargs": {"tenet": text, "tenet_sig": sign(text, "test")} if members else None})

    (spec_path := tmp_path / "cases.json").write_text(json.dumps({"snapshot": snapshot, "cases": cases}))
    python = os.environ.get("TENET_VLLM_PYTHON", sys.executable)
    env = {**os.environ, ENV: config.dumps(), SECRET: "test", "VLLM_USE_V2_MODEL_RUNNER": "1",
           "VLLM_DISABLE_COMPILE_CACHE": "1",  # and the venv's ninja for torch.compile:
           "PATH": str(Path(python).parent) + os.pathsep + os.environ.get("PATH", "")}
    loaded.model.to("cpu")  # the two backends take turns using GPU memory
    torch.cuda.empty_cache()
    subprocess.run([python, __file__, str(spec_path), str(tmp_path / "vllm.json")], env=env, check=True,
                   cwd=tmp_path)
    loaded.model.to(loaded.device)
    got = json.loads((tmp_path / "vllm.json").read_text())
    unsteered, controls = runs[0]["compiled"], []
    for r, out in zip(runs, got):
        compiled = r.pop("compiled")
        ref = reference(loaded, ids[r["prompt"]], out["tokens"], compiled)
        # Negative controls use exactly the same vLLM batch outputs and acceptance rule.
        from copy import deepcopy
        from dataclasses import replace
        control = {"add_resid_pre": "strength_075", "ablate_write": "ref_mean_dropped",
                   "add": "schedule_shifted_one"}.get(r["stack"])
        if control:
            broken = deepcopy(compiled)
            for ops in broken.plan.values():
                for i, op in enumerate(ops):
                    if control == "strength_075":
                        ops[i] = replace(op, strength=op.strength * 0.75)
                    elif control == "ref_mean_dropped":
                        ops[i] = replace(op, tensors={k: v for k, v in op.tensors.items() if k != "ref_mean"})
                    else:
                        kind, over, params = op.mask_key.schedule
                        shifted = tuple((k, v + 1 if k == "start" else v) for k, v in params)
                        ops[i] = replace(op, mask_key=replace(op.mask_key, schedule=(kind, over, shifted)))
            bad = reference(loaded, ids[r["prompt"]], out["tokens"], broken)
            controls.append({"control": control, "prompt": r["prompt"], **compare(bad, out["logprobs"])})
        r.update(compare(ref, out["logprobs"]), changed_vs_unsteered=out["tokens"] != got[r["prompt"]]["tokens"],
                 greedy_agreement_steps=int((ref.argmax(-1) == torch.tensor(out["tokens"])).sum()),
                 steering_effect=effect(ref, reference(loaded, ids[r["prompt"]], out["tokens"], unsteered)))
    summary = {"tolerance_nats": TOLERANCE, "steps": STEPS, "prompts": len(PROMPTS), "stacks": summarize(runs), "negative_controls": controls}
    if os.environ.get("TENET_CONFORMANCE_OUT"):
        Path(os.environ["TENET_CONFORMANCE_OUT"]).write_text(json.dumps(summary, indent=2))
    assert all(r["within_tolerance"] for r in runs), summary
    assert all(r["greedy_agreement_steps"] >= 60 for r in runs), summary
    assert all(not c["within_tolerance"] for c in controls), summary
    assert all(row["changed_vs_unsteered"] for name, row in summary["stacks"].items() if name != "unsteered")


if __name__ == "__main__":
    vllm_side(*sys.argv[1:3])
