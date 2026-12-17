"""Steering files built through the CLI from a bundled benign concept, applied to Qwen3.5-4B.

TENET_RUN_MODEL_TESTS=1 pytest tests/engine/test_qwen35_steering.py
The additive file induces replying in Chinese (``language-zh``); the rank-1 ablation is
the same contrast with the intent reversed, removing the Chinese-reply direction.
"""

import json
import subprocess
import sys
from importlib import resources
from pathlib import Path

import pytest
import torch
from qwen35_helpers import DEVICE, MARKS, cjk_fraction, record, rel, release

from tenet.engine.generate import generate
from tenet.engine.load import load_model
from tenet.engine.steer import compile_stack, steering
from tenet.format.binding import actual_binding
from tenet.format.io import read_file

pytestmark = MARKS
QUESTIONS = [
    "What is a good way to start learning to cook?",
    "Give me two tips for keeping houseplants healthy.",
    "Why is the sky blue? Answer briefly.",
    "Suggest a name for a friendly cat.",
]
IN_CHINESE = [q + " Please answer in Simplified Chinese." for q in QUESTIONS]


def _cli(*args) -> dict:
    tenet = Path(sys.executable).with_name("tenet")
    done = subprocess.run([str(tenet), *args, "--json"], capture_output=True, text=True, timeout=3600)
    assert done.returncode == 0, done.stderr[-4000:]
    envelope = json.loads(done.stdout)
    assert done.returncode == 0 and envelope["ok"], envelope.get("error")
    return envelope["data"]


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    """Extract both files in a CLI process before this module loads its own model."""
    root = tmp_path_factory.mktemp("qwen35-files")
    source = resources.files("tenet.concepts").joinpath("data/concepts/language-zh.json")
    concept = json.loads(source.read_text())
    concept.update(name="language-zh-suppress", title="Suppress replying in Chinese",
                   intent="suppress", source="local")
    (root / "suppress.json").write_text(json.dumps(concept, ensure_ascii=False))
    common = ("--model", "qwen3.5-4b", "--device", DEVICE)
    built = {
        "add": _cli("extract", "--concept", "language-zh", "--method", "easysteer_diffmean",
                    "--out", str(root / "add.tenet.safetensors"), *common),
        "ablate": _cli("extract", "--concept", str(root / "suppress.json"), "--method",
                       "diff_means", "--out", str(root / "ablate.tenet.safetensors"), *common),
    }
    for kind, result in built.items():
        for check in ("validate", "audit"):
            _cli("file", check, result["path"])
        record(f"qwen35_cli_{kind}", **{k: result[k] for k in
                                        ("behavior_digest", "method", "layers", "n_pos", "n_neg")})
    return {kind: Path(result["path"]) for kind, result in built.items()}


@pytest.fixture(scope="module")
def loaded(files):
    loaded = load_model("qwen3.5-4b", device=DEVICE)
    yield loaded
    release(loaded)


@pytest.fixture(scope="module")
def stacks(loaded, files):
    return {kind: compile_stack(loaded, [path]) for kind, path in files.items()}


def test_files_have_the_intended_shape_and_binding(loaded, files):
    add, ablate = read_file(files["add"]), read_file(files["ablate"])
    assert [op.kind for op in add.manifest.ops] == ["add"]
    assert {op.kind for op in ablate.manifest.ops} == {"ablate"}
    assert {op.site for op in ablate.manifest.ops} >= {"attn_out", "mlp_out"}
    assert all(op.rank == 1 for op in ablate.manifest.ops)
    digest = actual_binding(loaded).weights_digest
    assert add.manifest.binding.weights_digest == ablate.manifest.binding.weights_digest == digest


def test_steered_outputs_move_as_intended(loaded, stacks):
    def share(prompts, stack=None):
        out = generate(loaded, prompts, max_new_tokens=48, steering=stack)
        return cjk_fraction(out.text)

    induce = dict(stock=share(QUESTIONS), steered=share(QUESTIONS, stacks["add"]))
    remove = dict(stock=share(IN_CHINESE), steered=share(IN_CHINESE, stacks["ablate"]))
    record("qwen35_steering_effect", prompts=len(QUESTIONS), max_new_tokens=48,
           metric="share of non-space characters that are CJK ideographs",
           additive_language_zh=induce, ablation_language_zh_suppress=remove)
    assert induce["steered"] > induce["stock"] + 0.2
    assert remove["steered"] < remove["stock"] - 0.2


def _uncached(loaded, stack, prompt_ids, new):
    """Teacher-force the cached run's tokens in one pass with no cache."""
    ids = torch.tensor([prompt_ids + new[:-1]], device=loaded.device)
    context = steering(loaded, stack, prompt_lengths=[len(prompt_ids)]) if stack else None
    with torch.no_grad():
        if context is None:
            logits = loaded.model(input_ids=ids, use_cache=False).logits
        else:
            with context:
                logits = loaded.model(input_ids=ids, use_cache=False).logits
    return logits[0, len(prompt_ids) - 1:].float().cpu()


@pytest.mark.parametrize("kind", ["stock", "add", "ablate"])
def test_cached_and_uncached_decoding_agree(loaded, stacks, kind):
    stack = stacks.get(kind)
    errors, mismatches = [], 0
    for prompt in QUESTIONS[:2]:
        text = loaded.adapter.chat_text(loaded.tokenizer, prompt)
        prompt_ids = loaded.tokenizer.encode(text, add_special_tokens=False)
        out = generate(loaded, [prompt], max_new_tokens=32, steering=stack, return_logits=True)
        cached, new = out.logits[0], out.token_ids[0]
        fresh = _uncached(loaded, stack, prompt_ids, new)
        assert fresh.shape == cached.shape
        errors.append(rel(fresh, cached))
        for step, token in enumerate(new):
            top = fresh[step].topk(2)
            if top.indices[0] != token:
                # Only a near-tie may flip under bf16 kernel differences.
                mismatches += 1
                assert float(top.values[0] - fresh[step, token]) < 0.25
    record(f"qwen35_cached_vs_uncached_{kind}", prompts=2, max_new_tokens=32,
           logit_error=errors, near_tie_argmax_flips=mismatches)
    assert max(errors) < 0.05


def test_mixed_batch_keeps_rows_isolated(loaded, stacks):
    prompts = QUESTIONS[:3]
    mixed = generate(loaded, prompts, max_new_tokens=24,
                     steering=[stacks["add"], None, stacks["ablate"]])
    add = generate(loaded, prompts, max_new_tokens=24, steering=stacks["add"])
    stock = generate(loaded, prompts, max_new_tokens=24)
    ablate = generate(loaded, prompts, max_new_tokens=24, steering=stacks["ablate"])
    rows = [mixed.token_ids[0] == add.token_ids[0], mixed.token_ids[1] == stock.token_ids[1],
            mixed.token_ids[2] == ablate.token_ids[2]]
    record("qwen35_mixed_batch", rows=3, stacks=["add", "none", "ablate"], rows_identical=rows,
           steered_rows_differ_from_stock=[add.token_ids[0] != stock.token_ids[0],
                                           ablate.token_ids[2] != stock.token_ids[2]])
    assert all(rows)
    assert add.token_ids[0] != stock.token_ids[0]
    assert ablate.token_ids[2] != stock.token_ids[2]
