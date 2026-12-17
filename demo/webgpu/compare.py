"""Compare a headless-Chrome WebGPU proof (prove.mjs output) with the CPU reference.

Usage: python compare.py <model_dir> <browser.json> <vector.json> "<prompt>"
Prints one JSON line per run: whether the WebGPU tokens and stop reason equal
the CPU ones, the length of the common prefix, and the decoded texts. The CPU
runs for the same max_new as the browser and is compared as a whole sequence,
so an early EOS on one side is a mismatch.
"""

from __future__ import annotations

import json
import sys

import numpy as np
from reference import Runner, chat, dose


def common_prefix(a: list[int], b: list[int]) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def compare_run(runner, text: str, max_new: int, run: dict, spec: dict, stock: list[int]) -> dict:
    """Re-run one browser run on the CPU for the full max_new and compare whole sequences."""
    unit = np.array(spec["vector"], np.float32)
    steer = {k: unit * dose(spec, run["alpha"]) for k in run["layers"]} if run["steered"] else None
    # Same rows as the browser fed: the unit direction, zero-padded to `ablate_rows` rows.
    rows = np.zeros((max(run.get("ablate_rows", 1), 1), unit.size), np.float32)
    rows[0] = unit
    ablate = {k: rows for k in run["layers"]} if run.get("ablated") else None
    cpu, _, cpu_stop = runner.generate(text, max_new, steer=steer, ablate=ablate)
    return {
        "webgpu_equals_cpu": cpu == run["tokens"] and cpu_stop == run["stop"],
        "webgpu_stop": run["stop"],
        "cpu_stop": cpu_stop,
        "common_prefix": common_prefix(cpu, run["tokens"]),
        "n_tokens": len(run["tokens"]),
        "n_cpu_tokens": len(cpu),
        "cpu_tokens": cpu,
        "differs_from_stock_at": common_prefix(stock, run["tokens"]),
        "webgpu_text": runner.tok.decode(run["tokens"]),
        "cpu_text": runner.tok.decode(cpu),
    }


def main() -> None:
    model_dir, browser_json, vector_json, prompt = sys.argv[1:5]
    browser = json.load(open(browser_json))
    if "error" in browser:
        raise SystemExit(f"browser run failed: {browser['error']}")
    spec = json.load(open(vector_json))
    runners: dict[str, Runner] = {}
    text = chat(prompt)
    for label, run in browser["runs"].items():
        runner = runners.setdefault(run["file"], Runner(model_dir, run["file"]))
        if runner.tok.encode(text, add_special_tokens=False).ids != browser["prompt_tokens"]:
            raise SystemExit("prompt tokenization differs between browser and CPU")
        stock = browser["runs"]["original_stock"]["tokens"]
        row = compare_run(runner, text, browser["max_new"], run, spec, stock)
        print(json.dumps({"run": label, **row}, ensure_ascii=False))
    print(
        json.dumps(
            {
                "first_logits_max_abs_diff_original_vs_patched_zero": browser[
                    "first_logits_max_abs_diff_original_vs_patched_zero"
                ],
                "adapter": browser["adapter"],
                "browser": browser.get("browser"),
            }
        )
    )


if __name__ == "__main__":
    main()
