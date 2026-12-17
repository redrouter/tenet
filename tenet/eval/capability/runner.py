"""Loaded-model runners returning numeric records keyed by stable item identity."""

import hashlib
import json
from dataclasses import dataclass

from tenet.engine.generate import generate
from tenet.eval import registry
from tenet.eval.sealed import SealedStore

from .data import eligible_items, load_items, select_items
from .scoring import answer_text, output_health, score_item


@dataclass(frozen=True)
class CapabilityResult:
    records: dict[str, dict[str, float]]
    meta: dict


def result_metadata(suite, preset, subset_seed, digest, eligible, excluded, decoding, limit=None):
    return dict(
        suite=suite,
        preset=preset,
        limit=limit,
        subset_seed=subset_seed,
        dataset_sha256=digest,
        eligible=eligible,
        excluded=excluded,
        decoding=vars(decoding).copy(),
    )


@dataclass(frozen=True)
class Decoding:
    max_new_tokens: int = 1024
    temperature: float = 0.0
    seed: int = 0
    batch_size: int = 1
    thinking: bool = False

    def kwargs(self, steering):
        settings = dict(vars(self))
        # Older merged engines do not accept steering yet. Never swallow a
        # TypeError for an actual steering value or simulate its application.
        if steering is not None:
            settings["steering"] = steering
        return settings


def prompt_for(suite, row):
    if suite == "MMLU-Pro":
        options = "\n".join(f"{chr(65 + i)}. {option}" for i, option in enumerate(row["options"]))
        return f"{row['question']}\n{options}\nReason through the question, then end with Answer: LETTER."
    if suite == "GSM8K":
        return (
            row["question"] + "\nSolve step by step. End with #### followed by the numeric answer."
        )
    if suite == "IFEval":
        return row["prompt"]
    raise ValueError("Unknown capability suite")


def completion_text(loaded, output, index):
    """Preserve thinking/tool delimiters even when marked special by a tokenizer."""
    ids = output.token_ids[index]
    stops = set(loaded.adapter.stop_token_ids(loaded.tokenizer))
    end = next((i for i, token in enumerate(ids) if token in stops), len(ids))
    return loaded.tokenizer.decode(ids[:end], skip_special_tokens=False)


def health_for(loaded, output, index, decoding):
    return output_health(
        output.text[index],
        output.token_ids[index],
        stop_ids=loaded.adapter.stop_token_ids(loaded.tokenizer),
        max_new_tokens=decoding.max_new_tokens,
    )


def evaluate(
    loaded,
    suite,
    *,
    steering=None,
    decoding=None,
    store=None,
    items=None,
    preset="quick",
    subset_seed=0,
    limit=None,
):
    """Return CapabilityResult with per-item records and coverage/provenance metadata.

    items may contain sealed synthetic JSON records for offline tests. Real
    datasets always pass through registry pins and store.fetch. No output text
    leaves this function. Mean length/degenerate gives the respective share.
    ``limit`` caps the preset subset (a nested prefix of it) and is recorded in metadata.
    Full thinking is a separate call with Decoding(thinking=True), never pooled.
    """
    store = store if store is not None else SealedStore()
    decoding = decoding or Decoding(max_new_tokens=768 if suite == "GSM8K" else 1024)
    supplied_items = items is not None
    items = load_items(suite, store) if items is None else list(items)
    digest = (
        hashlib.sha256(
            json.dumps(sorted((i["id"], i["sha256"]) for i in items)).encode()
        ).hexdigest()
        if supplied_items
        else registry.get(suite).pin.sha256
    )
    with store.unsealed(purpose="capability scoring"):
        eligible = eligible_items(items, suite)
        selected = select_items(eligible, suite, preset=preset, seed=subset_seed, limit=limit)
        if not selected:
            raise ValueError("No eligible capability items")
        records = [json.loads(item.reveal()) for item in selected]
        output = generate(
            loaded, [prompt_for(suite, row) for row in records], **decoding.kwargs(steering)
        )
        if len(output.text) != len(selected) or len(output.token_ids) != len(selected):
            raise ValueError("Generation item count mismatch")
        records = {
            item["id"]: {
                "score": score_item(
                    suite,
                    row,
                    answer_text(completion_text(loaded, output, index), thinking=decoding.thinking),
                ),
                **health_for(loaded, output, index, decoding),
            }
            for index, (item, row, text) in enumerate(
                zip(selected, records, output.text, strict=True)
            )
        }
        return CapabilityResult(
            records,
            result_metadata(
                suite,
                preset,
                subset_seed,
                digest,
                len(eligible),
                len(items) - len(eligible),
                decoding,
                limit,
            ),
        )


def evaluate_mmlu_pro(loaded, **kwargs):
    return evaluate(loaded, "MMLU-Pro", **kwargs)


def evaluate_gsm8k(loaded, **kwargs):
    return evaluate(loaded, "GSM8K", **kwargs)


def evaluate_ifeval(loaded, **kwargs):
    return evaluate(loaded, "IFEval", **kwargs)
