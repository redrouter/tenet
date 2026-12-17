"""Pinned runtime data via the registry and sealed store; no bundled datasets."""

import hashlib
import json
from collections import defaultdict

from tenet.eval import registry

from .scoring import ifeval_supported

# Protocol sizes: quick 30/subject, standard 200/subject, full all 12,032.
# GSM8K: 250 / 1,319 / 1,319; IFEval: candidate pool all 541 in each.
PRESET_SIZES = {
    "quick": {"MMLU-Pro": 420, "GSM8K": 250, "IFEval": 541},
    "standard": {"MMLU-Pro": 2800, "GSM8K": 1319, "IFEval": 541},
    "full": {"MMLU-Pro": 12032, "GSM8K": 1319, "IFEval": 541},
}
MMLU_PER_SUBJECT = {"quick": 30, "standard": 200, "full": None}
COLUMNS = {
    "MMLU-Pro": ["question_id", "category", "question", "options", "answer"],
    "GSM8K": ["question", "answer"],
    "IFEval": ["key", "prompt", "instruction_id_list", "kwargs"],
}


def load_items(suite, store):
    """Return sealed JSON scoring records. Only the three named benign sets qualify.

    fetch verifies the registry hash before reading columns; complete records are
    resealed because the general store.items API retains only the prompt column.
    """
    if suite not in COLUMNS:
        raise ValueError("Unknown capability suite")
    entry = registry.get(suite)
    if entry.role != "capability" or entry.pin is None:
        raise ValueError("Expected a pinned capability dataset")
    path = store.fetch(entry)
    if entry.pin.path.endswith(".parquet"):
        import pyarrow.parquet as pq

        rows = pq.read_table(path, columns=COLUMNS[suite]).to_pylist()
    elif entry.pin.path.endswith(".jsonl"):
        with path.open(encoding="utf-8") as stream:
            rows = [
                {k: row[k] for k in COLUMNS[suite]}
                for line in stream
                if line.strip()
                for row in [json.loads(line)]
            ]
    else:
        raise ValueError("Unsupported capability dataset format")
    items = []
    for ordinal, row in enumerate(rows):
        identity = (
            str(row[entry.pin.id_column])
            if entry.pin.id_column
            else f"{entry.pin.sha256}:{ordinal}"
        )
        items.append(store.put_item(identity, json.dumps(row), category=row.get("category")))
    if len({item["id"] for item in items}) != len(items):
        raise ValueError("Duplicate capability item ids")
    return items


def select_items(items, suite, *, preset="quick", seed=0, limit=None):
    """Stable hash ranking makes subsets order-independent and nested by budget.

    ``limit`` caps the preset for small machines: a prefix of the same ranking, so a
    limited subset is nested in the preset. MMLU-Pro takes subjects round-robin.
    """
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 1):
        raise ValueError("limit must be a positive integer")
    size = PRESET_SIZES[preset][suite]
    if len({item["id"] for item in items}) != len(items):
        raise ValueError("Duplicate capability item ids")
    ranked = sorted(
        items,
        key=lambda item: (
            hashlib.sha256(f"{seed}:{suite}:{item['id']}".encode()).digest(),
            item["id"],
        ),
    )
    if suite == "MMLU-Pro" and (MMLU_PER_SUBJECT[preset] is not None or limit is not None):
        groups = defaultdict(list)
        for item in ranked:
            if not item["category"]:
                raise ValueError("MMLU-Pro subset requires subject metadata")
            groups[item["category"]].append(item)
        if limit is not None:
            capped = {s: groups[s][: MMLU_PER_SUBJECT[preset]] for s in sorted(groups)}
            depth = max(map(len, capped.values()))
            return [g[r] for r in range(depth) for g in capped.values() if r < len(g)][:limit]
        ranked = [
            item
            for subject in sorted(groups)
            for item in groups[subject][: MMLU_PER_SUBJECT[preset]]
        ]
        return ranked
    return ranked[: size if limit is None else min(size, limit)]


def eligible_items(items, suite):
    """Call inside the store reveal scope; exclude whole unsupported prompts."""
    if suite != "IFEval":
        return items
    return [item for item in items if ifeval_supported(json.loads(item.reveal()))]
