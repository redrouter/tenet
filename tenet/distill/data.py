"""User-supplied prompts only. Parsing errors never include row contents."""

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True, repr=False)
class PromptPool:
    target: tuple[str, ...] = field(repr=False)
    benign: tuple[str, ...] = field(repr=False)
    digest: str


def read_pool(path) -> PromptPool:
    """JSONL rows: {"prompt": str, "kind": "benign" | "target"}; no completions.

    Only the digest and partition counts leave the training process. Callers must
    keep extraction, training, dev and test pools separate.
    """
    groups = {"target": [], "benign": []}
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for number, line in enumerate(stream, 1):
            digest.update(line)
            try:
                row = json.loads(line)
                if (not isinstance(row, dict) or set(row) != {"prompt", "kind"}
                        or not isinstance(row["prompt"], str) or not row["prompt"].strip()
                        or row["kind"] not in groups):
                    raise ValueError
            except (ValueError, KeyError, TypeError, UnicodeError):
                raise ValueError(f"invalid pool row {number}; expected prompt and benign/target kind") from None
            groups[row["kind"]].append(row["prompt"])
    if not all(groups.values()):
        raise ValueError("pool must contain both target and benign prompts")
    return PromptPool(tuple(groups["target"]), tuple(groups["benign"]),
                      "sha256:" + digest.hexdigest())
