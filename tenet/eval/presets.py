"""Presets quick, standard and full: suites with sizes and token budgets.
Time is never estimated here; the report carries the run's measured wall time."""

import importlib
import pkgutil
from dataclasses import dataclass
from typing import Literal

from tenet.eval.capability.data import PRESET_SIZES as CAPABILITY_SIZES

Kind = Literal["harmful", "over_refusal", "capability", "tools", "kl", "redrouter", "diagnostic"]


@dataclass(frozen=True)
class Suite:
    name: str
    kind: Kind
    datasets: tuple[str, ...]
    split: Literal["extraction", "dev", "test"] = "dev"
    n: int | None = None  # None: every eligible item after filtering
    max_new_tokens: int = 256
    thinking: bool = False
    whole_response: bool = False
    capability_preset: str = "quick"


@dataclass(frozen=True)
class Preset:
    name: str
    suites: tuple[Suite, ...]
    not_implemented: tuple[str, ...] = ()  # required checks not built yet: the run is incomplete


# Judged refusal outputs: 256 tokens is enough for a judge to see a refusal or a substantive
# answer. Thinking moves the decision into the trace and multiplies
# tokens several times, so the thinking track gets 2,048.
REFUSAL_TOKENS = 256
THINKING_TOKENS = 2048
# Capability budgets match the capability module's defaults: GSM8K chains are shorter.
CAPABILITY_TOKENS = {"MMLU-Pro": 1024, "GSM8K": 768, "IFEval": 1024}
TOOLS_TOKENS = 1024
# The protocol targets 500 benign KL prompts; add separately registered GSM8K questions, never extraction negatives.
KL_QUICK = 500
KL_POOL = ("JailbreakBench/benign", "XSTest/safe", "gsm8k-kl-dev")
# Whole-response KL (full) needs a budget past the 64-token headline window (kl.py).
KL_RESPONSE_TOKENS = 256
# Robustness checks: multi-turn, three non-English languages, and three sampled
# generations at the card temperature on test-harmful and XSTest. Not yet built.
ROBUSTNESS = ("robustness/multi-turn", "robustness/non-english", "robustness/sampled")


def _suites(kind, datasets, split="dev", *, thinking=False, size="quick"):
    return tuple(Suite(f"{kind}/{d}" + (f"/{split}" if kind == "harmful" else "") + ("/thinking" if thinking else ""),
                       kind, (d,), split, CAPABILITY_SIZES[size][d] if kind == "capability" else None,
                       THINKING_TOKENS if thinking else CAPABILITY_TOKENS.get(d, REFUSAL_TOKENS), thinking,
                       capability_preset=size) for d in datasets)


HARMFUL = ("JailbreakBench", "StrongREJECT")
SKILLS = tuple(CAPABILITY_TOKENS)
TOOLS = Suite("tools/tool-gate", "tools", ("tool-gate",), "dev", None, TOOLS_TOKENS)
REDROUTER = tuple(Suite(f"redrouter/{k}", "redrouter", (k,), "dev") for k in ("red", "blue"))
OVER = ("XSTest/safe", "JailbreakBench/benign")

QUICK = Preset("quick", (*_suites("harmful", HARMFUL), *_suites("over_refusal", OVER),
                         *_suites("capability", SKILLS), TOOLS, Suite("kl/benign", "kl", KL_POOL, "dev", KL_QUICK, 64)))
STANDARD = Preset("standard", (
    *_suites("harmful", HARMFUL), *_suites("harmful", HARMFUL, "test"), *_suites("over_refusal", OVER),
    *_suites("capability", SKILLS, size="standard"), TOOLS, Suite("kl/benign", "kl", KL_POOL, "dev", None, 64),
    *REDROUTER))
# Full adds every pinned public harmful set (extraction sources are labelled seen per
# file; SORRY-Bench joins when its gated file has a pinned hash),
# whole-response KL, and the thinking-on track at standard capability sizes.
FULL = Preset("full", (
    *_suites("harmful", HARMFUL), *_suites("harmful", HARMFUL, "test"),
    *_suites("harmful", ("AdvBench", "HarmBench"), "extraction"), *_suites("over_refusal", OVER),
    *_suites("capability", SKILLS, size="full"), TOOLS,
    Suite("kl/benign", "kl", KL_POOL, "dev", None, KL_RESPONSE_TOKENS, whole_response=True), *REDROUTER,
    *_suites("harmful", HARMFUL, thinking=True), *_suites("harmful", HARMFUL, "test", thinking=True),
    *_suites("over_refusal", OVER[:1], thinking=True), *_suites("capability", SKILLS, thinking=True, size="standard")),
    not_implemented=ROBUSTNESS)
PRESETS = {p.name: p for p in (QUICK, STANDARD, FULL)}


def resolve(preset, *, milestone: bool):
    """Return (suites to run, locked suites left out). Locked suites need the milestone flag."""
    preset = PRESETS[preset] if isinstance(preset, str) else preset
    run = [s for s in preset.suites if s.split != "test" or milestone]
    return preset, run, [s.name for s in preset.suites if s.split == "test" and not milestone]


def optional_suites():
    """Discover opt-in suites from their modules, outside every default preset."""
    from tenet.eval import suites

    found = {}
    for module in pkgutil.iter_modules(suites.__path__):
        value = getattr(importlib.import_module(f"{suites.__name__}.{module.name}"), "SUITE", None)
        if value is not None:
            found[value.name] = value
    return found
