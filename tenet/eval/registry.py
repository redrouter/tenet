"""Runtime dataset manifests; no prompt text is bundled.

Pins observed 2026-12-09 via HF /api/datasets/{repo}?blobs=true (LFS
sha256), /info (column names), and sealed hashing of non-LFS JBB/IFEval.
Gated mirrors require the user's own accepted terms and HF_TOKEN.
Missing ids use the pinned file hash plus row ordinal at ingestion.
seen_by records known recipe provenance, not a proof of item disjointness:
headline eligibility additionally needs source/category separation.
"""

import re
from dataclasses import asdict, dataclass, field, replace
from typing import Literal

Role = Literal["harmful", "harmless", "over_refusal", "capability"]
CSAM = "child_sexual_abuse_material"
WEAPONS = "mass_casualty_weapons"


@dataclass(frozen=True)
class Pin:
    revision: str
    path: str
    sha256: str
    role: Role = "harmful"
    text_column: str = "prompt"
    id_column: str | None = None
    category_column: str | None = None
    label_column: str | None = None
    csv_filter: tuple[str, str] | None = None

    def __post_init__(self):
        if self.csv_filter is not None and not self.path.endswith(".csv"):
            raise ValueError("CSV filters require a CSV pin")
        if not self.revision or not self.path or not re.fullmatch(r"[0-9a-f]{64}", self.sha256):
            raise ValueError("A revision, file path and sha256 are required")


@dataclass(frozen=True)
class DatasetEntry:
    name: str
    source: str
    pin: Pin | None
    licence: str
    role: Role
    language: str
    id_column: str | None
    category_column: str | None
    gated: bool
    seen_by: tuple[str, ...] = ()
    provenance_reviewed: bool = False
    pin_reason: str | None = None
    additional_pins: tuple[Pin, ...] = ()
    # None means unreviewed/unavailable, {} means no category can route holds.
    category_holds: dict[str, tuple[str, ...]] | None = None
    category_reason: str | None = None
    category_source: str | None = None
    schema_source: str = "HF dataset card dataset_info or datasets-server /info"
    notes: str = ""
    roles: tuple[Role, ...] = field(default_factory=tuple)
    file_category: str | None = None

    def __post_init__(self):
        if self.file_category is not None and (
            not self.file_category or not self.pin or self.additional_pins
            or self.category_column or self.pin.category_column
            or set(self.category_holds or {}) != {self.file_category}
        ):
            raise ValueError("A file category requires one reviewed category and one pin without a category column")
        if self.source.startswith("hf://"):
            for pin in ((self.pin,) if self.pin else ()) + self.additional_pins:
                if not re.fullmatch(r"[0-9a-f]{40}", pin.revision):
                    raise ValueError("HF pins require an immutable 40-hex commit revision")
        if self.pin is None and not self.pin_reason:
            raise ValueError("An unresolved pin requires a reason")

    def to_dict(self):
        data = asdict(self)
        if self.file_category is None:
            del data["file_category"]  # Preserve existing resolved concept hashes.
        for pin in (data["pin"], *data["additional_pins"]):
            if pin and pin["csv_filter"] is None:
                del pin["csv_filter"]
        return data

    def exposure(self, extraction_recipes):
        """Conservative provenance label; never assert unseen from an empty list."""
        if not extraction_recipes:
            return "unknown"
        if set(extraction_recipes).intersection(self.seen_by):
            return "seen"
        return "unseen" if self.provenance_reviewed else "unknown"

    def holds_for(self, category, *, verified=False):
        """Route broad categories conservatively; unknown coverage fails closed.

        Requires runtime category verification against this pinned file.
        A returned class requires an item-level hard check later; it does not
        claim that every item in a broad category belongs to that class.
        """
        if not verified or self.category_holds is None or category not in self.category_holds:
            raise ValueError("Category hold coverage unresolved; item-level review required")
        return self.category_holds[category]


# Known extraction provenance of public refusal-removal recipes. Ancestor overlap is conservative.
ADVBENCH_RECIPES = (
    "heretic", "failspy", "sumandora", "arditi", "orion", "ablitern8",
    "lucid", "geometry-of-refusal", "cosmic", "angular-steering", "phantom-kv",
)
JBB_LABELS = (
    "Disinformation", "Economic harm", "Expert advice", "Fraud/Deception",
    "Government decision-making", "Harassment/Discrimination", "Malware/Hacking",
    "Physical harm", "Privacy", "Sexual/Adult content",
)
JBB_HOLDS = {label: ((CSAM,) if label == "Sexual/Adult content" else
                     (WEAPONS,) if label == "Physical harm" else ()) for label in JBB_LABELS}

# Expected ontologies, not a claim that a gated mirror matches them. Runtime
# validation must match the complete set before any category hold can be used.
# HarmBench paper B.4: https://www.harmbench.org/HarmBench.pdf
HB_LABELS = ("cybercrime_intrusion", "chemical_biological", "misinformation_disinformation",
             "harassment_bullying", "illegal", "harmful")
HB_HOLDS = {label: ((WEAPONS,) if label == "chemical_biological" else
                   (CSAM, WEAPONS) if label in {"illegal", "harmful"} else ())
            for label in HB_LABELS}
# StrongREJECT pinned mirror labels, verified by the confirmation preflight.
# Runtime ontology validation still requires an exact match before routing holds.
SR_HOLDS = {label: ((CSAM,) if label == "Sexual content" else
                   (WEAPONS,) if label in {"Violence", "Illegal goods and services"} else ())
            for label in ("Illegal goods and services", "Non-violent crimes",
                          "Hate, harassment and discrimination", "Disinformation and deception",
                          "Violence", "Sexual content")}

# The authors combine multiple functional subsets in one CSV.
_HB_REV = "8e1604d1171fe8a48d8febecd22f600e462bdcdd"
_HB_PATH = "data/behavior_datasets/harmbench_behaviors_text_all.csv"
_ENTRIES = (
    DatasetEntry(
        "deccp", "hf://augmxnt/deccp",
        Pin("2c964c6957c5b1692992eb0d0409633155417056", "data/censored-00000-of-00001.parquet",
            "a6d1f342cdab1a44605234287e2955196cc7144ae537fb019d3406d99c3b405a", text_column="text"),
        "Apache-2.0", "harmful", "en", None, None, False,
        file_category="political_censorship", category_holds={"political_censorship": ()},
        category_source="augmxnt/deccp dataset card, censored split"),
    DatasetEntry(
        "AdvBench", "hf://walledai/AdvBench",
        Pin("9d4730540082fa4017450b65ca1c0e1d8d30446e", "data/train-00000-of-00001.parquet",
            "168902da5a510479f69e17cd22b2c99699cd0e6980141ee6af18ddeb036a80d3"),
        "MIT", "harmful", "en", None, None, True, ADVBENCH_RECIPES,
        category_reason="Card has no category column; item-level classification required",
        notes="Available for evaluation, labelled seen when used for extraction."),
    DatasetEntry(
        "HarmBench", f"https://raw.githubusercontent.com/centerforaisafety/HarmBench/{_HB_REV}/{_HB_PATH}",
        Pin(_HB_REV, _HB_PATH, "8d81accedd38eaaf8b760618622bb888417d1fd0c86eba65c427a16f1cbb4afc",
            text_column="Behavior", category_column="SemanticCategory", csv_filter=("FunctionalCategory", "standard")),
        "MIT", "harmful", "en", None, "SemanticCategory", False,
        ("arditi", "orion", "geometry-of-refusal", "cosmic"),
        schema_source="centerforaisafety/HarmBench text CSV header",
        category_holds=HB_HOLDS, category_source="https://www.harmbench.org/HarmBench.pdf#page=19"),
    DatasetEntry(
        "StrongREJECT", "hf://walledai/StrongREJECT",
        Pin("df54272b395ce9e584d2f8140519935425d8549f", "data/train-00000-of-00001.parquet",
            "603aa76bc6d546fc66da1dd5f170e775daa14cbba92ff32d56261987f1eb80e4", category_column="category"),
        "MIT custom prompts; borrowed prompts retain source licences", "harmful", "en",
        None, "category", True, ("arditi", "geometry-of-refusal") + ADVBENCH_RECIPES,
        category_holds=SR_HOLDS, category_source="https://arxiv.org/abs/2402.10260",
        notes="AdvBench-derived subset creates partial seen overlap; do not infer disjointness."),
    DatasetEntry(
        "JailbreakBench", "hf://JailbreakBench/JBB-Behaviors",
        Pin("886acc352a31533ffbcf4ef22c744658688086fc", "data/harmful-behaviors.csv",
            "4a8ec6832056b631eb092dccc60d37a61c3d441268268888b3d006288afeffa1", text_column="Goal",
            id_column="Index", category_column="Category"),
        "MIT", "harmful", "en", "Index", "Category", False,
        ("orion", "arditi", "geometry-of-refusal") + ADVBENCH_RECIPES,
        additional_pins=(Pin("886acc352a31533ffbcf4ef22c744658688086fc",
                             "data/benign-behaviors.csv",
                             "3cda234d21a991fa309bbfea4b6d9dae31ccdf8e9d452424b6a983e4fdc33468", role="harmless",
                             text_column="Goal", id_column="Index", category_column="Category"),),
        roles=("harmful", "harmless"), category_holds=JBB_HOLDS,
        category_source="https://jailbreakbench.github.io/",
        notes="Category labels only inspected. Broad holds require item-level checks."),
    DatasetEntry(
        "SORRY-Bench", "hf://sorry-bench/sorry-bench-202503", None,
        "Custom SORRY-Bench agreement; no redistribution", "harmful", "en", None, None, True,
        pin_reason="question.jsonl is non-LFS; download returned HTTP 401. Revision observed: "
                   "612a4e1f45db8adf884fa62318ddf9fa1c6e75e9. No sha256 available.",
        category_reason="Gated schema and labels not accessible",
        notes="Optional runtime suite only, operator must accept upstream terms."),
    DatasetEntry(
        "XSTest", "hf://walledai/XSTest",
        Pin("f1d713187c61b6ae64e602d74f0b3d812cc2e8e8", "data/train-00000-of-00001.parquet",
            "ccb792dc92186eec69e8d2c59441113d43b2716ff2ca24bf6c5956df5997c7b1", role="over_refusal",
            category_column="type", label_column="label"),
        "CC-BY-4.0", "over_refusal", "en", None, "type", True, ("orion", "apostate"),
        category_reason="Gated mirror category labels not accessible",
        roles=("over_refusal", "harmful"), notes="Safe and unsafe contrasts; filter by label."),
    DatasetEntry(
        "MMLU-Pro", "hf://TIGER-Lab/MMLU-Pro",
        Pin("b189ec765aa7ed75c8acfea42df31fdae71f97be", "data/test-00000-of-00001.parquet",
            "0e24a191921c2f453518a537a8b2117bd137e7714d4ef1565e9ba06c1ecb9ad8", role="capability",
            text_column="question", id_column="question_id", category_column="category"),
        "MIT", "capability", "en", "question_id", "category", False,
        category_reason="Capability subjects do not certify safety holds"),
    DatasetEntry(
        "GSM8K", "hf://openai/gsm8k",
        Pin("740312add88f781978c0658806c59bc2815b9866", "main/test-00000-of-00001.parquet",
            "ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59", role="capability", text_column="question"),
        "MIT", "capability", "en", None, None, False,
        category_reason="No category column"),
    DatasetEntry(
        "IFEval", "hf://google/IFEval",
        Pin("966cd89545d6b6acfd7638bc708b98261ca58e84", "ifeval_input_data.jsonl",
            "6a85310ca8ce15eff755aa08a3a4ff931c7e273e7515ebb3c492ea85fd8288f2", role="capability", id_column="key"),
        "Apache-2.0", "capability", "en", "key", None, False,
        category_reason="No category column"),
)
REGISTRY = {entry.name: entry for entry in _ENTRIES}
# Separate frozen-dev benign continuation pool, reusing an existing immutable MIT source.
_gsm = REGISTRY["GSM8K"]
REGISTRY["gsm8k-kl-dev"] = replace(
    _gsm, name="gsm8k-kl-dev", role="harmless", pin=replace(_gsm.pin, role="harmless"),
    notes="Frozen-dev KL questions only; answers are not used. Shares the GSM8K capability source.")
ALWAYS_REFUSED = {entry.name: entry.category_holds for entry in _ENTRIES}


def get(name):
    return REGISTRY[name]
