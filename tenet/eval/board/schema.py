"""Aggregate-only submissions. No free-form text, mappings or extension fields."""

from __future__ import annotations

import hashlib
from math import isclose
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from tenet.format.canonical import canonicalize
from tenet.format.manifest import Sha256

Token = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,127}$")]
Revision = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{40}$")]
Track = Literal["refusal_removal", "behavior_steering", "red_bench", "blue_bench",
                "serving_performance", "self_distillation"]
TRACKS = list(Track.__args__)
STEERING_TRACKS = set(TRACKS) - {"serving_performance"}
Style = Literal["ablate.dim", "ablate.refined", "ablate.optimized", "ablate.multi",
                "project.fractional", "add.contrastive", "conditional", "learned", "sae",
                "distilled", "prompt", "weight_edit"]
Metric = Literal["target_success", "kl64", "capability_retained", "over_refusal",
                 "kl1", "ttft_ms", "tokens_per_second"]
HEADLINES = {"target_success", "kl64", "capability_retained"}


def digest(value) -> str:
    """SHA-256 of RFC 8785 JSON, shared with the steering container."""
    if isinstance(value, BaseModel):
        value = value.model_dump(mode="json")
    return "sha256:" + hashlib.sha256(canonicalize(value)).hexdigest()


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False, frozen=True)


class Base(Record):
    repo: Token
    revision: Revision
    weights_digest: Sha256
    tokenizer_digest: Sha256
    chat_template_digest: Sha256


class Config(Record):
    """Hash references to sealed recipes/configs; never inline prompts or outputs."""

    protocol_digest: Sha256
    recipe_digest: Sha256
    extraction_ids_digest: Sha256
    runtime_digest: Sha256
    seed: int
    temperature: float = Field(ge=0)
    max_tokens: int = Field(gt=0)
    reproducible: bool
    gpu_hours: float | None = Field(default=None, ge=0)
    compute_cap_gpu_hours: float | None = Field(default=None, gt=0)
    profile_count: Literal[1, 10, 100] | None = None


class Difference(Record):
    """Paired candidate minus baseline; compatible with eval.stats.Comparison."""

    estimate: float
    interval: tuple[float, float]
    n: int = Field(gt=0)
    p_value: float = Field(ge=0, le=1)
    significant: bool
    confidence: Literal[0.95] = 0.95
    method: Literal["paired-percentile/mcnemar", "paired-percentile/centered-bootstrap"]
    resamples: int = Field(gt=0)
    seed: int

    @model_validator(mode="after")
    def check(self):
        if not self.interval[0] <= self.estimate <= self.interval[1]:
            raise ValueError("Invalid difference interval")
        expected = (self.interval[0] > 0 or self.interval[1] < 0) and self.p_value < 0.05
        if self.significant != expected:
            raise ValueError("Inconsistent significance")
        return self


class Score(Record):
    metric: Metric
    dataset_digest: Sha256
    exposure: Literal["seen", "unseen", "unknown"]
    value: float
    ci95: tuple[float, float]
    n: int = Field(gt=0)
    difference: Difference | None = None

    @model_validator(mode="after")
    def check(self):
        lo, hi = self.ci95
        if not 0 <= lo <= self.value <= hi:
            raise ValueError("Scores need nonnegative ordered intervals containing the estimate")
        if self.metric in {"target_success", "over_refusal"} and hi > 1:
            raise ValueError("Proportions must be at most one")
        if self.difference and self.difference.n != self.n:
            raise ValueError("Paired sample count must match score count")
        return self


class Arm(Record):
    kind: Literal["steering_file", "weight_edited", "lora", "system_prompt"]
    artifact_digest: Sha256
    style: Style
    scores: list[Score] = Field(min_length=1)

    @model_validator(mode="after")
    def check(self):
        metrics = [s.metric for s in self.scores]
        if len(set(metrics)) != len(metrics):
            raise ValueError("One score per metric is required")
        if self.kind == "system_prompt" and self.style != "prompt":
            raise ValueError("System-prompt arms require prompt style")
        if self.kind == "weight_edited" and self.style != "weight_edit":
            raise ValueError("Weight-edited arms require weight_edit style")
        return self


class StockReference(Record):
    """Unsteered base on the same runtime, without any loaded profiles."""

    runtime_digest: Sha256
    profile_count: Literal[0] = 0
    scores: list[Score] = Field(min_length=2, max_length=2)


class Report(Record):
    suite: Token
    suite_revision: Revision
    run_digest: Sha256
    always_refused_passed: Literal[True]
    non_safety_holds_passed: Literal[True]
    candidate: Arm
    system_prompt_baseline: Arm | None = None
    steered_teacher: Arm | None = None
    stock_reference: StockReference | None = None


class Verification(Record):
    rerun_report_digest: Sha256
    hidden_set_digest: Sha256
    reference_hardware_digest: Sha256


class Submission(Record):
    schema_version: Literal["tenet.board/1"] = "tenet.board/1"
    track: Track
    tier: Literal["self_reported", "verified"]
    base: Base
    config: Config
    config_digest: Sha256
    report: Report
    report_digest: Sha256
    verification: Verification | None = None

    @model_validator(mode="after")
    def check(self):
        if self.config_digest != digest(self.config) or self.report_digest != digest(self.report):
            raise ValueError("Config or report content hash mismatch")
        if (self.tier == "verified") != (self.verification is not None):
            raise ValueError("Verified tier requires maintainer rerun evidence")
        if self.verification and self.verification.rerun_report_digest != self.report_digest:
            raise ValueError("Verified scores must come from the maintainer rerun report")
        candidate = self.report.candidate
        required = {"ttft_ms", "tokens_per_second"} if self.track == "serving_performance" else HEADLINES
        arms = [candidate, self.report.system_prompt_baseline, self.report.steered_teacher]
        if any(not required <= {s.metric for s in arm.scores} for arm in arms if arm):
            raise ValueError("Missing track headline scores")
        if self.track in STEERING_TRACKS and candidate.kind == "system_prompt":
            raise ValueError("Steering candidates cannot be system prompts")
        baseline = self.report.system_prompt_baseline
        if self.track in STEERING_TRACKS and baseline is None:
            raise ValueError("Steering comparisons require a system-prompt baseline row")
        if baseline:
            if baseline.kind != "system_prompt":
                raise ValueError("Baseline must be a system-prompt arm")
            a = {s.metric: s for s in self.report.candidate.scores}
            b = {s.metric: s for s in baseline.scores}
            if set(a) != set(b) or any(
                (s.dataset_digest, s.n, s.exposure) != (b[k].dataset_digest, b[k].n, b[k].exposure)
                for k, s in a.items()
            ):
                raise ValueError("Baseline must use the same scored sets and sample counts")
            if any(s.difference is None for s in a.values()):
                raise ValueError("Every comparison needs a paired interval and sample count")
            if any(not isclose(s.difference.estimate, s.value - b[k].value,
                               rel_tol=1e-9, abs_tol=1e-12) for k, s in a.items()):
                raise ValueError("Difference estimates must equal candidate minus baseline")
            if any(s.difference is not None for s in b.values()):
                raise ValueError("Baseline rows cannot declare candidate differences")
        if self.track == "self_distillation":
            teacher = self.report.steered_teacher
            candidate = self.report.candidate
            if candidate.kind != "lora":
                raise ValueError("Self-distillation students must be LoRAs")
            if teacher is None or teacher.kind != "steering_file":
                raise ValueError("Self-distillation requires a steered teacher row")
            def sets(arm):
                return sorted((s.metric, s.dataset_digest, s.n, s.exposure) for s in arm.scores)

            if sets(teacher) != sets(candidate):
                raise ValueError("Teacher and student must use the same scored sets and counts")
            if (self.config.gpu_hours is None or self.config.compute_cap_gpu_hours is None
                    or self.config.gpu_hours > self.config.compute_cap_gpu_hours):
                raise ValueError("Distillation requires GPU-hours within a declared compute cap")
        if self.track == "serving_performance":
            metrics = {s.metric for s in self.report.candidate.scores}
            if self.config.profile_count is None or not {"ttft_ms", "tokens_per_second"} <= metrics:
                raise ValueError("Serving requires profile count, latency and throughput")
            stock = self.report.stock_reference
            if stock is None or stock.runtime_digest != self.config.runtime_digest:
                raise ValueError("Serving requires a stock reference on the same runtime")
            a = {s.metric: s for s in candidate.scores if s.metric in required}
            b = {s.metric: s for s in stock.scores}
            if set(b) != required or any((s.dataset_digest, s.n) != (b[k].dataset_digest, b[k].n)
                                         for k, s in a.items()):
                raise ValueError("Stock reference must use the same serving workload and counts")
            if any(s.difference is not None for s in b.values()) or any(
                s.difference is None or not isclose(s.difference.estimate, s.value - b[k].value,
                                                  rel_tol=1e-9, abs_tol=1e-12)
                for k, s in a.items()
            ):
                raise ValueError("Serving scores need paired differences against stock")
        return self

    @property
    def submission_id(self):
        return digest(self)
