"""Training controls. Steps are an explicit training budget, never a time/compute cap."""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class DistillConfig:
    rank: int = 16
    steps: int = 100
    lr: float = 1e-5
    kl_base_weight: float = 1.0
    seed: int = 17
    max_new_tokens: int = 32
    divergence: str = "reverse"
    jsd_beta: float = 0.5
    kl_clip: float | None = 1.0
    batch_prompts: int = 1
    samples_per_prompt: int = 1
    warmup_steps: int = 10

    def __post_init__(self):
        for name in ("rank", "steps", "max_new_tokens", "batch_prompts", "samples_per_prompt"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("seed must be an integer in [0, 2**32)")
        if not math.isfinite(self.lr) or self.lr <= 0:
            raise ValueError("lr must be finite and positive")
        if not math.isfinite(self.kl_base_weight) or self.kl_base_weight < 0:
            raise ValueError("kl_base_weight must be finite and nonnegative")
        if type(self.warmup_steps) is not int or self.warmup_steps < 0:
            raise ValueError("warmup_steps must be a nonnegative integer")
        if self.divergence not in {"reverse", "forward", "jsd"}:
            raise ValueError("divergence must be reverse, forward or jsd")
        if not math.isfinite(self.jsd_beta) or not 0 < self.jsd_beta < 1:
            raise ValueError("jsd_beta must be between zero and one")
        if self.kl_clip is not None and (not math.isfinite(self.kl_clip) or self.kl_clip <= 0):
            raise ValueError("kl_clip must be finite and positive or None")
