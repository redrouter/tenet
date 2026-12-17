"""Experimental on-policy distillation; heavy dependencies load only when training."""

from .config import DistillConfig
from .data import PromptPool, read_pool

__all__ = ["DistillConfig", "PromptPool", "read_pool"]
