"""Qwen3 dense chat models (``Qwen3ForCausalLM``): every block is softmax attention."""

from . import FamilyAdapter


class Qwen3Adapter(FamilyAdapter):
    family = "qwen3"
    model_types = ("qwen3",)
