"""Qwen3.5 hybrid models: Gated DeltaNet (``linear_attn``) and gated softmax attention
(``self_attn``) blocks in one pre-norm residual stack, wrapped next to a vision tower."""

from torch import nn

from . import FamilyAdapter, SiteUnavailable


class Qwen35Adapter(FamilyAdapter):
    family = "qwen3_5"
    model_types = ("qwen3_5", "qwen3_5_text")

    def attn(self, block: nn.Module) -> nn.Module:
        mixer = getattr(block, "self_attn", None) or getattr(block, "linear_attn", None)
        if mixer is None:
            raise SiteUnavailable(f"{type(block).__name__} has no token mixer")
        return mixer

    def head_projection(self, block: nn.Module) -> nn.Module:
        # The input of o_proj is the gated, concatenated head outputs. Linear
        # attention blocks have value heads but no attention heads, so the
        # attn_heads site does not exist there.
        if getattr(block, "self_attn", None) is None:
            raise SiteUnavailable(
                "attn_heads exists only on Qwen3.5 softmax-attention blocks; "
                "this block is Gated DeltaNet"
            )
        return block.self_attn.o_proj
