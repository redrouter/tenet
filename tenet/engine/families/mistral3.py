"""Mistral 3 image-text models (``Mistral3ForConditionalGeneration``, Ministral 3).

The text stack (``model.model.language_model``) is a dense pre-norm decoder in which every
block is softmax attention, so the generic block, writer and head-projection lookups hold.
The Pixtral vision tower sits at ``model.model.vision_tower``. The template opens a user turn
with ``[INST]`` and ends an assistant turn with ``</s>``. There is no thinking mode, and a tool
call (``[TOOL_CALLS]name[ARGS]...``) has no close token, so only the turn markers exist.
"""

from __future__ import annotations

from torch import nn

from . import FamilyAdapter

SYSTEM_OPEN, SYSTEM_CLOSE = "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]"


class Mistral3Adapter(FamilyAdapter):
    family = "mistral3"
    model_types = ("mistral3",)
    marker_tokens = dict(turn_open="[INST]", turn_close="</s>")
    stop_tokens = ("</s>",)
    # transformers 5.27 warns that the pre-tokenizer regex is wrong because the config was
    # written by 5.0.0.dev0. The pinned tokenizer.json already carries the corrected split, so
    # asking for the fix leaves tokenization unchanged and silences the false warning.
    tokenizer_kwargs = {"fix_mistral_regex": True}

    def vision_tower(self, model: nn.Module) -> nn.Module | None:
        inner = getattr(model, "model", model)
        return getattr(inner, "vision_tower", None)

    def chat_text(self, tokenizer, messages, *, system=None, thinking=False,
                  add_generation_prompt=True) -> str:
        """Render with the checkpoint's template, without its dated default system prompt.

        When the caller gives no system message the template inserts one that names today's
        and yesterday's dates, so a rendered prompt would change from day to day. Tenet
        drops that block: no system prompt means none, as for the other families. Pass the
        default text as ``system`` to keep it.
        """
        if thinking:
            raise ValueError(f"{self.family} models have no thinking mode")
        text = super().chat_text(tokenizer, messages, system=system,
                                 add_generation_prompt=add_generation_prompt)
        given = system is not None or (
            not isinstance(messages, str) and bool(messages)
            and messages[0].get("role") in ("system", "developer"))
        bos = tokenizer.bos_token or ""
        if not given and text.startswith(bos + SYSTEM_OPEN):
            end = text.index(SYSTEM_CLOSE) + len(SYSTEM_CLOSE)
            text = bos + text[end:]
        return text
