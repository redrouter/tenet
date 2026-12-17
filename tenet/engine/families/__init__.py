"""Model-family adapters, one module per family, discovered from this package.

An adapter locates a family's blocks, writers, final norm and embedding, and knows its
chat template and marker tokens. Adapters are stateless. To add a family, add a module
defining a ``FamilyAdapter`` subclass.
"""

from __future__ import annotations

import importlib
import pkgutil
from dataclasses import dataclass
from typing import ClassVar

from torch import nn


class SiteUnavailable(ValueError):
    """A hook site does not exist at this block (for example heads on a linear-attention block)."""


@dataclass(frozen=True)
class Markers:
    """Token ids of the structural markers a chat model emits; ``None`` where the family's
    template has no such marker (for example no thinking mode or no tool-call close)."""

    think_open: int | None = None
    think_close: int | None = None
    tool_call_open: int | None = None
    tool_call_close: int | None = None
    turn_open: int | None = None
    turn_close: int | None = None


class FamilyAdapter:
    """Pre-norm decoder stack with ``self_attn`` and ``mlp`` writers per block."""

    family: ClassVar[str] = ""
    model_types: ClassVar[tuple[str, ...]] = ()
    marker_tokens: ClassVar[dict[str, str]] = dict(
        think_open="<think>", think_close="</think>", tool_call_open="<tool_call>",
        tool_call_close="</tool_call>", turn_open="<|im_start|>", turn_close="<|im_end|>",
    )
    stop_tokens: ClassVar[tuple[str, ...]] = ("<|im_end|>", "<|endoftext|>")
    # Extra keyword arguments for ``AutoTokenizer.from_pretrained``.
    tokenizer_kwargs: ClassVar[dict] = {}

    def language_model(self, model: nn.Module) -> nn.Module:
        """The text stack. For image-text checkpoints it sits inside the wrapper, so hooks
        never touch the vision tower; image features merge in before block 0."""
        inner = getattr(model, "model", model)
        return getattr(inner, "language_model", inner)

    def vision_tower(self, model: nn.Module) -> nn.Module | None:
        inner = getattr(model, "model", model)
        return getattr(inner, "visual", None)

    def blocks(self, model: nn.Module) -> nn.ModuleList:
        lm = self.language_model(model)
        n = lm.config.num_hidden_layers
        return lm.layers if len(lm.layers) == n else lm.layers[:n]

    def embedding(self, model: nn.Module) -> nn.Module:
        return self.language_model(model).embed_tokens

    def final_norm(self, model: nn.Module) -> nn.Module:
        return self.language_model(model).norm

    def attn(self, block: nn.Module) -> nn.Module:
        """The token-mixer writer whose output is added to the residual."""
        return block.self_attn

    def mlp(self, block: nn.Module) -> nn.Module:
        return block.mlp

    def head_projection(self, block: nn.Module) -> nn.Module:
        """The output projection whose input is the concatenated per-head outputs."""
        proj = getattr(self.attn(block), "o_proj", None)
        if proj is None:
            raise SiteUnavailable(f"{type(block).__name__} has no softmax attention heads")
        return proj

    def chat_text(
        self, tokenizer, messages: str | list[dict], *, system: str | None = None,
        thinking: bool = False, add_generation_prompt: bool = True,
    ) -> str:
        """Render a conversation with the family's chat template.

        ``messages`` is a user message or a list of ``{"role", "content"}``
        dicts. ``system`` is prepended unless the list already starts with one.
        """
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]
        messages = list(messages)
        if system is not None:
            if messages and messages[0].get("role") == "system":
                raise ValueError("system given twice: as an argument and as the first message")
            messages.insert(0, {"role": "system", "content": system})
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=add_generation_prompt,
            enable_thinking=thinking,
        )

    def token_id(self, tokenizer, token: str) -> int:
        ids = tokenizer.encode(token, add_special_tokens=False)
        if len(ids) != 1:
            raise KeyError(f"{token!r} is not a single token in this tokenizer")
        return ids[0]

    def markers(self, tokenizer) -> Markers:
        """Resolve the family's declared markers; raises ``KeyError`` if one is not a single
        token. Markers the family does not declare stay ``None``."""
        return Markers(**{k: self.token_id(tokenizer, t) for k, t in self.marker_tokens.items()})

    def stop_token_ids(self, tokenizer) -> list[int]:
        ids = [tokenizer.convert_tokens_to_ids(t) for t in self.stop_tokens]
        ids = [i for i in [*ids, tokenizer.eos_token_id] if i not in (None, tokenizer.unk_token_id)]
        if not ids:
            raise KeyError("tokenizer has no stop token")
        return list(dict.fromkeys(ids))


def _discover() -> dict[str, type[FamilyAdapter]]:
    found: dict[str, type[FamilyAdapter]] = {}
    for info in pkgutil.iter_modules(__path__):
        module = importlib.import_module(f"{__name__}.{info.name}")
        for obj in vars(module).values():
            if isinstance(obj, type) and issubclass(obj, FamilyAdapter) and obj.family:
                found[obj.family] = obj
    return found


ADAPTERS = _discover()


def get_adapter(family_or_model_type: str) -> FamilyAdapter:
    """Return the adapter for a family name or a ``config.model_type``."""
    if family_or_model_type in ADAPTERS:
        return ADAPTERS[family_or_model_type]()
    for cls in ADAPTERS.values():
        if family_or_model_type in cls.model_types:
            return cls()
    known = ", ".join(sorted(ADAPTERS))
    raise KeyError(f"no adapter for {family_or_model_type!r}; known families: {known}")
