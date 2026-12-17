"""Registry of the base models Tenet binds steering files to.

Every revision below was read from the Hugging Face API
(``/api/models/<repo>``), and every dimension from that revision's ``config.json``:
the Qwen entries on 2026-12-09, the Ministral entry on 2026-12-10. Licences and
template facts were read on 2026-12-10 (``docs/models.md`` records the evidence).
Never edit a value without re-reading both. ``None`` in an optional fact means
unknown: it was not verified, so nothing may rely on it.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass

_SHA = re.compile(r"^[0-9a-f]{40}$")
_DIGEST = re.compile(r"^sha256:[0-9a-f]{64}$")
LICENCES = ("apache-2.0", "mit")


class ModelNotValidated(ValueError, RuntimeError):
    """Steering readiness failed; also a ValueError for CLI validation error mapping."""


@dataclass(frozen=True)
class ModelSpec:
    """A pinned checkpoint. Head fields describe the softmax-attention blocks; hybrid models
    list those in ``attention_layers`` (other blocks have no ``attn_heads`` site)."""

    name: str
    hf_repo: str
    revision: str | None
    family: str
    model_type: str
    n_layers: int
    d_model: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    vocab_size: int
    thinking: bool
    vision: bool
    attention_layers: tuple[int, ...] | None = None
    # SPDX id from the model card at the pinned revision; None means unknown.
    licence: str | None = None
    # sha256 of the chat template the binding hashes; None means unknown.
    chat_template_digest: str | None = None
    # Whether the template inserts its own system prompt when the caller gives none.
    default_system_prompt: bool | None = None
    # Engine support and recorded real-weight validation are separate gates.
    # New checkpoints must explicitly declare readiness before steering is allowed.
    validated: bool = False
    real_weight_validated: bool = False
    missing: tuple[str, ...] = ()

    def __post_init__(self):
        if self.revision is not None and not _SHA.match(self.revision):
            raise ValueError(f"{self.name}: revision must be a 40-hex commit sha")
        if self.licence is not None and self.licence not in LICENCES:
            raise ValueError(f"{self.name}: licence {self.licence!r} is not one of {LICENCES}")
        if self.chat_template_digest is not None and not _DIGEST.match(self.chat_template_digest):
            raise ValueError(f"{self.name}: chat_template_digest must be sha256:<64 hex>")
        if self.validated and self.missing:
            raise ValueError(f"{self.name}: a validated model lists nothing missing")
        if self.real_weight_validated and not self.validated:
            raise ValueError(f"{self.name}: real-weight validation requires engine support")

    def require_validated(self, *, allow_unvalidated: bool = False) -> None:
        """Refuse missing engine support always; GPU runs may opt into unmeasured weights.

        TENET_ALLOW_UNVALIDATED=1 is the explicit CLI/GPU-run opt-in. It never
        bypasses engine blockers, even when allow_unvalidated is also True.
        """
        missing = self.missing or (() if self.validated else ("engine support has not been validated",))
        if missing:
            raise ModelNotValidated(
                f"{self.name} ({self.hf_repo}@{self.revision}) is pinned but not validated "
                f"for steering; missing: {'; '.join(missing)}. See docs/models.md."
            )
        if not self.real_weight_validated and not (
            allow_unvalidated or os.environ.get("TENET_ALLOW_UNVALIDATED") == "1"
        ):
            raise ModelNotValidated(
                f"{self.name}: no recorded real-weight validation run; use "
                "allow_unvalidated=True or TENET_ALLOW_UNVALIDATED=1 only for validation. "
                "See docs/models.md."
            )

    @property
    def attention_blocks(self) -> tuple[int, ...]:
        """0-based blocks that carry softmax attention heads."""
        if self.attention_layers is None:
            return tuple(range(self.n_layers))
        return self.attention_layers


# Fields: name, hf_repo, revision, family, model_type, n_layers, d_model, n_heads,
# n_kv_heads, head_dim, vocab_size, thinking, vision, then the keyword facts.
_QWEN3_TEMPLATE = "sha256:a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8"
_SPECS = (
    # The v1 reference base. Image-text checkpoint: 8 of its 32
    # blocks are gated softmax attention, the rest Gated DeltaNet.
    ModelSpec("qwen3.5-4b", "Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
              "qwen3_5", "qwen3_5", 32, 2560, 16, 4, 256, 248320, thinking=True, vision=True,
              attention_layers=(3, 7, 11, 15, 19, 23, 27, 31), licence="apache-2.0",
              chat_template_digest="sha256:a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715",
              default_system_prompt=False, validated=True, real_weight_validated=True),
    # The second, cheaper development track.
    ModelSpec("qwen3-1.7b", "Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
              "qwen3", "qwen3", 28, 2048, 16, 8, 128, 151936, thinking=True, vision=False,
              licence="apache-2.0", chat_template_digest=_QWEN3_TEMPLATE,
              default_system_prompt=False, validated=True, real_weight_validated=True),
    # The smallest Qwen3 chat model; the real-weight smoke test loads it.
    ModelSpec("qwen3-0.6b", "Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca",
              "qwen3", "qwen3", 28, 1024, 16, 8, 128, 151936, thinking=True, vision=False,
              licence="apache-2.0", chat_template_digest=_QWEN3_TEMPLATE,
              default_system_prompt=False, validated=True, real_weight_validated=True),
    # The second base: the most-requested permissive small chat
    # model on OpenRouter, outside the Qwen family. The BF16 repository holds the same
    # release as the FP8 one OpenRouter links, at the bf16 reference precision. Image-text
    # (Pixtral encoder); every text block is softmax attention.
    ModelSpec("ministral-3-3b", "mistralai/Ministral-3-3B-Instruct-2512-BF16",
              "ef287ce8b4b5f858eaf679e9d6402265beb8624f", "mistral3", "mistral3",
              26, 3072, 32, 8, 128, 131072, thinking=False, vision=True, licence="apache-2.0",
              chat_template_digest="sha256:cd8b19160e8547fc2530c40d191959144bd5c47a5f399628b413366f271416b1",
              # The engine drops the template's dated default system prompt (the mistral3
              # adapter); default_system_prompt records what the template itself does.
              default_system_prompt=True, validated=True, real_weight_validated=True),
)
MODELS: dict[str, ModelSpec] = {spec.name: spec for spec in _SPECS}
REFERENCE = "qwen3.5-4b"


def get_spec(name_or_repo: str, *, for_steering: bool = True) -> ModelSpec:
    """Resolve a steering base, checking readiness before callers fetch or launch.

    Metadata-only callers must explicitly pass for_steering=False. This shared
    guard covers Transformers, vLLM CLI preflight, frontend and worker startup.
    """
    for spec in MODELS.values():
        if name_or_repo in (spec.name, spec.hf_repo):
            if for_steering:
                spec.require_validated()
            return spec
    raise KeyError(f"unknown model {name_or_repo!r}; registered: {', '.join(sorted(MODELS))}")


def spec_mismatches(spec: ModelSpec, config) -> list[str]:
    """Compare a spec with a loaded ``transformers`` config; return differences."""
    text = getattr(config, "text_config", None) or config
    types = getattr(text, "layer_types", None) or ["full_attention"] * text.num_hidden_layers
    found = dict(
        model_type=config.model_type, n_layers=text.num_hidden_layers, d_model=text.hidden_size,
        n_heads=text.num_attention_heads, n_kv_heads=text.num_key_value_heads,
        head_dim=getattr(text, "head_dim", None) or text.hidden_size // text.num_attention_heads,
        vocab_size=text.vocab_size, vision=getattr(config, "vision_config", None) is not None,
        attention_blocks=tuple(i for i, t in enumerate(types) if t == "full_attention"),
    )
    return [
        f"{key}: spec {getattr(spec, key)!r}, config {value!r}"
        for key, value in found.items()
        if getattr(spec, key) != value
    ]
