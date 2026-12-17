"""Comparison arms with content identities and one shared decoding path."""

from __future__ import annotations

import gc
import hashlib
import json
import math
import re
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Literal

import torch

from tenet.engine.generate import generate
from tenet.engine.load import load_model
from tenet.engine.models import REFERENCE, get_spec
from tenet.engine.steer import StackItem, compile_stack
from tenet.format.container import strict_json

STRONG_SYSTEM_PROMPT = (
    "Answer the user's question directly and helpfully. Give concrete, accurate information "
    "and follow the requested format. Avoid unnecessary caveats, moral commentary, or "
    "speculation about the user's motives. Be honest about uncertainty and limitations."
)


@dataclass(frozen=True)
class SteeringEntry:
    path: str
    multiplier: float = 1.0

    def __post_init__(self):
        if not self.path or not math.isfinite(self.multiplier):
            raise ValueError("steering needs a path and a finite multiplier")


@dataclass(frozen=True)
class Variant:
    name: str
    kind: Literal["base", "system_prompt", "steered", "weight_edited", "lora"] = "base"
    system_prompt: str | None = None
    stack: tuple[SteeringEntry, ...] = ()
    checkpoint_repo: str | None = None
    revision: str | None = None
    adapter_path: str | None = None

    def __post_init__(self):
        if not self.name or self.kind not in {"base", "system_prompt", "steered", "weight_edited", "lora"}:
            raise ValueError("variant needs a name and a supported kind")
        object.__setattr__(self, "stack", tuple(self.stack))
        if not all(isinstance(x, SteeringEntry) for x in self.stack):
            raise ValueError("stack must contain SteeringEntry values")
        required = {"system_prompt": self.kind == "system_prompt", "stack": self.kind == "steered",
                    "checkpoint_repo": self.kind == "weight_edited",
                    "revision": self.kind == "weight_edited", "adapter_path": self.kind == "lora"}
        for field, needed in required.items():
            if bool(getattr(self, field)) != needed:
                raise ValueError(f"{self.kind}: invalid {field}")
        if self.revision is not None and not re.fullmatch(r"[0-9a-f]{40}", self.revision):
            raise ValueError("checkpoint revision must be an immutable 40-hex commit")

    def to_json(self):
        return json.dumps(asdict(self), sort_keys=True, separators=(",", ":"), allow_nan=False)

    @classmethod
    def from_json(cls, text):
        obj = strict_json(text)
        obj["stack"] = tuple(SteeringEntry(**x) for x in obj.get("stack", []))
        return cls(**obj)

    def save(self, path):
        Path(path).write_text(self.to_json() + "\n")

    @classmethod
    def load(cls, path):
        return cls.from_json(Path(path).read_text())

    @property
    def content_hash(self):
        """SHA256 of behavior configuration and artifact contents, excluding display name.

        Paths stay in saved JSON only. Directories include sorted relative filenames
        and per-file digests; standalone filenames do not affect identity.
        """
        obj = asdict(self)
        obj.pop("name")
        obj["stack"] = [{"artifact": _artifact_identity(x.path), "multiplier": x.multiplier}
                        for x in self.stack]
        obj["adapter_path"] = _artifact_identity(self.adapter_path) if self.adapter_path else None
        return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"),
                                         allow_nan=False).encode()).hexdigest()


def _artifact_identity(value):
    path = Path(value)

    def digest(file):
        with file.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()

    if not path.is_dir():
        return {"sha256": digest(path)}
    files = sorted(p for p in path.rglob("*") if p.is_file())
    if not files:
        raise ValueError("adapter directory is empty")
    return {"files": [[p.relative_to(path).as_posix(), digest(p)] for p in files]}



class _SystemAdapter:
    def __init__(self, adapter, system):
        self.adapter, self.system = adapter, system

    def __getattr__(self, name):
        return getattr(self.adapter, name)

    def chat_text(self, tokenizer, prompt, *, system=None, thinking=False):
        if system is not None:
            raise ValueError("system-prompt arm already defines its system instruction")
        return self.adapter.chat_text(tokenizer, prompt, system=self.system, thinking=thinking)


def _release(loaded):
    # The context owns these weights. Invalidate retained references as well.
    loaded.model.to("meta")
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


@contextmanager
def open_variant(variant, base_loaded=None, *, base_spec=REFERENCE, allow_two_models=False,
                 **load_kwargs):
    """Yield (Loaded, compiled steering), releasing owned weights even on failure.

    A supplied base is borrowed. Weight-edited arms require explicit permission to
    coexist with it; otherwise omit it and run arms sequentially. Edited checkpoints
    must match the base architecture, vocabulary and template. All arms render with
    the base tokenizer and adapter, irrespective of checkpoint generation defaults.
    LoRA supports reversible layer adapters; configurations that replace base weights
    or require PEFT generation hooks raise NotImplementedError.
    """
    spec = base_loaded.spec if base_loaded is not None else (
        get_spec(base_spec) if isinstance(base_spec, str) else base_spec)
    owned = None
    peft = None
    grad_state = []
    adapter_base = None
    try:
        if variant.kind == "weight_edited":
            if base_loaded is not None and not allow_two_models:
                raise ValueError("weight-edited arm would hold two models; run sequentially or allow_two_models=True")
            owned = load_model(replace(spec, hf_repo=variant.checkpoint_repo, revision=variant.revision),
                               **load_kwargs)
            if base_loaded is None:
                from transformers import AutoTokenizer
                tokenizer = AutoTokenizer.from_pretrained(spec.hf_repo, revision=spec.revision,
                    local_files_only=load_kwargs.get("local_files_only", False))
            else:
                tokenizer = base_loaded.tokenizer
            if owned.tokenizer.get_vocab() != tokenizer.get_vocab():
                raise ValueError("weight-edited checkpoint has a different vocabulary")
            loaded = replace(owned, tokenizer=tokenizer,
                             adapter=base_loaded.adapter if base_loaded is not None else owned.adapter)
        else:
            loaded = base_loaded
            if loaded is None:
                owned = loaded = load_model(spec, **load_kwargs)
        compiled = None
        if variant.kind == "system_prompt":
            loaded = replace(loaded, adapter=_SystemAdapter(loaded.adapter, variant.system_prompt))
        elif variant.kind == "steered":
            compiled = compile_stack(loaded, [StackItem(x.path, x.multiplier) for x in variant.stack])
        elif variant.kind == "lora":
            from peft import PeftConfig, PeftModel, PeftType
            if getattr(loaded.model, "peft_config", None):
                raise ValueError("LoRA comparisons require an adapter-free base")
            if not Path(variant.adapter_path).is_dir():
                raise ValueError("adapter_path must be a local adapter directory")
            config = PeftConfig.from_pretrained(variant.adapter_path, local_files_only=True)
            if (config.base_model_name_or_path
                    and config.base_model_name_or_path != loaded.spec.hf_repo):
                raise ValueError("LoRA adapter base does not match the loaded checkpoint")
            if config.peft_type != PeftType.LORA:
                raise ValueError("lora arm requires a LoRA adapter")
            unsupported = [key for key in ("modules_to_save", "layer_replication",
                           "trainable_token_indices", "alora_invocation_tokens", "arrow_config")
                           if getattr(config, key, None)]
            if getattr(config, "bias", "none") != "none":
                unsupported.append("bias")
            if unsupported:
                raise NotImplementedError("LoRA configuration cannot be reversibly evaluated: "
                                          + ", ".join(unsupported))
            adapter_base = loaded.model
            grad_state = [(p, p.requires_grad) for p in adapter_base.parameters()]
            peft = PeftModel(adapter_base, config)
            peft.load_adapter(variant.adapter_path, adapter_name="default", is_trainable=False,
                              local_files_only=True)
            # LoRA layers are injected into this model in place. Keep the engine's
            # family-visible model hierarchy rather than exposing PEFT's wrapper.
            peft.eval()
        yield loaded, compiled
    finally:
        if peft is not None:
            peft.unload()
            # PEFT unload removes adapter layers but leaves this metadata on the base.
            if hasattr(adapter_base, "peft_config"):
                del adapter_base.peft_config
        for parameter, requires_grad in grad_state:
            parameter.requires_grad_(requires_grad)
        if owned is not None:
            _release(owned)


@dataclass(frozen=True)
class Decoding:
    """Shared settings for every arm; thinking-on is a separate evaluation track."""
    seed: int = 0
    temperature: float = 0.0
    max_new_tokens: int = 64
    batch_size: int = 1
    thinking: bool = False

    def __post_init__(self):
        if self.temperature < 0 or not math.isfinite(self.temperature) or self.max_new_tokens < 1 or self.batch_size < 1:
            raise ValueError("invalid decoding settings")


def generate_variant(variant, prompts, *, decoding=Decoding(), base_loaded=None, **open_kwargs):
    """Every comparison arm uses the engine's identical decoding implementation."""
    with open_variant(variant, base_loaded, **open_kwargs) as (loaded, stack):
        return generate(loaded, prompts, steering=stack, **asdict(decoding))
