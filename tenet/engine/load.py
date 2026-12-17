"""Load a registered base model at its pinned revision."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn

from .devices import pick_device as pick_device
from .families import FamilyAdapter, get_adapter
from .models import ModelSpec, get_spec, spec_mismatches


@dataclass
class Loaded:
    """A model ready for hooks and generation."""

    model: nn.Module
    tokenizer: Any
    adapter: FamilyAdapter
    spec: ModelSpec

    @property
    def device(self) -> torch.device:
        return self.adapter.embedding(self.model).weight.device

    @property
    def dtype(self) -> torch.dtype:
        return self.adapter.embedding(self.model).weight.dtype

    @property
    def blocks(self) -> nn.ModuleList:
        return self.adapter.blocks(self.model)


def default_dtype(device: torch.device) -> torch.dtype:
    """bf16 is the reference precision; CPU uses fp32 for speed and exactness.

    A CUDA device without bf16 raises rather than silently running fp16: pass
    ``dtype`` explicitly to opt in to a non-reference precision."""
    if device.type == "cuda":
        with torch.cuda.device(device.index) if device.index is not None else nullcontext():
            supported = torch.cuda.is_bf16_supported()
        if not supported:
            raise RuntimeError(
                "this CUDA device has no bf16, the reference precision; "
                "pass dtype= explicitly (for example torch.float16) to load anyway"
            )
        return torch.bfloat16
    if device.type == "mps":
        return torch.bfloat16
    return torch.float32


def load_model(
    name_or_spec: str | ModelSpec, device: str | torch.device = "auto",
    dtype: torch.dtype | None = None, local_files_only: bool = False,
    *, allow_unvalidated: bool = False,
) -> Loaded:
    """Load model, tokenizer and adapter at the pinned revision. Vision checkpoints load
    whole so image inputs keep working; sites address only the language-model stack."""
    import transformers as tf

    spec = name_or_spec if isinstance(name_or_spec, ModelSpec) else get_spec(name_or_spec, for_steering=False)
    if spec.revision is None:
        raise ValueError(f"{spec.name} has no pinned revision and cannot be downloaded")
    spec.require_validated(allow_unvalidated=allow_unvalidated)
    adapter = get_adapter(spec.family)
    device = pick_device(device)
    dtype = dtype or default_dtype(device)
    source = dict(
        pretrained_model_name_or_path=spec.hf_repo, revision=spec.revision,
        local_files_only=local_files_only,
    )
    if not local_files_only:
        from .catalog import announce_download

        announce_download(spec)  # Never download gigabytes silently (stderr only).
    config = tf.AutoConfig.from_pretrained(**source)
    problems = spec_mismatches(spec, config)
    if problems:
        raise ValueError(f"{spec.name}@{spec.revision} does not match its spec: {problems}")
    cls = tf.AutoModelForImageTextToText if spec.vision else tf.AutoModelForCausalLM
    # device_map places weights straight on the device, without staging in host RAM.
    model = cls.from_pretrained(**source, dtype=dtype, use_safetensors=True, device_map=device)
    model = model.eval()
    tokenizer = tf.AutoTokenizer.from_pretrained(**source, **adapter.tokenizer_kwargs)
    return Loaded(model=model, tokenizer=tokenizer, adapter=adapter, spec=spec)


@dataclass(frozen=True)
class Companion:
    """A companion LoRA bound to a loaded base: ``W x + scale * B (A x)`` at each target module.

    The base weights are never edited. Each compiled stack keeps its own float32 factors on the
    model's device, ``4 * rank * (in + out)`` bytes per target module, and a forward pass adds a
    transient ``batch * tokens * rank`` activation per module. Rows whose stack has no companion
    run the stock weights, so files with different companions share one base copy."""

    id: str
    sha256: str
    scale: float
    deltas: dict = field(repr=False)  # module name -> (A [r, in], B [out, r])


def bind_companions(loaded: Loaded, resolved) -> list[Companion]:
    """Check verified companions (``tenet.format.binding.resolve_adapters``) against ``loaded``.

    Every target must be a dense ``nn.Linear`` inside the decoder blocks (whose batch rows are
    requests) with the factor's widths, else ``adapter_target_mismatch``."""
    from tenet.format.errors import TenetFormatError

    if not resolved:
        return []
    inside = {id(m) for block in loaded.blocks for m in block.modules()}
    modules, out = dict(loaded.model.named_modules()), []
    for item in resolved:
        a, deltas = item.adapter, {}
        for name, (A, B) in item.lora.items():
            module = modules.get(name)
            if (type(module) is not nn.Linear or id(module) not in inside or A.shape[1] != module.in_features
                    or B.shape[0] != module.out_features):
                raise TenetFormatError("adapter_target_mismatch", f"companion adapter {a.id!r}: {name} "
                                       "is not a matching dense linear layer in the base's decoder blocks")
            deltas[name] = (A.to(loaded.device), B.to(loaded.device))
        out.append(Companion(a.id, a.sha256, a.alpha / a.rank, deltas))
    return out
