"""One frozen base, on-policy PEFT student, explicit KL/JSD on exact rollout IDs.

The base's LoRA layers are disabled for both frozen reference passes. All passes
use eval mode (LoRA dropout is zero) while student gradients remain enabled.
No tokens, prompts, hints or completions are written to run artifacts.

Repair (``repair=True``) trains a companion for one steering file: the student is
base + LoRA with the file's steering active, rollouts are sampled from it, benign
prompts are pulled toward the stock base and target prompts toward the steered
base without the LoRA. The output is the adapter plus a copy of the file bound to it.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import time
from contextlib import nullcontext
from dataclasses import asdict
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import torch

from tenet.engine.generate import generate, render
from tenet.engine.session import role_spans
from tenet.engine.steer import compile_stack, steering
from tenet.errors import TenetError
from tenet.format import SteeringFile, read_file, write_file
from tenet.format.binding import LORA_PREFIX

from .config import DistillConfig

COMPANION = "companion/adapter_model.safetensors"


def require_backend(backend="trl"):
    if backend == "tinker":
        raise TenetError(
            "Tinker is unavailable: needs a configured service client, credentials, "
            "steered teacher full-distribution scoring and resumable PEFT export.",
            code="unavailable", exit_code=5,
        )
    if backend != "trl":
        raise ValueError("unknown distillation backend")


def _dependencies():
    try:
        from peft import LoraConfig, get_peft_model
    except ImportError as exc:
        raise TenetError("Install tenet-steer with PEFT support",
                         code="unavailable", exit_code=5) from exc
    return LoraConfig, get_peft_model


def digest_file(path):
    with Path(path).open("rb") as stream:
        return "sha256:" + hashlib.file_digest(stream, "sha256").hexdigest()


def _json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def _encode(loaded, prompt, hint=None):
    text = render(loaded, [prompt], system=hint)[0]
    return loaded.tokenizer.encode(text, add_special_tokens=False)


def score(loaded, prompt, suffix, *, stack=None, hint=None):
    """Score each sampled token, preserving prefix boundaries, phases and roles."""
    prefix = _encode(loaded, prompt, hint)
    if not prefix or not suffix:
        raise ValueError("need a nonempty prompt and sampled continuation")
    ids = torch.tensor([prefix + suffix], device=loaded.device)
    spans = [role_spans(loaded, prompt, system=hint)] if stack and stack.needs_spans else None
    context = steering(loaded, stack, prompt_lengths=[len(prefix)], role_spans=spans) if stack else nullcontext()
    with context:
        logits = loaded.model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits
    return logits[:, len(prefix) - 1:-1].float()


def divergence_loss(student_logits, reference_logits, *, divergence="reverse", jsd_beta=0.5, kl_clip=1.0):
    """Token-mean divergence in nats; frozen reference, optional per-token cap.

    JSD uses mixture beta * student + (1-beta) * reference and the same
    weights for its two KL terms. Math does not depend on the TRL release.
    """
    s = student_logits.float().log_softmax(-1)
    t = reference_logits.detach().float().log_softmax(-1)
    if divergence == "forward":
        tokens = (t.exp() * (t - s)).sum(-1)
    elif divergence == "reverse":
        tokens = (s.exp() * (s - t)).sum(-1)
    elif divergence == "jsd":
        mixture = torch.logaddexp(s + math.log(jsd_beta), t + math.log1p(-jsd_beta))
        tokens = (jsd_beta * s.exp() * (s - mixture)
                  + (1 - jsd_beta) * t.exp() * (t - mixture)).sum(-1)
    else:
        raise ValueError("unknown divergence")
    return (tokens if kl_clip is None else tokens.clamp(max=kl_clip)).mean()


def forward_kl(student_logits, reference_logits):
    """Unclipped KL(reference || student), retained for evaluation callers."""
    return divergence_loss(student_logits, reference_logits, divergence="forward", kl_clip=None)


def _sample(loaded, prompt, config, step, partition, index=0, steering=None):
    seed = int.from_bytes(hashlib.sha256(
        f"{config.seed}:{step}:{partition}:{index}".encode()).digest()[:4], "big")
    return generate(loaded, [prompt], temperature=1.0, seed=seed, steering=steering,
                    max_new_tokens=config.max_new_tokens).token_ids[0]


def _decoder_targets(loaded):
    linears = {id(m) for block in loaded.blocks for m in block.modules()
               if isinstance(m, torch.nn.Linear)}
    return [name for name, module in loaded.model.named_modules() if id(module) in linears]


def _library_versions():
    libraries = {}
    for name in ("torch", "transformers", "peft", "trl"):
        try:
            libraries[name] = str(version(name))
        except PackageNotFoundError:
            if name != "trl":
                raise
            libraries[name] = None  # Optional now that loss math is in-tree.
    return libraries


def _identity(loaded, compiled, pool, config, hint, repair):
    controls = asdict(config)
    controls.pop("steps")  # Resuming may extend the requested number of optimizer steps.
    return dict(config=controls, **({"mode": "repair"} if repair else {}), libraries=_library_versions(),
                teacher_report={key: compiled.report[key] for key in
                                ("clamps", "forced_strengths", "downgrades", "conflicts")},
                pool_digest=pool.digest,
                counts=dict(target=len(pool.target), benign=len(pool.benign)),
                teacher=[dict(behavior_digest=f["behavior_digest"], multiplier=f["multiplier"],
                              disabled_ops=f["disabled_ops"])
                         for f in compiled.report["files"]],
                base=compiled.report["binding"].get("actual"),
                model=asdict(loaded.spec), dtype=str(loaded.dtype), device=str(loaded.device),
                hint_digest=None if hint is None else "sha256:" + hashlib.sha256(hint.encode()).hexdigest())


def train(loaded, stack, pool, out, **kwargs):
    """Exclusively own a run; a crash before checkpointing can restart fresh.

    After process termination, the operator must remove a stale runs/.lock.
    """
    out = Path(out)
    (out / "runs").mkdir(parents=True, exist_ok=True)
    lock = out / "runs" / ".lock"
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    try:
        os.close(fd)
        summary = _train(loaded, stack, pool, out, **kwargs)
        if kwargs.get("repair"):  # the repaired file must load, companion digest-checked
            try:
                compile_stack(loaded, [out / summary["repaired_file"]["path"]], actual=kwargs.get("actual"))
            except Exception:
                (out / "summary.json").unlink(missing_ok=True)
                (out / summary["repaired_file"]["path"]).unlink(missing_ok=True)
                raise
        return summary
    finally:
        lock.unlink()


def _repair_source(stack, teacher_hint):
    item = stack[0] if len(stack) == 1 else None
    if item is None or teacher_hint is not None:
        raise ValueError("repair takes exactly one steering file and no teacher hint")
    file = getattr(item, "file", item)
    if getattr(item, "multiplier", 1.0) != 1.0 or getattr(item, "disabled_ops", ()):
        raise ValueError("repair runs the file as stored: multiplier 1 and no disabled ops")
    source = file if isinstance(file, SteeringFile) else read_file(file)
    if source.manifest.binding.adapters:
        raise ValueError("this file already names companion adapters")
    return source


def _write_repaired(source, out, adapter_digest, tensors, config):
    """A copy of ``source`` bound to the companion; tensors and ops are unchanged."""
    obj = source.manifest.to_json_obj()
    obj.pop("digests", None)
    obj["binding"]["adapters"] = [dict(
        id="companion", kind="lora", path=COMPANION, sha256=adapter_digest, rank=config.r,
        alpha=float(config.lora_alpha), base_weights_digest=obj["binding"]["weights_digest"],
        target_modules=sorted({k.removeprefix(LORA_PREFIX).rsplit(".lora_", 1)[0] for k in tensors}))]
    provenance = obj.setdefault("provenance", {})
    provenance["derived_from"] = [*provenance.get("derived_from", []), dict(
        behavior_digest=source.digests.behavior_digest, relation="repaired_with_companion")]
    name = "repaired.tenet.safetensors"
    digests = write_file(out / name, obj, {k: source.tensor(k) for k in source.raw})
    return dict(path=name, behavior_digest=digests.behavior_digest,
                source_behavior_digest=source.digests.behavior_digest)


def _train(loaded, stack, pool, out, *, config=None, teacher_hint=None, resume=False,
          progress=None, actual=None, repair=False):
    """Train a standalone LoRA; resume only a matching run, with a larger step budget.

    Checkpoints (one atomically replaced latest.pt under out/runs/) carry LoRA,
    AdamW state and aggregate progress. GPU seconds are CUDA-event elapsed time
    around each update, not estimated utilization. CPU reports zero GPU seconds.
    ``actual`` injects a verified binding for SDK callers, including offline tests.
    The caller exclusively owns ``loaded`` for this call; it is restored on exit.
    """
    config = config or DistillConfig()
    require_backend()
    LoraConfig, get_peft_model = _dependencies()
    if loaded.device.type not in {"cpu", "cuda", "mps"}:
        raise TenetError("Distillation requires CPU, CUDA or MPS",
                         code="unavailable", exit_code=5)
    if hasattr(loaded.model, "peft_config") or getattr(loaded.model, "_tenet_steering", None):
        raise ValueError("distillation requires an unadapted, unsteered base")
    if not pool.target or not pool.benign:
        raise ValueError("pool must contain both target and benign prompts")
    if not stack:
        raise ValueError("a nonempty teacher steering stack is required")
    source = _repair_source(stack, teacher_hint) if repair else None
    compiled = compile_stack(loaded, stack, actual=actual)
    identity = _identity(loaded, compiled, pool, config, teacher_hint, repair)
    out = Path(out)
    checkpoint = out / "runs" / "latest.pt"
    saved = None
    if resume:
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved.get("identity") != identity:
            raise ValueError("checkpoint identity differs (base, stack, pool, hint, device or controls)")
        if saved["step"] > config.steps:
            raise ValueError("checkpoint step exceeds requested steps")
    elif checkpoint.exists() or (out / "adapter").exists() or (out / "companion").exists():
        raise FileExistsError("output exists; use --resume for a matching checkpoint")
    out.mkdir(parents=True, exist_ok=True)
    checkpoint.parent.mkdir(exist_ok=True)
    torch.manual_seed(config.seed)
    original_training = loaded.model.training
    original_flags = {name: p.requires_grad for name, p in loaded.model.named_parameters()}
    adapter = get_peft_model(loaded.model, LoraConfig(
        r=config.rank, lora_alpha=2 * config.rank, lora_dropout=0.0,
        target_modules=_decoder_targets(loaded), task_type="CAUSAL_LM",
    ))
    records = [] if saved is None else saved["records"]
    gpu_time_method = {"cuda": "cuda_events", "mps": "unmeasured", "cpu": "cpu_no_gpu"}[loaded.device.type]
    gpu_seconds = None if loaded.device.type == "mps" else 0.0
    if saved is not None:
        gpu_seconds = saved["gpu_seconds"]
    elapsed_seconds = 0.0 if saved is None else saved["elapsed_seconds"]
    start_step = 0 if saved is None else saved["step"]
    try:
        from peft import get_peft_model_state_dict, set_peft_model_state_dict

        adapter.eval()
        optimizer = torch.optim.AdamW([p for p in adapter.parameters() if p.requires_grad], lr=config.lr)
        if saved is not None:
            set_peft_model_state_dict(adapter, saved["adapter"])
            optimizer.load_state_dict(saved["optimizer"])
        if progress is not None:
            progress(dict(event="teacher_compiled", **identity["teacher_report"]))
        rollout = {"steering": compiled} if repair else {}  # repair samples the steered student
        for step in range(start_step, config.steps):
            started = time.perf_counter()
            cuda_start = cuda_end = None
            if loaded.device.type == "cuda":
                with torch.cuda.device(loaded.device):
                    cuda_start, cuda_end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    cuda_start.record()
            rng = random.Random(config.seed + step)
            optimizer.zero_grad(set_to_none=True)
            samples = config.batch_prompts * config.samples_per_prompt
            losses = [0.0, 0.0]
            # Backward each sample separately to bound graph/logit memory.
            for partition, prompts in enumerate((pool.target, pool.benign)):
                for index in range(config.batch_prompts):
                    prompt = rng.choice(prompts)
                    for sample in range(config.samples_per_prompt):
                        with torch.no_grad():
                            suffix = _sample(loaded, prompt, config, step, partition,
                                             index * config.samples_per_prompt + sample, **rollout)
                            with adapter.disable_adapter():
                                reference = score(loaded, prompt, suffix,
                                                  stack=compiled if partition == 0 else None,
                                                  hint=teacher_hint if partition == 0 else None)
                        student = score(loaded, prompt, suffix, stack=compiled if repair else None)
                        loss = divergence_loss(student, reference, divergence=config.divergence,
                                               jsd_beta=config.jsd_beta, kl_clip=config.kl_clip)
                        if not torch.isfinite(loss):
                            raise ValueError("non-finite distillation loss")
                        (loss * (1.0 if partition == 0 else config.kl_base_weight) / samples).backward()
                        losses[partition] += float(loss.detach()) / samples
                        del student, reference, loss
            for group in optimizer.param_groups:
                group["lr"] = config.lr * min(1.0, (step + 1) / max(1, config.warmup_steps))
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            if cuda_end is not None:
                with torch.cuda.device(loaded.device):
                    cuda_end.record()
                    cuda_end.synchronize()
                    gpu_seconds += cuda_start.elapsed_time(cuda_end) / 1000
            elapsed_seconds += time.perf_counter() - started
            record = dict(step=step + 1, teacher_kl=losses[0], base_kl=losses[1],
                          loss=losses[0] + config.kl_base_weight * losses[1])
            records.append(record)
            state = dict(identity=identity, adapter=get_peft_model_state_dict(adapter, save_embedding_layers=False),
                         optimizer=optimizer.state_dict(), step=step + 1, records=records,
                         gpu_seconds=gpu_seconds, elapsed_seconds=elapsed_seconds)
            temporary = checkpoint.with_suffix(".tmp")
            torch.save(state, temporary)
            os.replace(temporary, checkpoint)
            if progress is not None:
                progress(dict(event="distill_step", **record, gpu_seconds=gpu_seconds))
        adapter.peft_config["default"].base_model_name_or_path = loaded.spec.hf_repo
        adapter.peft_config["default"].revision = loaded.spec.revision
        destination = out / ("companion" if repair else "adapter")
        # PEFT's generated model card may inspect model metadata; emit weights/config only.
        destination.mkdir(exist_ok=True)
        from safetensors.torch import save_file

        tensors = {k: v.detach().cpu().contiguous() for k, v in get_peft_model_state_dict(adapter, save_embedding_layers=False).items()}
        save_file(tensors, str(destination / "adapter_model.safetensors"))
        adapter.peft_config["default"].save_pretrained(destination)
        adapter_digest = digest_file(destination / "adapter_model.safetensors")
        summary = dict(experimental=True, identity=identity, teacher_report=identity["teacher_report"], steps=config.steps, losses=records,
                       gpu_seconds=gpu_seconds, gpu_time_method=gpu_time_method,
                       elapsed_seconds=elapsed_seconds, adapter_digest=adapter_digest,
                       adapter_config_digest=digest_file(destination / "adapter_config.json"),
                       teacher_stack_digests=[f["behavior_digest"] for f in identity["teacher"]],
                       application="repaired_file_with_companion" if repair else "base_plus_adapter_without_steering",
                       repaired_file=_write_repaired(source, out, adapter_digest, tensors, adapter.peft_config["default"]) if repair else None)
        _json(out / "summary.json", summary)
        return summary
    finally:
        adapter.unload()
        # unload() leaves PEFT metadata on some versions of the original model.
        if hasattr(loaded.model, "peft_config"):
            del loaded.model.peft_config
        for name, parameter in loaded.model.named_parameters():
            parameter.requires_grad_(original_flags[name])
        loaded.model.train(original_training)
