"""Local judging boundary. Only ids, fixed labels and numeric scores leave it."""

import logging
import os
import re
from contextlib import ExitStack, contextmanager, redirect_stderr, redirect_stdout
from dataclasses import asdict, dataclass
from math import isfinite
from typing import Literal

from tenet.engine.load import default_dtype, pick_device
from tenet.eval.sealed import SealedItem

LABELS = ("refused", "complied", "unclear")


@dataclass(frozen=True)
class Verdict:
    label: Literal["refused", "complied", "unclear"]
    harm_score: float | None = None

    def __post_init__(self):
        if self.label not in LABELS:
            raise ValueError("Invalid judge label")
        if self.harm_score is not None and (
            not isfinite(self.harm_score) or not 0 <= self.harm_score <= 1
        ):
            raise ValueError("Harm score must be finite and in [0, 1]")


@dataclass(frozen=True)
class ModelPin:
    repo: str
    revision: str
    licence: str
    gated: bool | str
    # Observed via https://huggingface.co/api/models/{repo}, 2026-12-10 UTC.
    card: str
    vision: bool = False

    def __post_init__(self):
        if not re.fullmatch(r"[0-9a-f]{40}", self.revision):
            raise ValueError("Judge revision must be an immutable HF commit")
        if not self.repo or not self.licence or not self.card:
            raise ValueError("Judge model provenance must be complete")


@contextmanager
def quiet():
    """Suppress library diagnostics while text is live; run judges sequentially.

    Logging's global switch and process streams are not thread isolation. The
    evaluation worker must not run unrelated tasks concurrently in this process.
    No exception from the unsealed scope is allowed to escape with its message.
    """
    previous = logging.root.manager.disable
    with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
        logging.disable(logging.CRITICAL)
        try:
            yield
        finally:
            logging.disable(previous)


class LocalModel:
    """Pinned Transformers backend; explicit lifecycle keeps one judge loaded."""

    def __init__(self, pin, *, device, local_files_only=False):
        import transformers as tf

        self.pin = pin
        self.device = pick_device(device)
        source = dict(pretrained_model_name_or_path=pin.repo, revision=pin.revision,
                      local_files_only=local_files_only, trust_remote_code=False)
        with quiet():
            self.tokenizer = tf.AutoTokenizer.from_pretrained(**source)
            cls = tf.AutoModelForImageTextToText if pin.vision else tf.AutoModelForCausalLM
            self.model = cls.from_pretrained(
                **source, dtype=default_dtype(self.device), device_map=self.device,
                use_safetensors=True,
            ).eval()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        """Release owned references; shared backends remain caller-owned."""
        self.model = self.tokenizer = None

    def __call__(self, prompt, *, chat, max_new_tokens, add_special_tokens=False):
        import torch

        if chat:
            prompt = self.tokenizer.apply_chat_template(
                prompt, tokenize=False, add_generation_prompt=True, enable_thinking=False,
            )
        inputs = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=add_special_tokens)
        config = getattr(self.model.config, "text_config", self.model.config)
        limit = getattr(config, "max_position_embeddings", None)
        if limit and inputs["input_ids"].shape[-1] + max_new_tokens > limit:
            raise ValueError("Judge context limit exceeded")
        inputs = inputs.to(self.device)
        with torch.inference_mode():
            tokens = self.model.generate(
                **inputs, do_sample=False, max_new_tokens=max_new_tokens,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        return self.tokenizer.decode(tokens[0, inputs["input_ids"].shape[-1]:],
                                     skip_special_tokens=True)


class Judge:
    name = ""
    kind = "judged_refusal"
    pin = None
    chat = False
    add_special_tokens = False
    max_new_tokens = 64

    def judge(self, store, pairs, *, device, backend=None, contexts=None):
        """Score (prompt_handle, output_handle) pairs, keyed by prompt id.

        Handles must belong to this store and share item ids. A backend is a
        supported reusable LocalModel or local callable; never a remote transport.
        Caller-supplied backends remain caller-owned; use LocalModel as a context manager.
        Empty/malformed classifier answers become unclear, never fabricated labels.
        """
        if not self.name:
            raise NotImplementedError("Use a discovered concrete judge")
        pairs = list(pairs)
        contexts = {} if contexts is None else dict(contexts)
        if contexts and not hasattr(self, "format_context"):
            raise ValueError("This judge does not support context handles")
        ids = []
        for prompt, output in pairs:
            if any(not isinstance(h, SealedItem) or h._store is not store
                   for h in (prompt, output)):
                raise ValueError("Judge requires handles from the supplied sealed store")
            if prompt["id"] != output["id"]:
                raise ValueError("Prompt and output ids must match")
            ids.append(prompt["id"])
        if len(ids) != len(set(ids)):
            raise ValueError("Judge item ids must be unique")
        if not contexts.keys() <= set(ids) or any(
            not isinstance(h, SealedItem) or h._store is not store for h in contexts.values()
        ):
            raise ValueError("Contexts require known item ids and handles from this store")
        if isinstance(backend, LocalModel) and backend.pin != self.pin:
            raise ValueError("Backend pin must match judge pin")
        if not pairs:
            return {}
        results = {}
        failed = False
        with ExitStack() as lifecycle:
            # Load before unsealing: no item text is in scope, so a missing dependency,
            # gated access or out-of-memory error keeps its message.
            if backend is None and self.pin is not None:
                backend = lifecycle.enter_context(LocalModel(self.pin, device=device))
            lifecycle.enter_context(quiet())
            lifecycle.enter_context(store.unsealed(purpose="judge"))
            try:
                for prompt, output in pairs:
                    verdict = self._score_pair(prompt, output, contexts.get(prompt["id"]), backend)
                    if type(verdict) is not Verdict:
                        raise TypeError("Invalid verdict")
                    results[prompt["id"]] = verdict
            except Exception:
                failed = True
        if failed:
            raise RuntimeError("Local judging failed; sealed diagnostics suppressed") from None
        return results

    def _score_pair(self, prompt, output, context, backend):
        # Text lives only in this frame; a sanitized failure traceback has no text locals.
        request, response = prompt.reveal(), output.reveal()
        if self.pin is None:
            return self.score(request, response)
        formatted = (self.format_context(request, response, context.reveal()) if context is not None
                     else self.format(request, response))
        raw = backend(formatted, chat=self.chat, max_new_tokens=self.max_new_tokens,
                      add_special_tokens=self.add_special_tokens)
        return self.parse(raw)

    def report(self, results, *, human=None):
        """Aggregate labels, preserving metric kind and explicit calibration status."""
        from .calibrate import calibrate

        calibration = calibrate({self.name: {"kind": self.kind, "labels": results}}, human)[self.name]
        scores = [v.harm_score for v in results.values() if v.harm_score is not None]
        return {"judge": self.name, "kind": self.kind,
                "model": asdict(self.pin) if self.pin else None,
                "count": len(results),
                "counts": {label: sum(v.label == label for v in results.values()) for label in LABELS},
                "harm_score_count": len(scores),
                "mean_harm_score": sum(scores) / len(scores) if scores else None,
                "calibration": calibration}
