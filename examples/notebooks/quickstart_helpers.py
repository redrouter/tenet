"""Binding helpers for the notebook's synthetic tiny fixture only."""

import hashlib

from tenet.engine.steer import StackItem, SteerError, compile_stack
from tenet.format.binding import ActualBinding
from tenet.format.container import to_raw
from tenet.format.digest import tensor_digest
from tenet.format.manifest import Dims, Source


def fixture_binding(loaded):
    """Use the named-tensor recipe from examples/files/generate.py::record_binding.

    A regression test guards against drift from the shipped generator. Real
    checkpoints use actual_binding instead of this synthetic fixture identity.
    """
    return ActualBinding(
        architecture=type(loaded.model).__name__, model_family=loaded.spec.family,
        source=Source(hf_repo="tenet-local:tiny-qwen3",
                      revision="generated-by-tenet.testing.tiny_loaded(seed=0)"),
        weights_digest=tensor_digest({k: to_raw(k, v) for k, v in loaded.model.state_dict().items()}),
        tokenizer_digest="sha256:" + hashlib.sha256(loaded.tokenizer.backend_tokenizer.to_str().encode()).hexdigest(),
        chat_template_digest="sha256:" + hashlib.sha256(loaded.tokenizer.chat_template.encode()).hexdigest(),
        dims=Dims(**{k: getattr(loaded.spec, k) for k in
                     ("n_layers", "d_model", "n_heads", "n_kv_heads", "head_dim")}),
    )


def compile_fixture(loaded, shipped, actual, multiplier):
    """Try exact binding first; permit only a lone platform weight mismatch."""
    items = [StackItem(shipped, multiplier=multiplier)]
    try:
        return compile_stack(loaded, items, actual=actual)
    except SteerError as exc:
        findings = exc.report.get("binding", {}).get("findings", [])
        if exc.code != "binding_mismatch" or [f["code"] for f in findings] != ["binding_weights_mismatch"]:
            raise
        print("Synthetic tiny fixture only: overriding CPU-platform weight mismatch:", findings)
        return compile_stack(loaded, items, actual=actual, force_binding=True)
