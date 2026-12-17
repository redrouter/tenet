"""Content digests (spec section 5.12), rendered as `sha256:<hex>`."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from typing import Any

from .canonical import canonicalize
from .container import RawTensor
from .manifest import Digests

# Tensors that set behavior: op and gate tensors, plus the median that doses `resid_norm_rel_static` adds
# (a departure from the letter of 5.12, which names only op.* and gate.*).
BEHAVIOR_INFO_TENSORS = frozenset({"info.resid_norm_median"})

def is_behavior_tensor(name: str) -> bool:
    return name.startswith(("op.", "gate.")) or name in BEHAVIOR_INFO_TENSORS

def _tensor_hash(tensors: Mapping[str, RawTensor], keep: Any = lambda name: True) -> Any:
    h = hashlib.sha256()
    for name in sorted(n for n in tensors if keep(n)):  # names are ASCII: byte order
        raw = tensors[name]
        h.update(f"{name}\x00{raw.dtype}\x00{','.join(map(str, raw.shape))}\x00".encode())
        h.update(raw.data)
    return h

def tensor_digest(tensors: Mapping[str, RawTensor]) -> str:
    """SHA-256 over every tensor in name order, each as `name 0x00 dtype 0x00 shape 0x00 bytes`."""
    return "sha256:" + _tensor_hash(tensors).hexdigest()

def _behavioral(value: Any) -> Any:
    """Drop `x-` extensions and op `notes`: they describe, they don't steer."""
    if isinstance(value, dict):
        return {k: _behavioral(v) for k, v in value.items() if not k.startswith("x-") and k != "notes"}
    return [_behavioral(v) for v in value] if isinstance(value, list) else value

def behavior_digest(manifest: Mapping[str, Any], tensors: Mapping[str, RawTensor]) -> str:
    """SHA-256 of JCS({binding weights/tokenizer/chat template digests, [adapters], conventions, phases, gates, ops}) then the
    raw 32-byte digest of the behavior tensors. `manifest` must be normalized (`Manifest.to_json_obj()`); names,
    descriptive sections, `x-` keys, notes, `fp.*` and `info.*` other than the residual-norm median don't count."""
    binding = manifest.get("binding", {})
    core = {k: binding.get(k) for k in ("weights_digest", "tokenizer_digest", "chat_template_digest")}
    core |= {"conventions": manifest.get("conventions"), "phases": manifest.get("phases"),
             "gates": manifest.get("gates", []), "ops": manifest.get("ops", [])}
    if binding.get("adapters"):  # companions change behavior; their location does not (absent: old digests hold)
        core["adapters"] = [{k: v for k, v in a.items() if k != "path"} for a in binding["adapters"]]
    h = hashlib.sha256(canonicalize(_behavioral(core)) + _tensor_hash(tensors, is_behavior_tensor).digest())
    return "sha256:" + h.hexdigest()

def content_digest(manifest: Mapping[str, Any], tensors: Mapping[str, RawTensor]) -> str:
    """SHA-256 of JCS(manifest minus signatures and digests.content_digest), then the raw tensor digest."""
    body = {k: v for k, v in manifest.items() if k != "signatures"}
    if isinstance(body.get("digests"), dict):
        body["digests"] = {k: v for k, v in body["digests"].items() if k != "content_digest"}
    return "sha256:" + hashlib.sha256(canonicalize(body) + _tensor_hash(tensors).digest()).hexdigest()

def compute_digests(manifest: Mapping[str, Any], tensors: Mapping[str, RawTensor]) -> Digests:
    """All three digests; any `digests` already in the manifest are ignored."""
    body = dict(manifest)
    body["digests"] = {"tensor_digest": tensor_digest(tensors), "behavior_digest": behavior_digest(body, tensors)}
    return Digests(**body["digests"], content_digest=content_digest(body, tensors))
