"""Checkpoint byte identity and fail-closed derivative policy checks.

Repository metadata hashes weights without downloading them. Local snapshots use
HF LFS blob names, otherwise a persistent stat-keyed SHA-256 cache. Source names
are provenance: identity comes from digests, architecture and dimensions.

"Every weight file" means the safetensors files the engine loads
(``use_safetensors=True``): the shards named by ``model.safetensors.index.json``,
else ``model.safetensors``. The same set is used for snapshots and repository
metadata, so extra ``*.bin``/``*.pth``/GGUF files never make the two disagree.
A checkpoint with neither file is refused.

Derivative policies widen the exact binding, never replace it: ``exact`` accepts
the declared digest, ``listed`` also accepts each listed derivative digest, and
``fingerprint`` accepts any checkpoint whose load-time probes pass. Quantized
bases always go through the probe check, whatever the policy and even
when their digest is exact or listed.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import container as ct
from .canonical import canonicalize
from .errors import TenetFormatError
from .manifest import Binding, Dims, Source
from .validate import Finding

_HEX = re.compile(r"^[0-9a-f]{64}$")
_DEFAULT_TEMPLATE = object()
_INDEX = "model.safetensors.index.json"
_SINGLE = "model.safetensors"
_CACHE_SNAPSHOT = re.compile(r"^models--(.+)$")


def sha256(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def weights_digest(files: dict[str, str]) -> str:
    """Hash sorted UTF-8 ``<relative path> TAB <bare SHA-256> LF`` lines."""
    if not files:
        raise ValueError("snapshot has no weight files")
    if any(not _HEX.fullmatch(h) or any(c in p for c in "\t\r\n") for p, h in files.items()):
        raise ValueError("weight entries need unambiguous paths and bare SHA-256 hashes")
    return sha256("".join(f"{p}\t{files[p]}\n" for p in sorted(files)).encode())


def _weight_files(names, read_index) -> list[str]:
    """The loader's weight set; ``read_index()`` returns the parsed index JSON."""
    names = set(names)
    if _INDEX in names:
        shards = sorted(set(read_index()["weight_map"].values()))
        missing = [s for s in shards if s not in names]
        if not shards or missing:
            raise ValueError(f"safetensors index names missing shards: {missing}")
        return shards
    if _SINGLE in names:
        return [_SINGLE]
    raise ValueError("no model.safetensors or model.safetensors.index.json; "
                     "only safetensors checkpoints can be bound by digest")


def tokenizer_identity(tok) -> dict:
    """Version-stable tokenizer identity: vocabulary, added tokens, special ids.

    Unlike ``backend_tokenizer.to_str()``, this does not change when transformers
    normalizes pre-tokenizer/decoder flags at load or tokenizers changes its
    serialization. Probe tokenization is the functional check for the rest.
    """
    backend = getattr(tok, "backend_tokenizer", tok)
    if not hasattr(backend, "get_added_tokens_decoder"):
        raise ValueError("tokenizer identity requires a fast tokenizer")
    added = backend.get_added_tokens_decoder()
    return {"vocab": backend.get_vocab(with_added_tokens=True),
            "added": {str(i): [t.content, bool(t.special)] for i, t in sorted(added.items())}}


def _file_hash(path: Path, cache: Path) -> str:
    resolved = path.resolve(strict=True)
    # Only HF's blobs/<LFS sha256> convention carries a content SHA-256.
    if path.is_symlink() and resolved.parent.name == "blobs" and _HEX.fullmatch(resolved.name):
        return resolved.name
    stat = resolved.stat()
    key = (str(resolved), stat.st_size, stat.st_mtime_ns)
    cache.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(cache)) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS hashes (path TEXT, size INTEGER, mtime INTEGER, digest TEXT, PRIMARY KEY(path,size,mtime))")
        row = db.execute("SELECT digest FROM hashes WHERE path=? AND size=? AND mtime=?", key).fetchone()
        if row and _HEX.fullmatch(row[0]):
            return row[0]
        with resolved.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        # Compare identity fields only: reading updates atime (relatime/macOS).
        after = resolved.stat()
        if any(getattr(after, k) != getattr(stat, k) for k in ("st_size", "st_mtime_ns", "st_ino", "st_dev")):
            raise ValueError("file changed while hashing")
        db.execute("INSERT OR REPLACE INTO hashes VALUES (?,?,?,?)", (*key, digest))
        return digest


@dataclass(frozen=True)
class ActualBinding:
    weights_digest: str
    tokenizer_digest: str
    chat_template_digest: str | None
    dims: Dims
    source: Source
    architecture: str
    model_family: str
    quantized: bool = False
    # None means unchecked; () means checked and passed. Never inferred from hashes.
    fingerprint_findings: tuple[Finding, ...] | None = None
    loaded: Any = field(default=None, repr=False, compare=False)


def _describe(config: dict, **values) -> ActualBinding:
    text = config.get("text_config") or config
    heads = text["num_attention_heads"]
    return ActualBinding(
        **values, architecture=config["architectures"][0],
        model_family=config["model_type"], quantized=bool(config.get("quantization_config")),
        dims=Dims(n_layers=text["num_hidden_layers"], d_model=text["hidden_size"],
                  n_heads=heads, n_kv_heads=text.get("num_key_value_heads", heads),
                  head_dim=text.get("head_dim") or text["hidden_size"] // heads),
    )


def _template(root: Path) -> str | None:
    jinja = root / "chat_template.jinja"
    if jinja.exists():
        return jinja.read_bytes().decode("utf-8")
    config = json.loads((root / "tokenizer_config.json").read_bytes())
    template = config.get("chat_template")
    if isinstance(template, list):
        template = {item["name"]: item["template"] for item in template}
    if isinstance(template, dict):
        template = template.get("default")
        if template is None:
            raise ValueError("chat template has no default; specify the template actually used")
    return template


def binding_from_snapshot(directory, *, hf_repo: str = "", revision: str = "",
                          chat_template: str | None | object = _DEFAULT_TEMPLATE, cache_path=None) -> ActualBinding:
    """Bind every weight file, tokenizer.json bytes and the selected template.

    ``chat_template`` overrides the snapshot default with the exact runtime string.
    The cache lives outside the snapshot and is keyed by resolved path/size/mtime_ns.
    """
    root = Path(directory)
    cache = Path(cache_path) if cache_path else Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "tenet" / "binding.sqlite3"
    if not (root / "tokenizer.json").is_file():
        raise TenetFormatError("tokenizer_required", "binding requires tokenizer.json; tokenizer fallback is reserved in format 0.1")
    names = [p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()]
    files = {name: _file_hash(root / name, cache)
             for name in _weight_files(names, lambda: json.loads((root / _INDEX).read_bytes()))}
    template = _template(root) if chat_template is _DEFAULT_TEMPLATE else chat_template
    return _describe(json.loads((root / "config.json").read_bytes()),
                     weights_digest=weights_digest(files),
                     tokenizer_digest=_tokenizer_digest(root / "tokenizer.json", root / "tokenizer_config.json"),
                     chat_template_digest=sha256(template.encode()) if template is not None else None,
                     source=Source(hf_repo=hf_repo, revision=revision))


def binding_from_repository(hf_repo: str, revision: str) -> ActualBinding:
    """Read HF blob metadata and small config files, never download weight files.

    Non-LFS tokenizer.json is fetched because Git's SHA-1 is not its SHA-256.
    A weight without an LFS SHA-256 is refused rather than downloaded.
    """
    from huggingface_hub import HfApi, hf_hub_download

    info = HfApi().model_info(hf_repo, revision=revision, files_metadata=True)
    entries = {s.rfilename: s for s in info.siblings}
    if "tokenizer.json" not in entries:
        raise TenetFormatError("tokenizer_required", "binding requires tokenizer.json; tokenizer fallback is reserved in format 0.1")
    def blob(name):
        lfs = entries[name].lfs
        return (lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None))
    def fetch(name):
        return Path(hf_hub_download(hf_repo, name, revision=info.sha))
    files = {}
    for name in _weight_files(entries, lambda: json.loads(fetch(_INDEX).read_bytes())):
        digest = blob(name)
        if not digest:
            raise ValueError(f"weight {name!r} has no LFS SHA-256 metadata")
        files[name] = digest
    config = json.loads(fetch("config.json").read_bytes())
    tok = _tokenizer_digest(fetch("tokenizer.json"), fetch("tokenizer_config.json"))
    if "chat_template.jinja" in entries:
        template = fetch("chat_template.jinja").read_bytes().decode("utf-8")
    else:
        template = _template(fetch("tokenizer_config.json").parent)
    return _describe(config, weights_digest=weights_digest(files), tokenizer_digest=tok,
                     chat_template_digest=sha256(template.encode()) if template is not None else None,
                     source=Source(hf_repo=hf_repo, revision=info.sha))


def _cache_source(root: Path) -> tuple[str, str]:
    """(repo, revision) only for an HF cache ``models--org--name/snapshots/<sha>``."""
    match = _CACHE_SNAPSHOT.fullmatch(root.parent.parent.name)
    if root.parent.name == "snapshots" and match and re.fullmatch(r"[0-9a-f]{40}", root.name):
        return match.group(1).replace("--", "/"), root.name
    return "", ""


def actual_binding(loaded) -> ActualBinding:
    """Bind the loaded checkpoint's local snapshot, without network access.

    This describes on-disk checkpoint bytes; callers that mutate weights in memory
    must run functional verification too. No source registry hash is substituted:
    an arbitrary local directory records an empty source repo and revision.
    """
    from dataclasses import replace

    from huggingface_hub import snapshot_download

    name = getattr(loaded.model.config, "_name_or_path", "")
    root = Path(name) if name else None
    if root is not None and root.is_dir():
        repo, revision = _cache_source(root.absolute())
    else:
        repo = name or loaded.spec.hf_repo
        revision = getattr(loaded.model.config, "_commit_hash", None) or loaded.spec.revision
        if not revision:
            raise ValueError("loaded base has no pinned local snapshot")
        root = Path(snapshot_download(repo, revision=revision, local_files_only=True))
    tok = loaded.tokenizer
    template = tok.get_chat_template() if getattr(tok, "chat_template", None) else None
    result = binding_from_snapshot(root, hf_repo=repo, revision=revision, chat_template=template)
    # Bind the tokenizer source, including snapshot-declared added tokens.
    tok_path = Path(getattr(tok, "name_or_path", ""))
    tok_root = tok_path if tok_path.is_dir() and (tok_path / "tokenizer.json").exists() else root
    tok_file = tok_root / "tokenizer.json"
    result = replace(result, tokenizer_digest=_tokenizer_digest(tok_file, tok_root / "tokenizer_config.json"))
    # Refuse in-memory vocabulary edits (e.g. add_tokens) that the file digest
    # would hide. Flag normalization by transformers at load is not an edit.
    from tokenizers import Tokenizer
    if tokenizer_identity(tok) != _snapshot_identity(Tokenizer.from_file(str(tok_file)), tok_root):
        raise ValueError("runtime tokenizer vocabulary differs from tokenizer.json; save it before binding")
    config = loaded.model.config.to_dict()
    config["architectures"] = [type(loaded.model).__name__]
    runtime_description = _describe(config, weights_digest=result.weights_digest,
                                    tokenizer_digest=result.tokenizer_digest,
                                    chat_template_digest=result.chat_template_digest, source=result.source)
    return replace(result, dims=runtime_description.dims, architecture=runtime_description.architecture,
                   model_family=runtime_description.model_family, loaded=loaded,
                   quantized=result.quantized or bool(getattr(loaded.model, "is_quantized", False)))


def _declared_extras(file_tokenizer, config_path: Path) -> dict:
    identity = tokenizer_identity(file_tokenizer)
    config = json.loads(config_path.read_bytes()) if config_path.exists() else {}
    extras = {}
    for index, token in (config.get("added_tokens_decoder") or {}).items():
        if str(index) not in identity["added"] and token.get("content") not in identity["vocab"]:
            extras[str(index)] = [token["content"], bool(token.get("special", False))]
    return extras


def _tokenizer_digest(tok_file: Path, config_path: Path) -> str:
    """Keep legacy byte hashes unless config adds tokens absent from tokenizer.json."""
    from tokenizers import Tokenizer

    data = tok_file.read_bytes()
    extras = _declared_extras(Tokenizer.from_str(data.decode("utf-8")), config_path)
    return sha256(data + canonicalize(extras) if extras else data)


def _snapshot_identity(file_tokenizer, root: Path) -> dict:
    """The vocabulary transformers loads, including snapshot-declared added tokens."""
    identity = tokenizer_identity(file_tokenizer)
    for index, token in _declared_extras(file_tokenizer, root / "tokenizer_config.json").items():
        identity["added"][index] = token
        identity["vocab"][token[0]] = int(index)
    return identity


def verify_binding(declared, actual: ActualBinding) -> list[Finding]:
    """Check a Binding (or opened SteeringFile), returning stable error findings.

    With an opened file and ``actual.loaded``, required probes run automatically.
    Otherwise supply ``actual.fingerprint_findings`` from verify_fingerprint for
    this file/model pair. Quantized bases always require probes, even when listed
    or byte-identical. Overrides belong to the caller, never this verifier.
    """
    file = declared if hasattr(declared, "manifest") else None
    binding = file.manifest.binding if file else Binding.model_validate(declared)
    findings = []
    def mismatch(code, path, message):
        findings.append(Finding(code, "error", "binding." + path, message))
    for key in ("architecture", "model_family", "dims", "tokenizer_digest", "chat_template_digest"):
        if getattr(binding, key) != getattr(actual, key):
            mismatch("binding_" + key + "_mismatch", key, f"{key} differs from the loaded base")
    derivative = binding.derivatives
    policy = derivative.policy if derivative else "exact"
    allowed = [binding.weights_digest]
    if policy == "listed":
        allowed += [x.weights_digest for x in derivative.listed or ()]
    if policy != "fingerprint" and actual.weights_digest not in allowed:
        mismatch("binding_weights_mismatch", "weights_digest", "weight digest is not permitted by derivative policy")
    if policy == "fingerprint" or actual.quantized:
        checks = actual.fingerprint_findings
        if file is not None and actual.loaded is not None:
            from .fingerprint import verify_fingerprint
            checks = verify_fingerprint(actual.loaded, file)
        if checks is None:
            mismatch("binding_fingerprint_required", "derivatives", "load-time functional probe check is required")
        else:
            findings.extend(checks)
    return findings


MAX_ADAPTER_BYTES = 256 << 20
LORA_PREFIX = "base_model.model."


@dataclass(frozen=True)
class CompanionTensors:
    """A verified companion: its manifest entry and float32 CPU ``(A [r, in], B [out, r])``
    factors per target module, read from the very bytes whose SHA-256 was checked."""

    adapter: Any
    lora: dict = field(repr=False)


def resolve_adapters(file, root=None) -> list[CompanionTensors]:
    """Read every ``binding.adapters`` entry beside the file (or under ``root``), fail closed.

    Codes: ``adapter_missing`` (no file, or an in-memory file without ``root``),
    ``adapter_digest_mismatch`` (bytes differ from ``sha256``) and ``adapter_invalid`` (not a
    PEFT LoRA with exactly the declared target modules, rank and finite float factors). A file
    that names an adapter never runs without it. ``file_too_large`` refuses adapters over 256 MiB.
    """
    from safetensors.torch import load

    adapters = file.manifest.binding.adapters or ()
    if not adapters:
        return []
    if root is None:
        if getattr(file, "path", None) is None:
            raise TenetFormatError("adapter_missing", "companion adapters resolve beside the steering "
                                   "file; this file was not read from disk, so pass its directory")
        root = Path(file.path).parent
    root, out = Path(root), []
    for a in adapters:
        try:
            data = ct.read_capped(root / a.path, MAX_ADAPTER_BYTES)
        except OSError:
            raise TenetFormatError("adapter_missing", f"companion adapter {a.id!r} is missing at "
                                   f"{a.path}; the file cannot run without it") from None
        if sha256(data) != a.sha256:
            raise TenetFormatError("adapter_digest_mismatch", f"companion adapter {a.id!r} at {a.path} "
                                   "does not match its declared sha256")
        bad = TenetFormatError("adapter_invalid", f"companion adapter {a.id!r} is not a rank-{a.rank} "
                               "PEFT LoRA over exactly its target modules")
        try:
            tensors = load(data)
        except Exception:
            raise bad from None
        names = {m: tuple(f"{LORA_PREFIX}{m}.lora_{r}.weight" for r in "AB") for m in a.target_modules}
        if set(tensors) != {n for pair in names.values() for n in pair}:
            raise bad
        lora = {}
        for module, (ka, kb) in names.items():
            A, B = tensors[ka], tensors[kb]
            if (A.ndim != 2 or B.ndim != 2 or A.shape[0] != a.rank or B.shape[1] != a.rank
                    or not A.is_floating_point() or not B.is_floating_point()
                    or not (A.isfinite().all() and B.isfinite().all())):
                raise bad
            lora[module] = (A.float(), B.float())
        out.append(CompanionTensors(a, lora))
    return out
