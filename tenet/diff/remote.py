"""Read public HF safetensors at one pinned revision, without caching weight files."""

import json
import re
import time
from collections.abc import KeysView
from dataclasses import dataclass
from functools import lru_cache
from http.client import IncompleteRead
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

_HUB = "https://huggingface.co"
_INDEX = "model.safetensors.index.json"
_MAX_HEADER = 100_000_000


@dataclass(frozen=True, slots=True)
class TensorInfo:
    shard: str
    shape: tuple[int, ...]
    dtype: str
    offset: int
    nbytes: int


def _get(url, start=None, length=None, total=None):
    headers = {"Accept-Encoding": "identity"}
    if start is not None:
        end = start + length - 1
        headers["Range"] = f"bytes={start}-{end}"
    for attempt in range(3):
        try:
            with urlopen(Request(url, headers=headers), timeout=60) as response:
                if start is None:
                    data = response.read(256 * 1024**2 + 1)
                    if response.status != 200 or len(data) > 256 * 1024**2:
                        raise ValueError("Unexpected or oversized HF metadata")
                    return data
                expected = f"bytes {start}-{end}/{total}"
                if response.status != 206 or response.headers.get("Content-Range") != expected:
                    raise ValueError(f"Server did not honor range {expected}")
                data = response.read(length + 1)
                if len(data) != length:
                    raise ValueError(f"Invalid response length for {expected}")
                return data
        except (URLError, TimeoutError, ConnectionError, IncompleteRead) as exc:
            if isinstance(exc, HTTPError) and exc.code not in {429, 500, 502, 503, 504}:
                raise ValueError(f"Cannot read public HF resource ({exc.code}): {url}") from exc
            if attempt == 2:
                raise ValueError(f"Failed to read {url} after retries") from exc
            time.sleep(2**attempt)


class RemoteModel:
    """Index eagerly, load up to eight shard headers on demand. No model code runs."""

    def __init__(self, repo: str, revision: str = "main"):
        if (
            not re.fullmatch(r"[\w.-]+(?:/[\w.-]+)?", repo)
            or ".." in repo
            or revision in {".", "..", ""}
        ):
            raise ValueError("Invalid HF model ID or revision")
        self.repo = repo
        metadata = _get(f"{_HUB}/api/models/{repo}/revision/{quote(revision, safe='')}?blobs=true")
        self.bytes_read = len(metadata)
        model = json.loads(metadata)
        self.sha = model["sha"]
        if not re.fullmatch("[0-9a-f]{40}", self.sha) or (
            re.fullmatch("[0-9a-f]{40}", revision) and revision != self.sha
        ):
            raise ValueError("Invalid or mismatched HF revision")
        self._root = f"{_HUB}/{repo}/resolve/{self.sha}/"
        entries = {f["rfilename"]: f for f in model["siblings"]}
        self._sizes = {k: v["size"] for k, v in entries.items() if k.endswith(".safetensors")}
        self._header = lru_cache(maxsize=8)(self._load_header)
        if _INDEX in entries:
            raw = _get(self._root + _INDEX)
            self.bytes_read += len(raw)
            self._map = json.loads(raw)["weight_map"]
            shards = set(self._map.values())
            if not shards or not shards <= self._sizes.keys():
                raise ValueError("Index refers to missing or invalid shards")
            # Intern repeated file names in large MoE indexes.
            canonical = {s: s for s in shards}
            for name, shard in self._map.items():
                self._map[name] = canonical[shard]
        else:
            shard = "model.safetensors"
            if shard not in self._sizes:
                if len(self._sizes) != 1:
                    raise ValueError("Expected one safetensors file or a model index")
                shard = next(iter(self._sizes))
            shards = {shard}
            self._map = dict.fromkeys(self._header(shard), shard)
        self.files = {s: (entries[s].get("lfs") or {}).get("sha256") for s in sorted(shards)}

    def _range(self, shard, start, length):
        if any(p in {"", ".", ".."} for p in shard.split("/")):
            raise ValueError("Invalid shard path")
        if start < 0 or length < 0 or start + length > self._sizes[shard]:
            raise ValueError("Range outside shard")
        if not length:
            return b""
        data = _get(self._root + quote(shard), start, length, self._sizes[shard])
        self.bytes_read += len(data)
        return data

    def _load_header(self, shard):
        size = int.from_bytes(self._range(shard, 0, 8), "little")
        if not 0 < size <= _MAX_HEADER:
            raise ValueError("Invalid safetensors header size")
        header = json.loads(self._range(shard, 8, size))
        header.pop("__metadata__", None)
        out = {}
        for name, row in header.items():
            a, b = row["data_offsets"]
            if not 0 <= a <= b <= self._sizes[shard] - 8 - size:
                raise ValueError(f"Invalid offsets for {name}")
            out[name] = TensorInfo(shard, tuple(row["shape"]), row["dtype"], 8 + size + a, b - a)
        return out

    def names(self) -> KeysView[str]:
        return self._map.keys()

    def shard(self, name: str) -> str:
        return self._map[name]

    def info(self, name: str) -> TensorInfo:
        return self._header(self._map[name])[name]

    def read(self, name: str, offset: int = 0, length: int | None = None) -> bytes:
        """Read bytes relative to this tensor, defaulting to its remaining payload."""
        t = self.info(name)
        if length is None:
            length = t.nbytes - offset
        if offset < 0 or length < 0 or offset + length > t.nbytes:
            raise ValueError(f"Range outside tensor {name}")
        return self._range(t.shard, t.offset + offset, length)
