"""Sample corresponding row blocks and compare reports on shared coordinates."""

import re
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from statistics import median

from .decode import read_rows
from .math import compare, fingerprint
from .remote import RemoteModel


def _select(names, pattern, layers):
    try:
        regex = re.compile(pattern)
    except re.error as exc:
        raise ValueError(f"Invalid tensor pattern: {exc}") from exc
    groups = {}
    for name in names:
        match = regex.search(name)
        if match:
            key = match.groupdict().get("layer")
            if "layer" in regex.groupindex and key is None:
                raise ValueError("Layer capture must match every selected tensor")
            groups.setdefault(int(key) if key is not None else name, []).append(name)
    keys = sorted(groups)
    if not keys:
        raise ValueError("No base tensors matched the pattern")
    if layers and len(keys) > layers:
        keys = ([keys[len(keys) // 2]] if layers == 1 else
                [keys[round(i * (len(keys) - 1) / (layers - 1))] for i in range(layers)])
    return [name for key in keys for name in sorted(groups[key])]


def scan(base, target, *, pattern, base_revision="main", target_revision="main",
         layers=8, rows=8, workers=4):
    """Sample by tensor, or group by a numeric named regex capture 'layer'."""
    return scan_models(RemoteModel(base, base_revision), RemoteModel(target, target_revision),
                       pattern=pattern, layers=layers, rows=rows, workers=workers)


def scan_models(base, target, *, pattern, layers=8, rows=8, workers=4, reader=read_rows):
    """Compare two indexed models. Zero layers or rows selects all on that axis."""
    if layers < 0 or rows < 0 or not 1 <= workers <= 32:
        raise ValueError("Expected nonnegative layers and rows, and 1–32 workers")
    selected = _select(base.names(), pattern, layers)
    tensors, skipped = {}, {}

    def measure(name):
        if name not in target.names():
            return "missing target"
        a, b = base.info(name), target.info(name)
        if a.shape != b.shape or len(a.shape) != 2 or min(a.shape) < 1:
            return "incompatible or non-matrix shape"
        size, width = a.shape
        count = min(rows or size, size)
        seed = int.from_bytes(sha256(name.encode()).digest()[:4], "little")
        start = seed % (size - count + 1)
        step = max(1, (1 << 18) // width)

        def chunks():
            for first in range(start, start + count, step):
                n = min(step, start + count - first)
                yield first, reader(base, name, first, n), reader(target, name, first, n)

        result = fingerprint(chunks(), a.shape, seed=seed)
        result.update(start=start, base_dtype=a.dtype, target_dtype=b.dtype)
        return result

    with ThreadPoolExecutor(workers) as pool:
        for name, value in zip(selected, pool.map(measure, selected)):
            if isinstance(value, str):
                skipped[name] = value
            else:
                tensors[name] = value
    if not tensors:
        raise ValueError("No compatible matrix pairs in selection")
    hashes = set(base.files.values()) - {None}
    for model in (base, target):
        if any(h is not None and not re.fullmatch("[a-f0-9]{64}", h) for h in model.files.values()):
            raise ValueError("Invalid shard digest")
    return dict(version=1, base=base.repo, base_sha=base.sha, target=target.repo,
                target_sha=target.sha, pattern=pattern, layers=layers, rows=rows,
                base_tensors=len(base.names()), target_tensors=len(target.names()),
                target_shards=len(target.files), target_hashes=sorted(h for h in target.files.values() if h),
                matching_shards=sum(h in hashes for h in target.files.values()),
                tensors=tensors, skipped=skipped)


def summary(report):
    data = {k: v for k, v in report.items() if k not in ("tensors", "target_hashes")}
    tensors = report["tensors"].values()
    ratios = [t["relative_norm"] for t in tensors if t["relative_norm"] is not None]
    return dict(data, measured=len(tensors), changed=sum(t["changed"] > 0 for t in tensors),
                entries=sum(t["rows_read"] * t["cols"] for t in tensors),
                median_relative_norm=median(ratios) if ratios else None)


def compare_reports(left, right):
    """Summarize like-for-like deltas, excluding zero vectors from cosine."""
    if left.get("version") != 1 or right.get("version") != 1:
        raise ValueError("Expected version 1 reports")
    if left["base_sha"] != right["base_sha"] or left["base"] != right["base"]:
        raise ValueError("Reports require the same pinned base")
    a, b = left["tensors"], right["tensors"]
    shared = sorted(a.keys() & b.keys())
    if not shared:
        raise ValueError("No common tensors")
    scores = {k: compare(a[k], b[k]) for k in shared}
    cosines = [v["cosine"] for v in scores.values() if v["cosine"] is not None]
    complete = all(r.get("target_hashes") and len(r["target_hashes"]) == r["target_shards"]
                   for r in (left, right))
    return dict(same_shard_set=left["target_hashes"] == right["target_hashes"] if complete else None,
                left=left["target"], right=right["target"], shared=len(shared),
                left_sha=left["target_sha"], right_sha=right["target_sha"],
                nonzero_pairs=len(cosines), median_cosine=median(cosines) if cosines else None,
                identical_changed=sum(v["same_delta"] and a[k]["changed"] > 0
                                      for k, v in scores.items()), tensors=scores)
