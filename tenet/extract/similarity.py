"""Layerwise direction/subspace comparison, restricted to the same exact base."""
from __future__ import annotations

import torch

from tenet.errors import TenetError
from tenet.format.io import SteeringFile, read_file


def principal_cosines(a, b):
    """Cosines of principal angles between row spaces (sign/basis invariant).

    A zero-rank space has no angles. Unequal ranks return min(rank_a, rank_b)
    angles; ranks are also reported so containment cannot masquerade as equality.
    """
    def basis(x):
        x = torch.as_tensor(x, dtype=torch.float64)
        if x.ndim != 2 or not torch.isfinite(x).all():
            raise ValueError("directions must be finite matrices")
        _, s, vh = torch.linalg.svd(x, full_matrices=False)
        tol = max(x.shape) * torch.finfo(x.dtype).eps * (float(s.max()) if s.numel() else 0.)
        return vh[s > tol]
    a, b = basis(a), basis(b)
    if a.shape[1] != b.shape[1]:
        raise ValueError("direction dimensions differ")
    return torch.linalg.svdvals(a @ b.T).clamp(0, 1).tolist(), len(a), len(b)


def _spaces(file):
    spaces = {}
    for op in file.manifest.ops:
        roles = ["vector"] if op.kind in {"add", "head_add"} else ["basis"]
        if "write" in op.tensors:
            roles.append("write")
        for role in roles:
            tensor = file.tensor(op.tensors[role])
            if op.kind == "head_add":
                tensor = tensor * file.tensor(op.tensors["head_mask"]).unsqueeze(-1)
            for i, layer in enumerate(op.layers):
                rows = tensor[i].reshape(1, -1) if role == "vector" else tensor[i]
                labels = (["write"] if role in {"vector", "write"} else
                          ["read"] if "write" in op.tensors else ["read", "write"])
                for label in labels:
                    spaces.setdefault((op.site, layer, label), []).append(rows)
    return {k: torch.cat(v) for k, v in spaces.items()}


def compare_files(a, b):
    """Compare geometric spans, independent of strength, gates and scheduling."""
    a = a if isinstance(a, SteeringFile) else read_file(a)
    b = b if isinstance(b, SteeringFile) else read_file(b)
    keys = ("weights_digest", "tokenizer_digest", "chat_template_digest", "dims", "architecture", "model_family")
    if any(getattr(a.manifest.binding, k) != getattr(b.manifest.binding, k) for k in keys):
        raise TenetError("direction comparison requires the same exact base", code="base_binding_mismatch", exit_code=4)
    left, right = _spaces(a), _spaces(b)
    rows = []
    for site, layer, role in sorted(left.keys() | right.keys()):
        key = (site, layer, role)
        if key not in left or key not in right:
            rows.append({"site": site, "layer": layer, "role": role, "comparable": False})
            continue
        cosines, rank_a, rank_b = principal_cosines(left[key], right[key])
        rows.append({"site": site, "layer": layer, "role": role, "comparable": bool(cosines),
                     "principal_angle_cosines": cosines, "rank_a": rank_a, "rank_b": rank_b})
    return {"a": a.digests.behavior_digest, "b": b.digests.behavior_digest, "layers": rows,
            "interpretation": "geometric spans only; strengths, gates and schedules ignored"}
