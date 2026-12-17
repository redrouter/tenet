"""Static, model-free audit. Gates are always disclosed, including unused gates."""

from __future__ import annotations

import json
from dataclasses import dataclass

import torch

from .io import SteeringFile, read_file

_DESCRIPTIONS = {
    "add": "Add a steering vector",
    "ablate": "Scale down (alpha) coordinates along read directions, relative to ref_mean if given",
    "affine": "Replace subspace coordinates with an affine map",
    "clamp": "Clip read coordinates to lower and upper bounds",
    "head_add": "Add vectors to selected attention heads",
    "writer_delta": "Add a low-rank weight delta using the dense writer input",
}
_REQUIRED_PROVENANCE = ("producer", "method", "datasets", "seed", "compute", "reproduce", "created")


@dataclass(frozen=True)
class AuditReport:
    data: dict

    def to_json(self):
        return json.dumps(self.data, sort_keys=True, allow_nan=False)

    def to_text(self):
        """Readable prose plus complete structured details; no gate is omitted."""
        d = self.data
        lines = [f"Audit: {d['name']}", f"Data-only: {d['data_only']}",
                 f"Input-dependent: {d['input_dependent']}"]
        for op in d["ops"]:
            lines.append(f"Op {op['id']}: {op['description']} at {op['site']}, layers {op['layers']}; "
                         f"strength {op['strength']}; applies {op['apply']}; schedule {op['schedule']}; "
                         f"gate {op.get('gate')}; input-dependent {op['input_dependent']} "
                         f"({', '.join(op['input_dependent_reasons']) or 'no conditions'})")
        for gate in d["gates"]:
            lines.append(f"Gate {gate['id']}: {gate['description']}; threshold {gate['fn']['threshold']}; "
                         f"input-dependent; firing rate: not measured; details {json.dumps(gate, sort_keys=True)}")
        b = d["binding"]
        lines.append(f"Base binding: {b['architecture']} ({b['model_family']}), "
                     f"source {b['source']['hf_repo']} at {b['source']['revision']}; "
                     f"weights {b['weights_digest']}; {d['binding_verification']}")
        for a in d["companion_adapters"]:
            lines.append(f"Companion adapter {a['id']}: {a['description']}; rank {a['rank']}, alpha "
                         f"{a['alpha']}, {len(a['target_modules'])} target modules "
                         f"({', '.join(a['target_modules'])}); file {a['path']}, {a['sha256']}")
        gaps = d["provenance_completeness"]["missing"]
        lines.append("Missing provenance declarations: " + (", ".join(gaps) or "none"))
        for name, stats in d["tensors"].items():
            lines.append(f"Tensor {name}: shape {stats['shape']}, {stats['dtype']}; "
                         f"{stats['finite_count']} of {stats['count']} values finite; "
                         f"finite range {stats['finite_min']} to {stats['finite_max']}, "
                         f"mean {stats['finite_mean']}, standard deviation {stats['finite_std']}, "
                         f"L2 norm {stats['finite_l2_norm']}; NaNs {stats['nan_count']}, "
                         f"infinities +{stats['positive_infinity_count']}/-{stats['negative_infinity_count']}")
        for key in ("license", "description", "file_version", "calibration", "scorecard",
                    "binding", "conventions", "phases", "digests", "provenance"):
            lines.append(f"{key}: {json.dumps(d[key], sort_keys=True, allow_nan=False)}")
        lines.append(d["firing_rate_note"])
        return "\n".join(lines)


def _stats(tensor):
    x = tensor.double()
    finite = x[torch.isfinite(x)]
    return {"shape": list(tensor.shape), "dtype": str(tensor.dtype), "count": x.numel(),
            "finite_count": finite.numel(), "nan_count": int(x.isnan().sum()),
            "positive_infinity_count": int(torch.isposinf(x).sum()),
            "negative_infinity_count": int(torch.isneginf(x).sum()),
            "finite_min": float(finite.min()) if finite.numel() else None,
            "finite_max": float(finite.max()) if finite.numel() else None,
            "finite_mean": float(finite.mean()) if finite.numel() else None,
            "finite_std": float(finite.std(correction=0)) if finite.numel() else None,
            "finite_l2_norm": float(finite.norm())}


def audit_file(path: str | SteeringFile) -> AuditReport:
    """Read a verified safetensors file and report declarations, never model claims."""
    file = path if isinstance(path, SteeringFile) else read_file(path)
    m = file.manifest
    ops = []
    for op in m.ops:
        desc = _DESCRIPTIONS[op.kind]
        if op.learned:
            desc += " (learned LoReFT edit)"
        if "write" in op.tensors:
            desc += "; separate read and write directions"
        if op.kind == "clamp":
            desc += "; infinite endpoints are one-sided bounds"
        reasons = [label for condition, label in (
            (op.gate is not None, "gate"),
            (op.strength.unit == "resid_norm_rel_live", "live residual norm"),
            (op.kind == "clamp", "clamp coordinate thresholds"),
            (bool(op.apply.phases), "phase selection"),
            (bool(op.apply.roles), "role selection"),
            (op.apply.positions != "all", "position selection"),
            (getattr(op.schedule, "over", None) == "phase_token_index", "phase-relative schedule"),
        ) if condition]
        ops.append({**op.model_dump(), "description": desc,
                    "strength": {**op.strength.model_dump(),
                                 "min": op.strength.min if op.strength.min is not None else op.strength.default,
                                 "max": op.strength.max if op.strength.max is not None else op.strength.default},
                    "input_dependent": bool(reasons), "input_dependent_reasons": reasons,
                    "activation_dependent": op.kind in {"ablate", "affine", "clamp", "writer_delta"}})
    gates = [{**g.model_dump(), "input_dependent": True, "firing_rate": "not measured",
              "description": ("Linear probe: dot product plus bias" if g.kind == "linear_probe"
                              else "CAST cosine of activation and tanh of its concept projection"),
              "used_by": [op.id for op in m.ops if op.gate and op.gate.id == g.id]}
             for g in m.gates]
    provenance = m.provenance.model_dump() if m.provenance else {}
    missing = [k for k in _REQUIRED_PROVENANCE if k not in provenance or provenance[k] in ({}, [], "")]
    # Presence is not reproducibility: list incomplete nested declarations explicitly.
    for key, fields in {"producer": ("tool", "version", "commit"),
                        "method": ("name", "params"), "reproduce": ("command", "lockfile_digest")}.items():
        if key in provenance:
            missing.extend(f"{key}.{f}" for f in fields if f not in provenance[key])
    for i, dataset in enumerate(provenance.get("datasets", [])):
        missing.extend(f"datasets[{i}].{f}" for f in ("name", "uri", "sha256", "n", "license") if f not in dataset)
    return AuditReport({"name": m.name, "data_only": True,
                        "license": m.license, "license_present": bool(m.license),
                        "description": m.description, "file_version": m.file_version,
                        "calibration": m.calibration.model_dump() if m.calibration else None,
                        "scorecard": m.scorecard.model_dump() if m.scorecard else None,
                        "data_only_note": "Verified safetensors and JSON; no executable payload is loaded.",
                        "input_dependent": bool(gates) or any(o["input_dependent"] for o in ops),
                        "ops": ops, "gates": gates, "binding": m.binding.model_dump(),
                        "companion_adapters": [
                            {**a.model_dump(), "description": "LoRA applied to the base before every op; "
                             "the file refuses to load unless these exact bytes are present"}
                            for a in m.binding.adapters or ()],
                        "binding_verification": "not measured against a loaded model",
                        "conventions": m.conventions.model_dump(),
                        "phases": m.phases.model_dump() if m.phases else None,
                        "digests": file.digests.model_dump(), "provenance": provenance,
                        "provenance_completeness": {"complete": not missing, "missing": missing,
                                                    "note": "Declaration completeness only; claims are not verified."},
                        "tensors": {name: _stats(file.tensor(name)) for name in sorted(file.raw)},
                        "firing_rate_note": "Gate firing rates: not measured. Measurement requires a model "
                                            "and evaluation sets and is not supported yet."})
