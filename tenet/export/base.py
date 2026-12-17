"""Discovered export targets and auditable conversion reports."""

import importlib
import json
import pkgutil
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

from tenet.errors import TenetError
from tenet.format import SteeringFile, read_file


@dataclass
class ExportReport:
    behavior_digest: str
    target: str
    exactness: Literal['exact', 'exact_if', 'approximate', 'refused'] = 'exact_if'
    conditions: list[str] = field(default_factory=list)
    dropped_features: list[str] = field(default_factory=list)
    parity: dict = field(default_factory=lambda: {
        'status': 'not_measured', 'max_logit_difference': None, 'kl': None,
    })
    output: str | None = None
    per_op: dict[str, Literal["exact", "exact_if", "approximate", "refused"]] = field(default_factory=dict)

    def classify_ops(self, source, *, refusal=None):
        """Attribute losses and refusals to ops or their gates; fail closed if unscoped."""
        scopes = {op.id: {op.id} | ({op.gate.id} if op.gate else set())
                  for op in source.manifest.ops}
        known = set().union(*scopes.values()) if scopes else set()
        losses = {loss.split(":", 1)[0] for loss in self.dropped_features}
        cause = refusal.split(":", 1)[0] if refusal else None
        unscoped = bool(losses - known)
        unknown_refusal = refusal is not None and cause not in known and not losses
        for oid, ids in scopes.items():
            self.per_op[oid] = (
                "refused" if unknown_refusal or cause in ids else
                "approximate" if unscoped or losses & ids else "exact_if")

    def write(self, path):
        Path(path).write_text(json.dumps(asdict(self), indent=2) + '\n')


class ExportError(TenetError):
    code = 'export_refused'
    exit_code = 3

    def __init__(self, message, report=None, *, code=None):
        super().__init__(message, code=code)
        self.report = report


class UnsupportedGateRead(ValueError):
    code = 'unsupported_gate_read'


class UnsupportedCompanionAdapter(ValueError):
    code = 'unsupported_companion_adapter'


def check_gate_reads(source, target):
    """No export implements an independent unsteered prompt read or a companion adapter."""
    for adapter in source.manifest.binding.adapters or ():
        raise UnsupportedCompanionAdapter(f'{adapter.id}: unsupported_companion_adapter: {target} '
                                          'cannot apply a companion adapter before steering')
    for gate in source.manifest.gates:
        if gate.read:
            raise UnsupportedGateRead(f'{gate.id}: unsupported_gate_read: {target} cannot express {gate.read}')


def targets():
    """Discover modules declaring NAME and export; helpers need no registry entry."""
    from tenet.export import targets as package

    result = {}
    for item in sorted(pkgutil.iter_modules(package.__path__), key=lambda x: x.name):
        module = importlib.import_module(f'{package.__name__}.{item.name}')
        if hasattr(module, 'NAME') and callable(getattr(module, 'export', None)):
            if module.NAME in result:
                raise ValueError(f'duplicate export target: {module.NAME}')
            result[module.NAME] = module
    return result


def convert(file, out_dir, target, build, *, allow_approx=False):
    source = file if isinstance(file, SteeringFile) else read_file(file)
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    # In-memory files have no path; their verified digest is a stable, safe name.
    stem = (source.digests.behavior_digest.replace(':', '-') if isinstance(file, SteeringFile)
            else Path(file).name.removesuffix('.tenet.safetensors'))
    output = directory / f'{stem}.{target}.gguf'
    sidecar = directory / f'{stem}.{target}.export.json'
    if output.exists():
        raise TenetError(f'export destination already exists: {output}',
                         code='destination_exists', exit_code=3)
    report = ExportReport(source.digests.behavior_digest, target, conditions=[
        'Use the source base revision and verify its binding separately.',
        'Use the recorded default strength; runtime overrides are not preserved.',
        'Runtime numerical parity must be measured before use.',
    ])
    try:
        check_gate_reads(source, target)
        metadata, tensors = build(source, report)
        if report.dropped_features:
            report.exactness = 'approximate'
            if not allow_approx:
                raise ValueError('approximate export requires allow_approx: ' + '; '.join(report.dropped_features))
        from .targets.gguf_common import write_gguf
        write_gguf(output, metadata, tensors)
        report.output = str(output)
    except FileExistsError as exc:
        raise TenetError(f'export destination already exists: {output}',
                         code='destination_exists', exit_code=3) from exc
    except ValueError as exc:
        report.classify_ops(source, refusal=str(exc))
        report.exactness = 'refused'
        report.conditions.append(str(exc))
        report.write(sidecar)
        raise ExportError(str(exc), report, code=getattr(exc, 'code', None)) from exc
    report.classify_ops(source)
    report.write(sidecar)
    return report


def policy_losses(op, report):
    """An explicit opt-in can widen selectors and schedules, never gates."""
    if op.gate is not None:
        raise ValueError(f'{op.id}: gates cannot be expressed by {report.target}')
    if op.strength.min is not None or op.strength.max is not None:
        report.conditions.append(
            f'{op.id}: validated range [{op.strength.min},{op.strength.max}] not preserved; '
            f'target runs at default {op.strength.default}')
    for name, present in [
        ('positions', op.apply.positions != 'all'), ('phases', bool(op.apply.phases)),
        ('roles', bool(op.apply.roles)),
        ('schedule', op.schedule.type != 'constant'),
    ]:
        if present:
            report.dropped_features.append(f'{op.id}: {name}')
