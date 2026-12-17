"""IBM additive layer-input JSON and explicit CAST invocation sidecars."""

import json
from pathlib import Path

import torch

from tenet.export.base import policy_losses
from tenet.export.parity import artifact, measure_import, write_json

NAME = 'svec'


def export(file, out_dir, *, allow_approx=False, loaded=None):
    from tenet.engine.steer import _open
    source = _open(file)
    report = artifact(file, out_dir, NAME, '.svec', _build, allow_approx=allow_approx)
    layers = sorted({layer for op in source.manifest.ops for layer in op.layers})
    return measure_import(source, loaded, report, import_file, layers=layers, site='resid_post')


def _build(source, report, path):
    directions, gates = {}, {}
    for gate in source.manifest.gates:
        if gate.kind != 'cast_cosine':
            raise ValueError(f'{gate.id}: non-CAST gate cannot be expressed by svec')
        if (gate.latch != 'after_prefill'
                or gate.site not in ('resid_pre', 'resid_post') or gate.reduce.fn not in ('mean', 'last')
                or gate.reduce.over not in ('prompt', 'prompt[-1]')
                or gate.fn.type != 'step' or gate.bias != 0):
            raise ValueError('CAST requires a latched prefill cosine step at a layer input')
        consumer = 0 if gate.site == 'resid_pre' else gate.layer + 1
        if consumer >= source.manifest.binding.dims.n_layers:
            raise ValueError('last block output has no following CAST layer input')
        gates[gate.id] = {**gate.model_dump(), 'direction': source.tensor(gate.w).tolist(),
                          'consumer_layer': consumer, 'comparator': 'smaller'}
    rules = []
    for op in source.manifest.ops:
        if op.kind != 'add' or op.site != 'resid_post':
            raise ValueError('.svec requires add at resid_post')
        # Validate policy independently of CAST gates, which the sidecar preserves.
        policy_losses(op.model_copy(update={'gate': None}), report)
        if op.strength.unit == 'resid_norm_rel_live':
            raise ValueError('live normalization cannot be encoded as a constant vector')
        values = source.tensor(op.tensors['vector']).float()
        if op.strength.unit == 'resid_norm_rel_static':
            values = values / values.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            values *= source.tensor('info.resid_norm_median')[op.layers, None]
        for layer, value in zip(op.layers, values * op.strength.default):
            key = str(layer + 1)
            if key in directions:
                raise ValueError('.svec requires one behavior vector per consumer layer')
            if layer + 1 >= source.manifest.binding.dims.n_layers:
                raise ValueError('last block output has no following CAST layer input')
            directions[key] = value.tolist()
            rules.append({'layer': layer + 1, 'gate': op.gate.model_dump() if op.gate and op.gate.id in gates else None})
    write_json(path, {'model_type': source.manifest.binding.model_family,
                      'directions': directions, 'explained_variances': {}})
    write_json(str(path) + '.json', {'version': 1, 'strength': 1, 'batch_size': 1,
                                    'gates': gates, 'rules': rules})
    report.conditions += ['CAST requires batch size 1; layer key L+1 edits block L output.',
                          'Use the sidecar invocation rules; native .svec omits gate configuration.',
                          'Reset CAST process-global latch state before each request.',
                          'CAST smaller uses >; source >= differs only at threshold equality.']


def import_file(path, *, binding, layers=None, site=None, strength=None, gates=None):
    if layers is None or site not in ('resid_post', 'resid_pre'):
        raise ValueError('.svec import requires explicit layers and site=resid_post')
    data = json.loads(Path(path).read_text())
    declared = binding.model_dump() if hasattr(binding, 'model_dump') else binding
    if data.get('model_type') != declared['model_family']:
        raise ValueError('model_type disagrees with binding')
    offset = 1 if site == 'resid_post' else 0
    ids = sorted(int(k) - offset for k in data['directions'])
    if ids != list(layers) or min(ids, default=-1) < 0 or (site == 'resid_pre' and ids != [0]):
        raise ValueError('layers must match .svec input indices minus one')
    sidecar = Path(str(path) + '.json')
    if not sidecar.exists() and (strength is None or gates != 'none'):
        raise ValueError('missing sidecar requires explicit strength= and gates=none')
    config = json.loads(sidecar.read_text()) if sidecar.exists() else {'gates': {}, 'rules': []}
    if sidecar.exists() and (config.get('version') != 1 or config.get('strength') != 1):
        raise ValueError('unsupported CAST invocation sidecar')
    ops, tensors = [], {}
    for i, layer in enumerate(ids):
        oid = f'v{i}'
        tensor = f'op.{oid}.vector'
        rule = next((r for r in config['rules'] if r['layer'] == layer + offset), {})
        ops.append({'id': oid, 'kind': 'add', 'site': site, 'layers': [layer],
                    'strength': {'unit': 'abs'}, 'tensors': {'vector': tensor},
                    **({'gate': rule['gate']} if rule.get('gate') else {})})
        tensors[tensor] = torch.tensor([data['directions'][str(layer + offset)]],
                                       dtype=torch.float32) * (1 if sidecar.exists() else strength)
    gates = []
    for entry in config['gates'].values():
        entry = dict(entry)
        tensors[entry['w']] = torch.tensor(entry.pop('direction'), dtype=torch.float32)
        consumer = entry.pop('consumer_layer')
        if (entry.pop('comparator') != 'smaller'
                or consumer != (0 if entry['site'] == 'resid_pre' else entry['layer'] + 1)
                or consumer >= declared['dims']['n_layers']):
            raise ValueError('unsupported CAST comparator or layer mapping')
        entry['site'], entry['layer'] = ('resid_pre', 0) if consumer == 0 else ('resid_post', consumer - 1)
        gates.append(entry)
    # imported validates all dimensions; gated files need gates present during validation.
    from tenet.format import Manifest, to_bytes
    manifest = Manifest.model_validate({'name': 'Imported svec', 'binding': binding,
                                        'ops': ops, 'gates': gates,
                                        'x-import': {'target': NAME, 'parity': 'not_measured'}})
    to_bytes(manifest, tensors)
    return manifest, tensors
