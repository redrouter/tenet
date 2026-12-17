"""Concept-pack projection transport from the documented safetensors/JSON layout."""

import hashlib
import json
import re
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from tenet.export.parity import artifact, constant_policy, measure_import, write_json

from .gguf_common import imported

NAME = 'obliteratus'


def export(file, out_dir, *, allow_approx=False, loaded=None):
    report = artifact(file, out_dir, NAME, '.safetensors', _build)
    return measure_import(file, loaded, report, import_file)


def _build(source, report, path):
    if len(source.manifest.ops) != 1:
        raise ValueError('concept pack requires one ablate op')
    op = source.manifest.ops[0]
    constant_policy(op, report)
    if op.kind != 'ablate' or op.site != 'resid_post' or 'write' in op.tensors:
        raise ValueError('concept pack requires resid_post ablation with identical read/write basis')
    alpha = source.tensor(op.tensors['alpha']) * op.strength.default
    if not torch.equal(alpha, torch.ones_like(alpha)):
        raise ValueError('concept pack stores no per-direction strength; requires full removal')
    values = {}
    for i, layer in enumerate(op.layers):
        basis = source.tensor(op.tensors['basis'])[i].float()
        values[f'subspaces.{layer}'] = basis.contiguous()
        if op.rank == 1:
            values[f'directions.{layer}'] = basis[0].contiguous()
        if 'ref_mean' in op.tensors:
            values[f'reference_means.{layer}'] = source.tensor(op.tensors['ref_mean'])[i].float()
    save_file(values, str(path))
    binding = source.manifest.binding
    write_json(path.with_suffix('.json'), {
        'schema_version': 1, 'model_id': binding.source.hf_repo,
        'model_revision': binding.source.revision, 'dtype': 'float32',
        'tensor_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
        'activation_identity': {'site': op.site, 'positions': 'all_tokens'},
        'pack_provenance': {'behavior_digest': source.digests.behavior_digest},
    })
    report.conditions.append('Apply project with alpha=1 and reference=mean when means are present.')


def import_file(path, *, binding, layers=None, site=None):
    path = Path(path)
    meta = json.loads(path.with_suffix('.json').read_text())
    if meta.get('schema_version') != 1:
        raise ValueError('unsupported concept schema_version')
    if meta.get('tensor_sha256') != hashlib.sha256(path.read_bytes()).hexdigest():
        raise ValueError('concept tensor_sha256 mismatch')
    declared = binding.model_dump() if hasattr(binding, 'model_dump') else binding
    if (meta.get('model_id') != declared['source']['hf_repo']
            or meta.get('model_revision') != declared['source']['revision']):
        raise ValueError('concept base provenance disagrees with binding')
    identity = meta.get('activation_identity', {})
    if site is None:
        site = identity.get('site')
    if site != 'resid_post' or identity.get('positions', 'all_tokens') != 'all_tokens':
        raise ValueError('concept import requires explicit resid_post, all_tokens mapping')
    values = load_file(str(path))
    if any(not re.fullmatch(r'(directions|subspaces|reference_means)\.(0|[1-9][0-9]*)', k)
           for k in values):
        raise ValueError('unsupported concept tensor layout')
    ids = sorted({int(k.split('.')[1]) for k in values if not k.startswith('reference_means.')})
    if not ids or (layers is not None and list(layers) != ids):
        raise ValueError('concept layers disagree with explicit mapping')
    mean_ids = {int(k.split('.')[1]) for k in values if k.startswith('reference_means.')}
    if mean_ids and mean_ids != set(ids):
        raise ValueError('reference mean layers must equal direction layers')
    basis, means = [], []
    for layer in ids:
        u = values.get(f'subspaces.{layer}')
        if u is None:
            u = values[f'directions.{layer}'][None]
            u = u / u.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        basis.append(u.float())
        means.append(values.get(f'reference_means.{layer}', torch.zeros(u.shape[-1])).float())
    if len({tuple(u.shape) for u in basis}) != 1:
        raise ValueError('concept layers need equal rank and width')
    op = {'id': 'imported', 'kind': 'ablate', 'site': site, 'layers': ids,
          'rank': basis[0].shape[0], 'tensors': {k: f'op.imported.{k}'
                                              for k in ('basis', 'alpha')}}
    tensors = {'op.imported.basis': torch.stack(basis),
               'op.imported.alpha': torch.ones(len(ids), basis[0].shape[0])}
    if any(k.startswith('reference_means.') for k in values):
        op['tensors']['ref_mean'] = 'op.imported.ref_mean'
        tensors['op.imported.ref_mean'] = torch.stack(means)
    return imported(binding, [op], tensors, NAME)
