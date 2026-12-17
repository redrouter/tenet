"""EasySteer direct/erase direction GGUFs from the documented block-output layout."""

import json
from pathlib import Path

import torch

from tenet.export.parity import artifact, constant_policy, measure_import, write_json

from .gguf_common import add_import, add_vectors, gguf, imported, read_gguf

NAME = 'easysteer'


def _write(path, source, vectors):
    writer = gguf().GGUFWriter(path, 'controlvector')
    try:
        writer.add_string('controlvector.model_hint', source.manifest.binding.model_family)
        writer.add_string('controlvector.method', 'tenet')
        writer.add_uint32('controlvector.layer_count', len(vectors))
        writer.add_string('controlvector.easysteer', json.dumps(
            {'version': 1, 'component': 'hidden_states', 'metadata': {}}))
        for name, vector in vectors.items():
            data = vector.detach().cpu().float()
            if not data.isfinite().all():
                raise ValueError('export exceeds finite F32 range')
            writer.add_tensor(name, data.numpy())
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
    finally:
        writer.close()


def export(file, out_dir, *, allow_approx=False, loaded=None):
    def build(source, report, path):
        if all(op.kind == 'add' for op in source.manifest.ops):
            _write(path, source, add_vectors(source, report))
            report.conditions.append('Use algorithm=direct, normalize=False, scale=1.')
            return
        if len(source.manifest.ops) != 1:
            raise ValueError('erase requires one orthonormal ablation op')
        op = source.manifest.ops[0]
        constant_policy(op, report)
        if (op.kind != 'ablate' or op.site != 'resid_post' or 'write' in op.tensors
                or ('ref_mean' in op.tensors and source.tensor(op.tensors['ref_mean']).count_nonzero())
                or not torch.equal(source.tensor(op.tensors['alpha']) * op.strength.default,
                                   torch.ones(len(op.layers), op.rank))):
            raise ValueError('partial ablation/affine payload checksum encoding is unspecified; '
                             'lm_steer/loreft transport is not implemented')
        path.mkdir()
        basis = source.tensor(op.tensors['basis'])
        files = []
        for j in range(op.rank):
            name = f'erase-{j}.gguf'
            _write(path / name, source, {f'direction.{layer}': basis[i, j]
                                         for i, layer in enumerate(op.layers)})
            files.append(name)
        write_json(path / 'invocation.json', dict(algorithm='erase', conflict='sequential',
                   steer_multi_vector=True, graph_mode='split', normalize=False, vectors=files))
        report.conditions.append('Use invocation.json: sequential erase, multi-vector split mode, '
                                 'normalize=False; exact apart from the consumer 1e-8 denominator epsilon.')
    report = artifact(file, out_dir, NAME, '.gguf', build, allow_approx=allow_approx)
    return measure_import(file, loaded, report, import_file)


def import_file(path, *, binding, layers=None, site=None):
    path = Path(path)
    if path.is_dir():
        invocation = json.loads((path / 'invocation.json').read_text())
        parts = [import_file(path / name, binding=binding, layers=layers, site=site)
                 for name in invocation['vectors']]
        ids = parts[0][0].ops[0].layers
        basis = torch.stack([t['op.imported.vector'] for m, t in parts], dim=1)
        op = dict(id='imported', kind='ablate', site='resid_post', layers=ids, rank=len(parts),
                  tensors=dict(basis='op.imported.basis', alpha='op.imported.alpha'))
        return imported(binding, [op], {'op.imported.basis': basis,
                        'op.imported.alpha': torch.ones(len(ids), len(parts))}, NAME)
    meta, tensors = read_gguf(path)
    declared = binding.model_dump() if hasattr(binding, 'model_dump') else binding
    if meta.get('controlvector.model_hint') != declared['model_family']:
        raise ValueError('model_hint disagrees with binding')
    info = json.loads(meta.get('controlvector.easysteer', '{}'))
    if info.get('version') != 1 or info.get('component') != 'hidden_states':
        raise ValueError('requires EasySteer v1 hidden_states direct vectors')
    return add_import(meta, tensors, binding, layers=layers, site=site, target=NAME)
