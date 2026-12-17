"""Shared GGUF transport; no foreign implementation code is used."""

import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from tenet.errors import TenetError
from tenet.format import Manifest, to_bytes


def gguf():
    try:
        import gguf
    except ImportError as exc:
        raise TenetError('Install the gguf extra', code='unavailable', exit_code=5) from exc
    return gguf


def write_gguf(path, metadata, tensors):
    path = Path(path)
    with TemporaryDirectory(dir=path.parent) as tmp:
        writer = gguf().GGUFWriter(Path(tmp) / 'export.gguf', 'controlvector')
        try:
            for key, value in metadata.items():
                if isinstance(value, bool):
                    writer.add_bool(key, value)
                elif isinstance(value, int):
                    if key == 'controlvector.layer_count':
                        writer.add_int32(key, value)
                    else:
                        writer.add_uint32(key, value)
                elif isinstance(value, float):
                    writer.add_float32(key, value)
                else:
                    writer.add_string(key, value)
            for name, tensor in tensors.items():
                data = tensor.detach().cpu().float().numpy()
                if not np.isfinite(data).all():
                    raise ValueError('export exceeds finite F32 range')
                writer.add_tensor(name, data)
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
        finally:
            writer.close()
        os.link(Path(tmp) / 'export.gguf', path)


def read_gguf(path):
    reader = gguf().GGUFReader(path)
    meta = {k: v.contents() for k, v in reader.fields.items()}
    tensors = {}
    for tensor in reader.tensors:
        if not re.fullmatch(r'direction\.(0|[1-9][0-9]*)(\.[1-9][0-9]*)?', tensor.name):
            raise ValueError(f'unsupported tensor name: {tensor.name}')
        if tensor.name in tensors or tensor.tensor_type != gguf().GGMLQuantizationType.F32:
            raise ValueError('directions must be unique F32 tensors')
        data = np.array(tensor.data, copy=True)
        if data.ndim != 1 or not np.isfinite(data).all():
            raise ValueError('directions must be finite one-dimensional tensors')
        tensors[tensor.name] = torch.from_numpy(data)
    if not tensors or len({v.numel() for v in tensors.values()}) != 1:
        raise ValueError('expected nonempty directions of equal width')
    return meta, tensors


def imported(binding, ops, tensors, target):
    manifest = Manifest.model_validate({
        'name': f'Imported {target}', 'binding': binding, 'ops': ops,
        'x-import': {'target': target, 'parity': 'not_measured', 'binding': 'caller_supplied'},
    })
    to_bytes(manifest, tensors)  # enforce dimensions, finite values and orthonormality now
    return manifest, tensors


def add_vectors(source, report):
    from tenet.export.base import policy_losses

    vectors = {}
    for op in source.manifest.ops:
        if op.kind != 'add' or op.site != 'resid_post':
            raise ValueError('add export requires add at resid_post; no mean-shift or head folding is inferred')
        policy_losses(op, report)
        if op.strength.unit == 'resid_norm_rel_live':
            raise ValueError('live residual normalization cannot be folded into constant data')
        data = source.tensor(op.tensors['vector']).float()
        if op.strength.unit == 'resid_norm_rel_static':
            norm = data.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            median = source.tensor('info.resid_norm_median')[op.layers, None]
            data = data / norm * median
        data = data * op.strength.default
        for layer, row in zip(op.layers, data):
            vectors[layer] = vectors.get(layer, torch.zeros_like(row)) + row
    return {f'direction.{layer}': row for layer, row in sorted(vectors.items())}


def add_import(meta, tensors, binding, *, layers, site, target, minimum=0):
    if site not in (None, 'resid_post'):
        raise ValueError('add import requires site resid_post')
    ids = sorted(int(k.split('.')[1]) for k in tensors if k.count('.') == 1)
    if len(ids) != len(tensors) or any(i < minimum for i in ids):
        raise ValueError('unsupported additive direction index or rank')
    if layers is not None and list(layers) != ids:
        raise ValueError('explicit layers must match the declared file convention')
    op = {'id': 'imported', 'kind': 'add', 'site': 'resid_post', 'layers': ids,
          'strength': {'unit': 'abs'}, 'tensors': {'vector': 'op.imported.vector'}}
    manifest, values = imported(binding, [op], {'op.imported.vector': torch.stack([
        tensors[f'direction.{i}'] for i in ids])}, target)
    manifest.model_extra['x-import']['layer_convention'] = 'zero_based_block_applier'
    return manifest, values
