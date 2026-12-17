"""GLP transport."""

import warnings

import torch

from tenet.export.base import convert, policy_losses

from .gguf_common import add_import, add_vectors, imported, read_gguf

NAME = 'glp'
HOOKS = {'resid_post': 'residual_stream_post_layer', 'mlp_out': 'ffn_out_pre_residual',
         'attn_out': 'attn_out_pre_residual'}


def export(file, out_dir, *, allow_approx=False):
    return convert(file, out_dir, NAME, _build, allow_approx=allow_approx)


def _build(source, report):
    ops = source.manifest.ops
    if all(op.kind == 'add' for op in ops):
        tensors = add_vectors(source, report)
        mode, version, rank, site = 'add', 1, 1, 'resid_post'
        meta = {}
    else:
        if len(ops) != 1 or ops[0].kind != 'ablate':
            raise ValueError('GLP project requires one ablate op; mixed or composed projections are unsupported')
        op = ops[0]
        if op.site not in HOOKS or 'write' in op.tensors:
            raise ValueError('GLP requires a supported hook and identical read/write basis')
        if 'ref_mean' in op.tensors and source.tensor(op.tensors['ref_mean']).count_nonzero():
            raise ValueError('GLP project requires zero reference mean')
        policy_losses(op, report)
        alpha = source.tensor(op.tensors['alpha']).double() * op.strength.default
        # The best rank-one matrix in Frobenius norm gives separable layer/direction scales.
        u, s, vh = torch.linalg.svd(alpha, full_matrices=False)
        left, right = u[:, 0] * s[0], vh[0]
        factored = left[:, None] * right[None, :]
        tolerance = alpha.abs().max() * torch.finfo(torch.float32).eps * 4
        if (alpha.float() - factored.float()).abs().max() > tolerance:
            report.dropped_features.append(f'{op.id}: nonseparable alpha table (best rank-one approximation)')
        basis = source.tensor(op.tensors['basis'])
        tensors = {f'direction.{layer}' + (f'.{j}' if j else ''): basis[i, j]
                   for i, layer in enumerate(op.layers) for j in range(op.rank)}
        mode, version, rank, site = 'project', 2, op.rank, op.site
        # Fix the SVD sign ambiguity and keep both scale tables within [-1, 1].
        if right.sum() < 0:
            left, right = -left, -right
        magnitude = left.abs().max() * right.abs().max()
        left = left / left.abs().max() if left.count_nonzero() else left
        right = right / right.abs().max()
        meta = {'glp.alpha_default': float(magnitude),
                'glp.dir_scales': ','.join(format(float(x), '.17g') for x in right),
                'glp.layer_scales': ','.join(f'{layer}:{float(x):.17g}' for layer, x in zip(op.layers, left))}
        if rank == 1 and torch.equal(alpha, alpha[0, 0].expand_as(alpha)):
            version, meta = 1, {'glp.alpha_default': float(alpha[0, 0])}
        if rank > 1:
            report.conditions.append('Requires a rank-k GLP reader; rank-one serving lanes must refuse this file.')
        report.conditions.append('Do not merge a project file with any other control vector.')
    if 'direction.0' in tensors:
        raise ValueError('GLP layer 0 requires an unspecified producer gate; export is refused')
    if mode == 'project':
        meta['glp.orthonormal'] = True
    binding = source.manifest.binding
    organization, separator, name = binding.source.hf_repo.rpartition('/')
    if separator:
        meta['general.base_model.0.organization'] = organization
    meta.update({'glp.mode': mode, 'glp.spec_version': version, 'glp.rank': rank,
                 'glp.hook_point': HOOKS[site],
                 'general.base_model.count': 1, 'general.base_model.0.name': name,
                 'general.base_model.0.version': binding.source.revision})
    return meta, tensors


def _scales(meta, ids, rank, version):
    if version == 1 and any(k in meta for k in ('glp.dir_scales', 'glp.layer_scales')):
        raise ValueError('GLP scaling tables require spec_version 2 or later')
    dirs = [float(v) for v in meta.get('glp.dir_scales', ','.join(['1'] * rank)).split(',')]
    if len(dirs) != rank:
        raise ValueError('GLP direction scale count disagrees with rank')
    layers = {}
    if 'glp.layer_scales' in meta:
        for pair in meta['glp.layer_scales'].split(','):
            layer, scale = pair.split(':')
            layer = int(layer)
            if layer in layers or layer not in ids:
                raise ValueError('invalid or duplicate GLP layer scale')
            layers[layer] = float(scale)
        if set(layers) != set(ids):
            raise ValueError('partial GLP layer scale tables are unspecified')
    if 'glp.alpha_default' not in meta:
        raise ValueError('project alpha_default is required; no default is inferred')
    result = torch.tensor([[float(meta['glp.alpha_default']) * layers.get(i, 1.0) * d for d in dirs]
                         for i in ids], dtype=torch.float32)
    if not result.isfinite().all():
        raise ValueError('GLP alpha contains NaN or infinite values')
    return result


def import_file(path, *, binding, layers=None, site=None):
    meta, tensors = read_gguf(path)
    mode, version = meta.get('glp.mode', 'add'), meta.get('glp.spec_version')
    if mode not in ('project', 'add'):
        raise ValueError('unknown GLP mode')
    if version not in (1, 2, 3):
        raise ValueError('unknown GLP spec_version')
    hook = meta.get('glp.hook_point')
    if hook == 'hc_fold_pre_engram':
        raise ValueError('GLP hc_fold cannot be represented by Tenet format 0.1; stack arming is unspecified')
    inverse = {v: k for k, v in HOOKS.items()}
    if hook not in inverse or site not in (None, inverse[hook]):
        raise ValueError('GLP hook mismatch or unsupported hook')
    site = inverse[hook]
    if meta.get('glp.derived_at', hook) != hook:
        warnings.warn('GLP capture and apply hooks differ.', stacklevel=2)
    ids = sorted({int(k.split('.')[1]) for k in tensors})
    if 0 in ids and site != 'resid_post':
        raise ValueError('GLP direction.0 requires residual_stream_post_layer')
    if layers is not None and list(layers) != ids:
        raise ValueError('explicit layers disagree with GLP layer indices')
    if 'glp.layer_ids_zero_based' in meta:
        raise ValueError('glp.layer_ids_zero_based encoding is unspecified; cannot verify cross-check')
    source = binding.model_dump() if hasattr(binding, 'model_dump') else binding
    name = meta.get('general.base_model.0.name')
    organization = meta.get('general.base_model.0.organization')
    if name is not None and organization is not None:
        if f'{organization}/{name}' != source['source']['hf_repo']:
            raise ValueError('GLP base provenance disagrees with supplied binding')
    for key, expected in [('general.base_model.0.version', source['source']['revision'])]:
        if key in meta and meta[key] != expected:
            raise ValueError('GLP base provenance disagrees with supplied binding')
    rank = meta.get('glp.rank', 1)
    if type(rank) is not int or rank < 1 or (version == 1 and rank != 1):
        raise ValueError('invalid GLP rank/version')
    if mode == 'add':
        if any(k in meta for k in ('glp.dir_scales', 'glp.layer_scales')) or meta.get('glp.alpha_default', 1.0) != 1.0:
            raise ValueError('GLP add alpha keys are unspecified; cannot infer their effect')
        if rank != 1:
            raise ValueError('rank-k additive GLP is unspecified')
        return add_import(meta, tensors, binding, layers=layers, site=site, target=NAME)
    if rank > 1 and meta.get('glp.orthonormal') is not True:
        raise ValueError('rank-k GLP requires orthonormal=true')
    names = [f'direction.{i}' + (f'.{j}' if j else '') for i in ids for j in range(rank)]
    if set(names) != set(tensors):
        raise ValueError('GLP rank and direction tensors disagree')
    basis = torch.stack([tensors[k] for k in names]).reshape(len(ids), rank, -1)
    op = {'id': 'imported', 'kind': 'ablate', 'site': site, 'layers': ids, 'rank': rank,
          'tensors': {'basis': 'op.imported.basis', 'alpha': 'op.imported.alpha'}}
    return imported(binding, [op], {'op.imported.basis': basis,
                                  'op.imported.alpha': _scales(meta, ids, rank, version)}, NAME)
