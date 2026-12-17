"""llama.cpp additive control vectors, indexed by the applier's block index."""

import warnings

from tenet.export.base import convert

from .gguf_common import add_import, add_vectors, read_gguf

NAME = 'llamacpp'
CONVENTION = 'zero_based_block_applier'


def export(file, out_dir, *, allow_approx=False):
    return convert(file, out_dir, NAME, _build, allow_approx=allow_approx)


def _build(source, report):
    tensors = add_vectors(source, report)
    if 'direction.0' in tensors:
        raise ValueError('llama.cpp cannot apply block 0')
    return {'controlvector.model_hint': source.manifest.binding.model_family,
            'controlvector.layer_count': len(tensors), 'tenet.layer_convention': CONVENTION}, tensors


def import_file(path, *, binding, layers=None, site=None, convention=CONVENTION):
    if convention not in (CONVENTION, 'generator'):
        raise ValueError(f'layer convention must be {CONVENTION} or generator')
    meta, tensors = read_gguf(path)
    if meta.get('glp.mode', 'add') != 'add':
        raise ValueError('a GLP project file cannot be imported as an additive control vector')
    if meta.get('tenet.layer_convention', CONVENTION) != CONVENTION:
        raise ValueError('file layer convention disagrees with applier convention')
    if convention == 'generator':
        warnings.warn('Generator indices may differ by one; importing with the applier convention.', stacklevel=2)
    manifest, values = add_import(meta, tensors, binding, layers=layers, site=site, target=NAME, minimum=1)
    if convention == 'generator':
        manifest.model_extra['x-import']['producer_convention'] = 'generator_il_plus_1'
    return manifest, values
