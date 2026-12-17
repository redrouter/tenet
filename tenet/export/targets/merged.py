"""Secondary weight-edited checkpoint export using the dense writer identity."""

from os import PathLike
from pathlib import Path

from torch import nn

from tenet.export.parity import artifact, measure

from .lora import edited_weights, writer_factors

NAME = 'merged'
CLI_IMPORT = False


def export(file, out_dir, *, loaded=None, allow_approx=False):
    def build(source, report, path):
        factors = writer_factors(source, loaded, report)
        for name, offset in factors.biases.items():
            if offset.count_nonzero() and loaded.model.get_submodule(name).bias is None:
                raise ValueError(f'{name}: saved architecture has no writer bias for this constant offset')
        if (loaded.model.config.tie_word_embeddings and any(
                isinstance(loaded.model.get_submodule(name), nn.Embedding)
                for name in factors)):
            raise ValueError('cannot merge embedding edit with tie_word_embeddings; use unmerged LoRA')
        with edited_weights(loaded, factors):
            loaded.model.save_pretrained(path, safe_serialization=True)
        loaded.tokenizer.save_pretrained(path)
        measure(source, loaded, report, exported_model=loaded.model,
                export_context=lambda: edited_weights(loaded, factors))
        (path / 'README.md').write_text(
            '# Weight-edited Tenet checkpoint\n\n'
            'This secondary export edits base weights using the steering file math.\n\n'
            f'Source behavior: `{source.digests.behavior_digest}`.\n\n'
            f'Source file: `{Path(file).name if isinstance(file, (str, PathLike)) else "in-memory SteeringFile"}`.\n\n'
            f'Base: `{source.manifest.binding.source.hf_repo}` at '
            f'`{source.manifest.binding.source.revision}`.\n')
    return artifact(file, out_dir, NAME, '', build)


def import_file(path, *, binding, layers=None, site=None):
    raise ValueError('merged weights cannot uniquely recover an activation edit; import the source Tenet file')
