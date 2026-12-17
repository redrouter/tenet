"""Rank-k PEFT adapters for dense writer-site ablation, without foreign code."""

from contextlib import contextmanager

import torch
from safetensors.torch import save_file
from torch import nn

from tenet.engine.steer import compile_stack, dense_writer
from tenet.export.parity import artifact, constant_policy, measure

NAME = 'lora'
CLI_IMPORT = False


class WriterFactors(dict):
    """Low-rank weight factors plus optional constant writer offsets."""

    def __init__(self):
        super().__init__()
        self.biases = {}


def writer_factors(source, loaded, report):
    if loaded is None:
        raise ValueError('LoRA/merged export requires a loaded, bound base model via loaded=')
    if any(m._forward_hooks or m._forward_pre_hooks for m in loaded.model.modules()):
        raise ValueError('remove active model hooks before weight export')
    if getattr(loaded.model, 'is_quantized', False):
        raise ValueError('quantized writers are unsupported; load the reference bf16 weights')
    compile_stack(loaded, [source])  # verify binding and engine applicability before editing weights
    names = {id(module): name for name, module in loaded.model.named_modules()}
    factors, edits = WriterFactors(), []
    ops = source.manifest.ops
    residual = any(op.site in ('resid_pre', 'resid_post') for op in ops)
    if residual:
        covered, basis = set(), None
        for op in ops:
            constant_policy(op, report)
            if op.kind != 'ablate' or op.site not in ('resid_pre', 'resid_post', 'attn_out'):
                raise ValueError('full coverage requires only residual ablation')
            for i, layer in enumerate(op.layers):
                u = source.tensor(op.tensors['basis'])[i].float()
                if (('write' in op.tensors or 'ref_mean' in op.tensors)
                        or not torch.equal(source.tensor(op.tensors['alpha'])[i] * op.strength.default,
                                           torch.ones(op.rank))
                        or (basis is not None and not torch.equal(basis, u))):
                    raise ValueError('full coverage requires one identical subspace, alpha=1 and zero mean')
                basis = u
                key = (op.site, layer)
                if key in covered:
                    raise ValueError('duplicate residual coverage')
                covered.add(key)
        last = max(layer for site, layer in covered)
        expected = {('resid_pre', 0)} | {(site, i) for i in range(last + 1)
                                               for site in ('resid_post', 'attn_out')}
        if covered != expected:
            raise ValueError('full coverage requires embedding, attn_out and resid_post at every block; '
                             'block-output-only projection changes the MLP input after weight editing')
        edits.append((loaded.adapter.embedding(loaded.model), basis, torch.ones(len(basis))))
        for block in loaded.blocks[:last + 1]:
            for writer in (getattr(loaded.adapter.attn(block), 'o_proj', None),
                           getattr(loaded.adapter.mlp(block), 'down_proj', None)):
                edits.append((writer, basis, torch.ones(len(basis))))
        report.conditions.append('Keep embedding LoRA unmerged when embeddings are tied; '
                                 'merging would also edit the LM head.')
    else:
        for op in ops:
            constant_policy(op, report)
            if op.kind == 'writer_delta':
                for index, layer in enumerate(op.layers):
                    writer = dense_writer(loaded, op.site, layer)
                    name = names[id(writer)]
                    if name in factors:
                        raise ValueError('multiple edits on one writer require composition before export')
                    if writer.weight.dtype not in (torch.bfloat16, torch.float32):
                        raise ValueError('requires a dense bf16 or fp32 writer')
                    factors[name] = (source.tensor(op.tensors['read'])[index].float().cpu().contiguous(),
                                     (source.tensor(op.tensors['write'])[index].float().T *
                                      op.strength.default).cpu().contiguous())
                    factors.biases[name] = (source.tensor(op.tensors['bias'])[index].float() *
                                            op.strength.default).cpu()
                continue
            if op.kind != 'ablate' or op.site not in ('attn_out', 'mlp_out'):
                raise ValueError('requires ablate or writer_delta at a dense writer site or full residual coverage')
            if 'write' in op.tensors or ('ref_mean' in op.tensors
                                        and source.tensor(op.tensors['ref_mean']).count_nonzero()):
                raise ValueError('requires identical read/write basis and zero reference mean')
            for index, layer in enumerate(op.layers):
                writer = dense_writer(loaded, op.site, layer)
                edits.append((writer, source.tensor(op.tensors['basis'])[index],
                              source.tensor(op.tensors['alpha'])[index] * op.strength.default))
    for writer, basis, alpha in edits:
        if (not isinstance(writer, (nn.Linear, nn.Embedding))
                or writer.weight.dtype not in (torch.bfloat16, torch.float32)):
            raise ValueError('requires a dense bf16 or fp32 writer/embedding')
        if getattr(writer, 'bias', None) is not None:
            raise ValueError('writer bias projection is not supported by this PEFT export')
        name = names[id(writer)]
        if name in factors:
            raise ValueError('multiple edits on one writer require composition before export')
        basis, alpha = basis.to(writer.weight.device).float(), alpha.to(writer.weight.device).float()
        weight = writer.weight.detach().float()
        a = basis @ (weight.T if isinstance(writer, nn.Embedding) else weight)
        b = -basis.T * alpha
        factors[name] = (a.cpu().contiguous(), b.cpu().contiguous())
    report.conditions += ['Dense writer algebra is exact against the loaded weights; '
                          'rounding and kernel differences require measured logit parity.',
                          'The tied LM head is kept unchanged.']
    return factors


def export(file, out_dir, *, loaded=None, allow_approx=False):
    def build(source, report, path):
        from peft import LoraConfig
        factors = writer_factors(source, loaded, report)
        path.mkdir()
        has_bias = any(b.count_nonzero() for b in factors.biases.values())
        if has_bias and any(isinstance(loaded.model.get_submodule(name), nn.Embedding) for name in factors):
            raise ValueError('PEFT cannot combine embedding adapters with writer offsets')
        ranks = {name: a.shape[0] for name, (a, b) in factors.items()}
        config = LoraConfig(r=max(ranks.values()), lora_alpha=max(ranks.values()),
                            target_modules=list(factors), rank_pattern=ranks, alpha_pattern=ranks,
                            bias='none', lora_bias=has_bias, lora_dropout=0., task_type='CAUSAL_LM', inference_mode=True)
        config.base_model_name_or_path = source.manifest.binding.source.hf_repo
        config.revision = source.manifest.binding.source.revision
        config.save_pretrained(path)
        tensors = {f'base_model.model.{name}.' +
                   (f'lora_embedding_{role}' if isinstance(loaded.model.get_submodule(name), nn.Embedding)
                    else f'lora_{role}.weight'): tensor
                   for name, (a, b) in factors.items() for role, tensor in [('A', a), ('B', b)]}
        if has_bias:
            tensors.update({f'base_model.model.{name}.lora_B.bias':
                            factors.biases.get(name, torch.zeros(b.shape[0]))
                            for name, (a, b) in factors.items()})
        save_file(tensors, str(path / 'adapter_model.safetensors'))
        measure(source, loaded, report, exported_model=loaded.model,
                export_context=lambda: edited_weights(loaded, factors))
    return artifact(file, out_dir, NAME, '', build)


def import_file(path, *, binding, layers=None, site=None):
    raise ValueError('lora weights cannot uniquely recover an activation edit; import the source Tenet file')


@contextmanager
@torch.no_grad()
def edited_weights(loaded, factors):
    """Use one model; restore original parameter objects and bits even after a failure."""
    originals = []
    try:
        for name, (a, b) in factors.items():
            module = loaded.model.get_submodule(name)
            old = module.weight
            delta = (b @ a).to(old.device)
            if isinstance(module, nn.Embedding):
                delta = delta.T
            value = (old.detach().float() + delta).to(old.dtype)
            if not value.isfinite().all():
                raise ValueError('merged writer exceeds finite weight range')
            old_bias = getattr(module, 'bias', None)
            originals.append((module, old, old_bias))
            offset = getattr(factors, 'biases', {}).get(name)
            if offset is not None and offset.count_nonzero():
                bias = torch.zeros(old.shape[0], device=old.device) if old_bias is None else old_bias.detach().float()
                module.bias = nn.Parameter((bias + offset.to(old.device)).to(old.dtype),
                                           requires_grad=False)
            module.weight = nn.Parameter(value, requires_grad=old.requires_grad)
        yield
    finally:
        for module, old, old_bias in originals:
            module.weight = old
            if not isinstance(module, nn.Embedding):
                module.bias = old_bias
