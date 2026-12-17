"""Offline CPU weight/activation equivalence; every example is benign."""

import sys
from pathlib import Path

import pytest
import torch

from tenet.engine.steer import compile_stack, steering
from tenet.export.base import ExportReport
from tenet.export.parity import merged_steering
from tenet.export.targets import lora
from tenet.format import read_file
from tenet.format.binding import binding_from_snapshot
from tenet.format.build import (
    FileBuilder,
    additive,
    affine,
    attention_head,
    clamp,
    conditional_gate,
    learned_low_rank,
    subspace_projection,
    writer_delta,
)
from tenet.testing import tiny_loaded

# The existing Ministral fixture uses the pinned family's config and template.
sys.path.insert(0, str(Path(__file__).parents[1] / 'engine'))
from ministral_helpers import tiny_loaded as tiny_ministral  # noqa: E402


@pytest.fixture(params=['qwen3', 'qwen3_5', 'mistral3'])
def loaded(request, tmp_path, monkeypatch):
    monkeypatch.setenv('XDG_CACHE_HOME', str(tmp_path / 'cache'))
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    model = tiny_ministral() if request.param == 'mistral3' else tiny_loaded(request.param)
    path = tmp_path / 'base'
    model.model.save_pretrained(path)
    model.tokenizer.save_pretrained(path)
    model.model.config._name_or_path = str(path)
    yield model
    torch.set_num_threads(threads)


def make_file(loaded, tmp_path, kind, site='mlp_out', layer=1):
    binding = binding_from_snapshot(loaded.model.config._name_or_path)
    from tenet.extract.pipeline import _binding
    builder = FileBuilder('benign', _binding(None, binding))
    gen = torch.Generator().manual_seed(12)
    u = torch.linalg.qr(torch.randn(64, 2, generator=gen))[0].T[None]
    kw = dict(site=site, strength={'default': 1.0, 'min': 0.0, 'max': 1.0})
    if kind == 'writer_delta':
        from tenet.engine.steer import dense_writer
        writer = dense_writer(loaded, site, layer)
        read = torch.randn(1, 2, writer.in_features, generator=gen) * .02
        operation = writer_delta('test', [layer], read, u, torch.ones(1, 64) * .01, **kw)
    elif kind == 'add':
        operation = additive('test', [layer], torch.ones(1, 64) * .01, unit='abs', **kw)
    elif kind in ('ablate', 'rank2', 'write'):
        operation = subspace_projection('test', [layer], u[:, :1] if kind == 'ablate' else u,
                                        **({'write': u * .7} if kind == 'write' else {}), **kw)
    elif kind in ('affine', 'learned'):
        build = affine if kind == 'affine' else learned_low_rank
        operation = build('test', [layer], u, u * .7, torch.ones(1, 2) * .02, **kw)
    elif kind in ('clamp', 'nonlinear'):
        operation = clamp('test', [layer], u, torch.zeros(1, 2),
                          torch.ones(1, 2) if kind == 'nonlinear' else torch.zeros(1, 2), **kw)
    elif kind == 'head_add':
        operation = attention_head('test', [layer], torch.ones(1, 4, 16) * .01,
                                   torch.tensor([[1, 0, 1, 0]], dtype=torch.uint8))
    elif kind == 'gate':
        operation = conditional_gate(subspace_projection('test', [layer], u, **kw), 'gate',
                                     torch.ones(64), site='resid_pre', layer=0)
    builder.add(operation)
    path = tmp_path / 'test.tenet.safetensors'
    builder.save(path)
    return read_file(path)


@pytest.mark.parametrize('kind', ['add', 'ablate', 'rank2', 'write', 'affine', 'learned', 'clamp', 'head_add', 'writer_delta'])
@pytest.mark.parametrize('site', ['mlp_out', 'attn_out'])
@pytest.mark.parametrize('layer', [0, 1])
def test_every_linear_kind_matches_weight_merge(loaded, tmp_path, kind, site, layer):
    if kind == 'head_add' and layer == 0 and loaded.spec.family == 'qwen3_5':
        pytest.skip('DeltaNet has no softmax attention-head site')
    file = make_file(loaded, tmp_path, kind, site, layer)
    ids = torch.tensor([[10, 11, 12, 13], [21, 22, 23, 24]])
    originals = {n: p for n, p in loaded.model.named_parameters()}
    with torch.no_grad(), steering(loaded, compile_stack(loaded, [file])):
        expected = loaded.model(input_ids=ids, use_cache=False).logits
    with torch.no_grad(), merged_steering(loaded, file):
        actual = loaded.model(input_ids=ids, use_cache=False).logits
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
    # Independent closed-form weight edit: no runtime kernels or identity probes.
    from tenet.engine.steer import dense_writer
    writer = (loaded.adapter.head_projection(loaded.blocks[layer]) if kind == 'head_add'
              else dense_writer(loaded, site, layer))
    op = file.manifest.ops[0]
    t = {key: file.tensor(name)[0] for key, name in op.tensors.items()}
    w = writer.weight.detach().clone()
    b = writer.bias
    bias = torch.zeros(w.shape[0]) if b is None else b.detach().clone()
    transform = torch.eye(w.shape[0])
    offset = torch.zeros(w.shape[0])
    if kind == 'writer_delta':
        w = w + t['write'].T @ t['read']
        bias += t['bias']
    elif kind == 'head_add':
        bias += w @ (t['vector'] * t['head_mask'][:, None]).flatten()
    elif kind == 'add':
        offset = t['vector']
    elif kind in ('ablate', 'rank2', 'write', 'clamp'):
        basis = t['basis']
        write = t.get('write', basis)
        alpha = t.get('alpha', torch.ones(basis.shape[0]))
        transform -= write.T @ (alpha[:, None] * basis)
    else:
        basis = t['basis']
        transform += basis.T @ (t['A'] - basis)
        offset = basis.T @ t['c']
    weight_before = writer.weight
    try:
        writer.weight = torch.nn.Parameter(transform @ w)
        writer.bias = torch.nn.Parameter(transform @ bias + offset)
        with torch.no_grad():
            independent = loaded.model(input_ids=ids, use_cache=False).logits
    finally:
        writer.weight, writer.bias = weight_before, b
    torch.testing.assert_close(independent, expected, atol=2e-5, rtol=2e-5)
    assert all(p is dict(loaded.model.named_parameters())[n] for n, p in originals.items())
    if kind in ('ablate', 'rank2', 'writer_delta'):
        factors = lora.writer_factors(file, loaded, ExportReport(file.digests.behavior_digest, 'lora'))
        with torch.no_grad(), lora.edited_weights(loaded, factors):
            exported = loaded.model(input_ids=ids, use_cache=False).logits
        torch.testing.assert_close(exported, expected, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize('kind,reason', [('nonlinear', 'nonlinear clamp'), ('gate', 'gates cannot')])
def test_unmergeable_operations_refuse_precisely(loaded, tmp_path, kind, reason):
    file = make_file(loaded, tmp_path, kind)
    with pytest.raises(ValueError, match=reason), merged_steering(loaded, file):
        pytest.fail('unmergeable edit accepted')


def test_writer_delta_checks_input_width_and_restores_on_error(loaded, tmp_path):
    from tenet.engine.steer import SteerError
    from tenet.format import write_file

    file = make_file(loaded, tmp_path, 'writer_delta')
    from tenet.format.audit import audit_file
    from tenet.format.fingerprint import build_fingerprint
    assert audit_file(file).data['ops'][0]['activation_dependent']
    fingerprint = build_fingerprint(loaded, file, probes=1)
    assert fingerprint['fp.coords.test'].shape == (1, 1, 2)
    manifest = file.manifest.to_json_obj()
    values = {n: file.tensor(n) for n in file.raw}
    manifest['ops'][0]['input_dim'] += 1
    read = manifest['ops'][0]['tensors']['read']
    values[read] = torch.cat((values[read], values[read][..., :1]), -1)
    path = tmp_path / 'wrong-width.tenet.safetensors'
    write_file(path, manifest, values)
    with pytest.raises(SteerError, match='writer dimensions'):
        compile_stack(loaded, [path])
    before = loaded.blocks[1].mlp.down_proj.weight
    with pytest.raises(RuntimeError, match='benign failure'), merged_steering(loaded, file):
        raise RuntimeError('benign failure')
    assert loaded.blocks[1].mlp.down_proj.weight is before


def test_head_add_then_writer_delta_and_affine_merge(loaded, tmp_path):
    reference = make_file(loaded, tmp_path, 'writer_delta')
    builder = FileBuilder('composition', reference.manifest.binding)
    builder.add(attention_head('heads', [1], torch.ones(1, 4, 16) * .1,
                               torch.ones(1, 4, dtype=torch.uint8)))
    builder.add(writer_delta('delta', [1], torch.ones(1, 1, 64) * .02,
                             torch.ones(1, 1, 64), torch.zeros(1, 64), site='attn_out'))
    builder.add(affine('scale', [1], torch.eye(64)[None], torch.eye(64)[None] * .8,
                       torch.zeros(1, 64), site='attn_out'))
    file = tmp_path / 'composition.tenet.safetensors'
    builder.save(file)
    ids = torch.tensor([[10, 11, 12]])
    with torch.no_grad(), steering(loaded, compile_stack(loaded, [file])):
        expected = loaded.model(input_ids=ids, use_cache=False).logits
    with torch.no_grad(), merged_steering(loaded, file):
        actual = loaded.model(input_ids=ids, use_cache=False).logits
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize('target', ['lora', 'merged'])
@pytest.mark.parametrize('offset', [False, True])
def test_saved_writer_delta_matches_closed_form(tmp_path, monkeypatch, target, offset):
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    from tenet.export.base import ExportError
    from tenet.export.targets import merged
    from tenet.format import write_file

    monkeypatch.setenv('XDG_CACHE_HOME', str(tmp_path / 'cache'))
    loaded = tiny_loaded()
    root = tmp_path / 'base'
    loaded.model.save_pretrained(root)
    loaded.tokenizer.save_pretrained(root)
    loaded.model.config._name_or_path = str(root)
    source = make_file(loaded, tmp_path, 'writer_delta')
    manifest = source.manifest.to_json_obj()
    manifest['ops'][0]['strength']['default'] = .6
    tensors = {k: source.tensor(k) for k in source.raw}
    if not offset:
        tensors['op.test.bias'].zero_()
    path = tmp_path / 'source.tenet.safetensors'
    write_file(path, manifest, tensors)
    source = read_file(path)
    from tenet.format.fingerprint import build_fingerprint
    tensors.update(build_fingerprint(loaded, source, probes=1))
    write_file(path, manifest, tensors)
    source = read_file(path)
    before = {n: p for n, p in loaded.model.named_parameters()}
    if target == 'merged' and offset:
        with pytest.raises(ExportError, match='no writer bias'):
            merged.export(source, tmp_path / 'export', loaded=loaded)
        return
    report = (lora if target == 'lora' else merged).export(source, tmp_path / 'export', loaded=loaded)
    model = (PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(root), report.output)
             if target == 'lora' else AutoModelForCausalLM.from_pretrained(report.output))
    assert report.exactness != 'approximate'
    assert report.parity['max_logit_difference'] < 2e-5
    ids = torch.tensor([[10, 11, 12]])
    with torch.no_grad():
        actual = model(input_ids=ids, use_cache=False).logits
        writer = loaded.blocks[1].mlp.down_proj
        writer.weight.add_(.6 * tensors['op.test.write'][0].T @ tensors['op.test.read'][0])
        writer.bias = torch.nn.Parameter(.6 * tensors['op.test.bias'][0])
        expected = loaded.model(input_ids=ids, use_cache=False).logits
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
    assert before['model.layers.1.mlp.down_proj.weight'] is writer.weight
