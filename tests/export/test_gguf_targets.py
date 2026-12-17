"""Offline conversions with benign synthetic vectors and placeholder base identity."""

import copy
import json
from pathlib import Path

import pytest
import torch

from tenet.cli.main import main
from tenet.errors import TenetError
from tenet.export.base import ExportError, targets
from tenet.export.targets import glp, llamacpp
from tenet.export.targets.gguf_common import write_gguf
from tenet.format import read_file, write_file

pytest.importorskip('gguf')
from gguf import GGUFReader  # noqa: E402


@pytest.fixture
def binding():
    # Deliberate test-only placeholders, not recorded model hashes or revisions.
    return {'architecture': 'Synthetic', 'model_family': 'synthetic',
            'source': {'hf_repo': 'test/benign', 'revision': 'test-placeholder'},
            'weights_digest': 'sha256:' + '0' * 64, 'tokenizer_digest': 'sha256:' + '0' * 64,
            'dims': {'n_layers': 4, 'd_model': 3, 'n_heads': 1, 'n_kv_heads': 1, 'head_dim': 3}}


def source(tmp_path, binding, *, kind='add', rank=1, alpha=None, layers=None, **changes):
    layers = [1, 2] if layers is None else layers
    op = {'id': 'benign', 'kind': kind, 'site': 'resid_post', 'layers': layers,
          'strength': {'unit': 'abs' if kind == 'add' else 'alpha', 'default': 2.0}}
    if kind == 'add':
        tensors = {'vector': torch.tensor([[1., 2., 3.]]).repeat(len(layers), 1)}
    else:
        op['rank'] = rank
        tensors = {'basis': torch.eye(3)[:rank].repeat(len(layers), 1, 1),
                   'alpha': torch.ones(len(layers), rank) if alpha is None else alpha}
    op.update(changes)
    op['tensors'] = {k: f'op.benign.{k}' for k in tensors}
    manifest = {'name': 'benign fixture', 'binding': binding, 'ops': [op]}
    path = tmp_path / 'source.tenet.safetensors'
    write_file(path, manifest, {op['tensors'][k]: v for k, v in tensors.items()})
    return read_file(path)


def check_report(report, output):
    assert report.behavior_digest.startswith('sha256:')
    assert report.parity == {'status': 'not_measured', 'max_logit_difference': None, 'kl': None}
    assert json.loads(next(output.glob('*.export.json')).read_text())['exactness'] == report.exactness


@pytest.mark.parametrize('target', [llamacpp, glp])
def test_add_round_trip(tmp_path, binding, target):
    file = source(tmp_path, binding)
    output = tmp_path / 'out'
    report = target.export(file, output)
    check_report(report, output)
    assert report.behavior_digest == file.digests.behavior_digest
    assert report.exactness == 'exact_if'
    assert not report.dropped_features
    reader = GGUFReader(report.output)
    assert [t.name for t in reader.tensors] == ['direction.1', 'direction.2']
    manifest, tensors = target.import_file(report.output, binding=binding)
    assert manifest.ops[0].layers == [1, 2]  # no generator-style +1 offset
    assert manifest.ops[0].strength.unit == 'abs'
    torch.testing.assert_close(tensors['op.imported.vector'], file.tensor('op.benign.vector') * 2)
    write_file(tmp_path / 'roundtrip.tenet.safetensors', manifest, tensors)
    with pytest.raises(TenetError, match='destination already exists'):
        target.export(file, output)


@pytest.mark.parametrize('site', ['resid_post', 'mlp_out', 'attn_out'])
@pytest.mark.parametrize('rank', [1, 2])
def test_project_round_trip(tmp_path, binding, site, rank):
    alpha = torch.tensor([[1., 2.], [3., 6.]])[:, :rank]
    file = source(tmp_path, binding, kind='ablate', rank=rank, alpha=alpha, site=site)
    report = glp.export(file, tmp_path / 'out')
    check_report(report, tmp_path / 'out')
    assert report.exactness == 'exact_if'
    manifest, tensors = glp.import_file(report.output, binding=binding)
    assert manifest.ops[0].site == site
    assert manifest.ops[0].rank == rank
    torch.testing.assert_close(tensors['op.imported.basis'], file.tensor('op.benign.basis'))
    torch.testing.assert_close(tensors['op.imported.alpha'], alpha * 2)
    h = torch.tensor([.1, .2, .3])
    basis = tensors['op.imported.basis']
    expected = h - torch.einsum('lk,lkd->ld', alpha * 2 * (basis @ h), basis)
    actual = h - torch.einsum('lk,lkd->ld', tensors['op.imported.alpha'] * (basis @ h), basis)
    torch.testing.assert_close(actual, expected)
    if rank > 1:
        assert any('rank-one serving' in c for c in report.conditions)


def test_nonfactorable_alpha(tmp_path, binding):
    alpha = torch.tensor([[1., 2.], [3., 5.]])
    file = source(tmp_path, binding, kind='ablate', rank=2, alpha=alpha)
    with pytest.raises(ExportError, match='allow_approx') as exc:
        glp.export(file, tmp_path / 'refused')
    assert exc.value.report.exactness == 'refused'
    assert not list((tmp_path / 'refused').glob('*.gguf'))
    report = glp.export(file, tmp_path / 'allowed', allow_approx=True)
    assert report.exactness == 'approximate'
    _, tensors = glp.import_file(report.output, binding=binding)
    u, s, vh = torch.linalg.svd(alpha * 2, full_matrices=False)
    torch.testing.assert_close(tensors['op.imported.alpha'], s[0] * u[:, :1] @ vh[:1])


@pytest.mark.parametrize('changes,feature', [
    ({'apply': {'positions': 'sampled'}}, 'positions'),
    ({'apply': {'phases': ['prompt']}}, 'phases'),
    ({'schedule': {'type': 'exp_decay', 'half_life': 4.}}, 'schedule'),
])
@pytest.mark.parametrize('target', [glp, llamacpp])
def test_policy_drops_are_opt_in(tmp_path, binding, target, changes, feature):
    file = source(tmp_path, binding, **changes)
    with pytest.raises(ExportError) as exc:
        target.export(file, tmp_path / 'refused')
    assert exc.value.report.exactness == 'refused'
    assert f'benign: {feature}' in exc.value.report.dropped_features
    report = target.export(file, tmp_path / 'allowed', allow_approx=True)
    assert report.exactness == 'approximate'


@pytest.mark.parametrize('target', [glp, llamacpp])
@pytest.mark.parametrize('changes,message', [
    ({'layers': [0]}, 'block 0|producer gate'),
    ({'site': 'mlp_out'}, 'resid_post'),
    ({'strength': {'unit': 'resid_norm_rel_live'}}, 'live residual'),
])
def test_add_refusals(tmp_path, binding, target, changes, message):
    file = source(tmp_path, binding, **changes)
    with pytest.raises(ExportError, match=message):
        target.export(file, tmp_path / 'out', allow_approx=True)


def test_llamacpp_projection_is_never_silently_additive(tmp_path, binding):
    file = source(tmp_path, binding, kind='ablate')
    with pytest.raises(ExportError, match='no mean-shift'):
        llamacpp.export(file, tmp_path / 'out', allow_approx=True)


def test_glp_v1_v3_and_absent_mode(tmp_path, binding):
    path = tmp_path / 'foreign.gguf'
    meta = {'glp.spec_version': 1, 'glp.hook_point': 'residual_stream_post_layer'}
    directions = {'direction.1': torch.tensor([1., 0., 0.])}
    write_gguf(path, meta, directions)
    manifest, _ = glp.import_file(path, binding=binding)
    assert manifest.ops[0].kind == 'add'
    path.unlink()
    meta.update({'glp.spec_version': 3, 'glp.mode': 'project', 'glp.alpha_default': .5})
    write_gguf(path, meta, directions)
    manifest, tensors = glp.import_file(path, binding=binding)
    assert manifest.ops[0].kind == 'ablate'
    torch.testing.assert_close(tensors['op.imported.alpha'], torch.tensor([[.5]]))


@pytest.mark.parametrize('changes,message', [
    ({'glp.mode': 'other'}, 'mode'), ({'glp.spec_version': 4}, 'spec_version'),
    ({'glp.hook_point': 'unknown'}, 'hook'),
    ({'glp.hook_point': 'hc_fold_pre_engram', 'glp.spec_version': 3}, 'hc_fold'),
    ({'glp.rank': 2, 'glp.spec_version': 2}, 'orthonormal'),
    ({'glp.layer_ids_zero_based': '1'}, 'encoding is unspecified'),
    ({'glp.alpha_default': float('nan')}, 'NaN|infinite'),
    ({'general.base_model.0.version': 'different-placeholder'}, 'binding'),
])
def test_glp_import_refusals(tmp_path, binding, changes, message):
    meta = {'glp.mode': 'project', 'glp.spec_version': 1,
            'glp.hook_point': 'residual_stream_post_layer', 'glp.alpha_default': 1.0}
    meta.update(changes)
    path = tmp_path / 'foreign.gguf'
    write_gguf(path, meta, {'direction.1': torch.tensor([1., 0., 0.])})
    with pytest.raises(ValueError, match=message):
        glp.import_file(path, binding=binding)


def test_import_conventions(tmp_path, binding):
    path = tmp_path / 'foreign.gguf'
    write_gguf(path, {'controlvector.model_hint': 'synthetic', 'controlvector.layer_count': 1},
               {'direction.2': torch.tensor([1., 2., 3.])})
    manifest, _ = llamacpp.import_file(path, binding=binding)
    assert manifest.ops[0].layers == [2]
    with pytest.warns(UserWarning, match='differ by one'):
        manifest, _ = llamacpp.import_file(path, binding=binding, convention='generator')
    assert manifest.ops[0].layers == [2]
    assert manifest.model_extra['x-import']['producer_convention'] == 'generator_il_plus_1'
    with pytest.raises(ValueError, match='convention'):
        llamacpp.import_file(path, binding=binding, convention='unknown')
    with pytest.warns(UserWarning), pytest.raises(ValueError, match='explicit layers'):
        llamacpp.import_file(path, binding=binding, layers=[1], convention='generator')


def test_cli(tmp_path, binding, capfd):
    assert set(targets()) >= {'glp', 'llamacpp'}
    assert main(['export', '--list', '--json']) == 0
    assert 'glp' in json.loads(capfd.readouterr().out)['data']['targets']
    file = source(tmp_path, binding)
    output = tmp_path / 'out'
    assert main(['export', str(tmp_path / 'source.tenet.safetensors'), '--to', 'llamacpp',
                 '--out', str(output), '--json']) == 0
    assert json.loads(capfd.readouterr().out)['data']['parity']['status'] == 'not_measured'
    (tmp_path / 'binding.json').write_text(json.dumps(binding))
    assert main(['import', str(output / 'source.llamacpp.gguf'), '--from', 'llamacpp', '--binding',
                 str(tmp_path / 'binding.json'), '--out', str(tmp_path / 'import.tenet.safetensors'),
                 '--json']) == 0
    assert json.loads(capfd.readouterr().out)['data']['parity'] == 'not_measured'
    assert read_file(tmp_path / 'import.tenet.safetensors').manifest.binding == file.manifest.binding
    assert main(['export', '--json']) == 2
    capfd.readouterr()
    assert main(['export', 'unused', '--to', 'unknown', '--json']) == 2
    capfd.readouterr()
    source(tmp_path, binding, layers=[0])
    assert main(['export', str(tmp_path / 'source.tenet.safetensors'), '--to', 'llamacpp',
                 '--out', str(tmp_path / 'refused'), '--json']) == 3
    assert json.loads(capfd.readouterr().out)['data']['exactness'] == 'refused'


def test_static_units_and_additive_composition(tmp_path, binding):
    vector = torch.tensor([[3., 0., 0.]])
    ops = [{'id': name, 'kind': 'add', 'site': 'resid_post', 'layers': [1],
            'tensors': {'vector': f'op.{name}.vector'},
            'strength': {'unit': 'resid_norm_rel_static', 'default': .5}}
           for name in ['first', 'second']]
    path = tmp_path / 'source.tenet.safetensors'
    write_file(path, {'name': 'benign', 'binding': binding, 'ops': ops},
               {'op.first.vector': vector, 'op.second.vector': vector,
                'info.resid_norm_median': torch.tensor([2., 4., 6., 8.])})
    report = llamacpp.export(path, tmp_path / 'out')
    _, tensors = llamacpp.import_file(report.output, binding=binding)
    torch.testing.assert_close(tensors['op.imported.vector'], torch.tensor([[4., 0., 0.]]))


@pytest.mark.parametrize('target', [glp, llamacpp])
@pytest.mark.parametrize('allow_approx', [False, True])
@pytest.mark.parametrize('kind', ['add', 'ablate'])
def test_gates_are_always_refused(tmp_path, binding, target, allow_approx, kind):
    file = source(tmp_path, binding, kind=kind)
    manifest = copy.deepcopy(file.manifest.to_json_obj())
    manifest['gates'] = [{'id': 'benign', 'kind': 'linear_probe', 'site': 'resid_post', 'layer': 1,
                          'w': 'gate.benign.w', 'reduce': {'over': 'prompt', 'fn': 'mean'},
                          'fn': {'type': 'step'}, 'latch': 'per_token'}]
    manifest['ops'][0]['gate'] = {'id': 'benign'}
    path = tmp_path / 'gated.tenet.safetensors'
    write_file(path, manifest, {**{name: file.tensor(name) for name in file.raw},
                               'gate.benign.w': torch.ones(3)})
    with pytest.raises(ExportError) as exc:
        target.export(path, tmp_path / 'out', allow_approx=allow_approx)
    assert exc.value.report.exactness == 'refused'
    assert not list((tmp_path / 'out').glob('*.gguf'))
    if target == glp or kind == 'add':
        assert 'gates cannot be expressed' in str(exc.value)


@pytest.mark.parametrize('role,data,message', [
    ('ref_mean', torch.ones(2, 3), 'zero reference mean'),
    ('write', torch.eye(3)[:1].repeat(2, 1, 1), 'identical read/write'),
])
def test_project_refuses_other_math(tmp_path, binding, role, data, message):
    file = source(tmp_path, binding, kind='ablate')
    manifest = file.manifest.to_json_obj()
    manifest['ops'][0]['tensors'][role] = f'op.benign.{role}'
    if role == 'write':
        manifest['ops'][0]['orthonormal'] = False
    tensors = {name: file.tensor(name) for name in file.raw}
    tensors[f'op.benign.{role}'] = data
    path = tmp_path / 'other.tenet.safetensors'
    write_file(path, manifest, tensors)
    with pytest.raises(ExportError, match=message):
        glp.export(path, tmp_path / 'out', allow_approx=True)


@pytest.mark.parametrize('directions,meta,message', [
    ({'direction.1': torch.ones(3)}, {'glp.rank': 2}, 'rank and direction'),
    ({'direction.1': torch.ones(3), 'direction.1.1': torch.ones(3)}, {}, 'orthonormal'),
    ({'direction.0': torch.tensor([1., 0., 0.])}, {'glp.hook_point': 'ffn_out_pre_residual'}, 'direction.0'),
    ({'direction.1': torch.ones(4)}, {'glp.mode': 'add'}, 'shape'),
])
def test_glp_rank_site_and_shape_validation(tmp_path, binding, directions, meta, message):
    from tenet.format import TenetFormatError

    metadata = {'glp.mode': 'project', 'glp.spec_version': 2, 'glp.rank': 2,
                'glp.orthonormal': True, 'glp.alpha_default': 1.0,
                'glp.hook_point': 'residual_stream_post_layer'}
    metadata.update(meta)
    if meta.get('glp.mode') == 'add' or 0 in [int(k.split('.')[1]) for k in directions]:
        metadata['glp.rank'] = 1
    path = tmp_path / 'foreign.gguf'
    write_gguf(path, metadata, directions)
    with pytest.raises((ValueError, TenetFormatError), match=message):
        glp.import_file(path, binding=binding)


@pytest.mark.parametrize('alpha', [torch.zeros(2, 2), torch.tensor([[-1., 2.], [2., -4.]])])
def test_zero_and_signed_alpha_factorizations(tmp_path, binding, alpha):
    file = source(tmp_path, binding, kind='ablate', rank=2, alpha=alpha)
    report = glp.export(file, tmp_path / 'out')
    assert report.exactness == 'exact_if'
    _, tensors = glp.import_file(report.output, binding=binding)
    torch.testing.assert_close(tensors['op.imported.alpha'], alpha * 2)


@pytest.mark.parametrize('target', [glp, llamacpp])
def test_strength_range_is_reported(tmp_path, binding, target):
    file = source(tmp_path, binding, strength={'unit': 'abs', 'default': 1., 'min': 0., 'max': 2.})
    report = target.export(file, tmp_path / 'out')
    assert report.exactness == 'exact_if'
    assert not report.dropped_features
    assert any('validated range [0.0,2.0]' in c for c in report.conditions)
    _, tensors = target.import_file(report.output, binding=binding)
    torch.testing.assert_close(tensors['op.imported.vector'], file.tensor('op.benign.vector'))


def test_llamacpp_rejects_glp_project(tmp_path, binding):
    file = source(tmp_path, binding, kind='ablate')
    report = glp.export(file, tmp_path / 'out')
    with pytest.raises(ValueError, match='cannot be imported as an additive'):
        llamacpp.import_file(report.output, binding=binding)



@pytest.mark.parametrize('metadata', [
    {'glp.alpha_default': 4.0}, {'glp.alpha_default': float('nan')},
    {'glp.dir_scales': '1'}, {'glp.layer_scales': '1:0.5'},
])
def test_glp_add_refuses_unspecified_scaling(tmp_path, binding, metadata):
    path = tmp_path / 'foreign.gguf'
    write_gguf(path, {'glp.mode': 'add', 'glp.spec_version': 2,
                     'glp.hook_point': 'residual_stream_post_layer', **metadata},
               {'direction.1': torch.ones(3)})
    with pytest.raises(ValueError, match='add alpha keys are unspecified'):
        glp.import_file(path, binding=binding)


def test_f32_separable_alpha(tmp_path, binding):
    alpha = torch.tensor([.3, .7])[:, None] * torch.tensor([.9, 1.1])[None, :]
    file = source(tmp_path, binding, kind='ablate', rank=2, alpha=alpha)
    report = glp.export(file, tmp_path / 'out')
    assert report.exactness == 'exact_if'
    _, tensors = glp.import_file(report.output, binding=binding)
    torch.testing.assert_close(tensors['op.imported.alpha'], alpha * 2, rtol=5e-7, atol=0)
    meta = GGUFReader(report.output).fields
    dirs = [float(v) for v in meta['glp.dir_scales'].contents().split(',')]
    layers = [float(v.split(':')[1]) for v in meta['glp.layer_scales'].contents().split(',')]
    assert sum(dirs) >= 0
    assert max(map(abs, dirs)) == max(map(abs, layers)) == 1


@pytest.mark.parametrize('alpha', [-.3, 0., .3])
def test_uniform_rank_one_uses_v1_scalar(tmp_path, binding, alpha):
    file = source(tmp_path, binding, kind='ablate', alpha=torch.full((2, 1), alpha))
    report = glp.export(file, tmp_path / 'out')
    meta = GGUFReader(report.output).fields
    assert meta['glp.spec_version'].contents() == 1
    assert meta['glp.alpha_default'].contents() == pytest.approx(alpha * 2)
    assert 'glp.layer_scales' not in meta and 'glp.dir_scales' not in meta
    _, tensors = glp.import_file(report.output, binding=binding)
    torch.testing.assert_close(tensors['op.imported.alpha'], file.tensor('op.benign.alpha') * 2)


def test_glp_split_provenance(tmp_path, binding):
    report = glp.export(source(tmp_path, binding), tmp_path / 'out')
    meta = GGUFReader(report.output).fields
    assert meta['general.base_model.0.name'].contents() == 'benign'
    assert meta['general.base_model.0.organization'].contents() == 'test'
    glp.import_file(report.output, binding=binding)
    wrong = copy.deepcopy(binding)
    wrong['source']['hf_repo'] = 'other/benign'
    with pytest.raises(ValueError, match='binding'):
        glp.import_file(report.output, binding=wrong)


def test_export_names_retries_and_cli_collision(tmp_path, binding, capfd):
    source(tmp_path, binding, apply={'positions': 'sampled'})
    first = tmp_path / 'source.tenet.safetensors'
    second = tmp_path / 'another.tenet.safetensors'
    second.write_bytes(first.read_bytes())
    output = tmp_path / 'out'
    with pytest.raises(ExportError):
        glp.export(first, output)
    report = glp.export(first, output, allow_approx=True)
    assert Path(report.output).name == 'source.glp.gguf'
    check_report(report, output)
    assert Path(glp.export(second, output, allow_approx=True).output).name == 'another.glp.gguf'
    assert main(['export', str(first), '--to', 'glp', '--out', str(output), '--json']) == 3
    assert json.loads(capfd.readouterr().out)['error']['code'] == 'destination_exists'
    binding_path = tmp_path / 'binding.json'
    binding_path.write_text(json.dumps(binding))
    with pytest.warns(UserWarning, match='differ by one'):
        assert main(['import', report.output, '--from', 'llamacpp', '--binding', str(binding_path),
                     '--layer-convention', 'generator', '--out', str(tmp_path / 'import.tenet.safetensors'),
                     '--json']) == 0
    capfd.readouterr()
    imported = read_file(tmp_path / 'import.tenet.safetensors')
    assert imported.manifest.model_extra['x-import']['producer_convention'] == 'generator_il_plus_1'


def test_per_op_exactness_and_refusal(tmp_path):
    from tenet.export.base import ExportError
    from tenet.export.targets import llamacpp
    from tenet.format import read_file, write_file

    # Standalone benign fixture: two additive ops, only one widens a selector.
    from tests.format.format_helpers import D, manifest, op
    ops = [op('add', 'plain', ['vector'], strength={'unit': 'abs'}),
           op('add', 'selected', ['vector'], strength={'unit': 'abs'},
              apply={'positions': 'prompt[*]'})]
    path = tmp_path / 'mixed.tenet.safetensors'
    write_file(path, manifest(ops), {f'op.{o["id"]}.vector': torch.ones(2, D)
                                    for o in ops})
    report = llamacpp.export(read_file(path), tmp_path / 'allowed', allow_approx=True)
    assert report.exactness == 'approximate'
    assert report.per_op == {'plain': 'exact_if', 'selected': 'approximate'}
    sidecar = next((tmp_path / 'allowed').glob('*.export.json'))
    assert json.loads(sidecar.read_text())['per_op'] == report.per_op
    with pytest.raises(ExportError) as exc:
        llamacpp.export(path, tmp_path / 'refused')
    assert exc.value.report.exactness == 'refused'
    assert exc.value.report.per_op == {'plain': 'exact_if', 'selected': 'approximate'}


@pytest.mark.parametrize('use_artifact', [False, True])
def test_per_op_gate_refusal_and_unscoped_failure(tmp_path, use_artifact):
    from tenet.export.base import convert, policy_losses
    from tenet.export.parity import artifact
    from tests.format.format_helpers import GATE, D, manifest, op

    ops = [op('add', 'plain', ['vector'], strength={'unit': 'abs'}),
           op('add', 'gated', ['vector'], strength={'unit': 'abs'}, gate={'id': GATE['id']})]
    path = tmp_path / 'gated.tenet.safetensors'
    write_file(path, manifest(ops, [GATE]), {
        **{f'op.{o["id"]}.vector': torch.ones(2, D) for o in ops}, GATE['w']: torch.ones(D)})
    def build(source, report, *args):
        for operation in source.manifest.ops:
            policy_losses(operation, report)
        raise ValueError('unscoped failure')
    export = artifact if use_artifact else convert
    args = ('.bin', build) if use_artifact else (build,)
    with pytest.raises(ExportError) as exc:
        export(path, tmp_path / 'out', 'test', *args)
    assert exc.value.report.exactness == 'refused'
    assert exc.value.report.per_op == {'plain': 'exact_if', 'gated': 'refused'}
    ops[1].pop('gate')
    write_file(path, manifest(ops), {f'op.{o["id"]}.vector': torch.ones(2, D) for o in ops})
    with pytest.raises(ExportError) as exc:
        export(path, tmp_path / 'unknown', 'test', *args)
    assert exc.value.report.per_op == {'plain': 'refused', 'gated': 'refused'}


@pytest.mark.parametrize('allow_approx', [False, True])
def test_svec_gate_refusal_identifies_consuming_op(tmp_path, allow_approx):
    from tenet.export.targets import svec
    from tests.format.format_helpers import GATE, D, manifest, op

    ops = [op('add', 'plain', ['vector'], layers=[1], strength={'unit': 'abs'}),
           op('add', 'gated', ['vector'], layers=[2], strength={'unit': 'abs'}, gate={'id': GATE['id']})]
    path = tmp_path / 'mixed.tenet.safetensors'
    write_file(path, manifest(ops, [GATE]), {
        **{f'op.{o["id"]}.vector': torch.ones(1, D) for o in ops}, GATE['w']: torch.ones(D)})
    with pytest.raises(ExportError) as exc:
        svec.export(path, tmp_path / 'refused', allow_approx=allow_approx)
    assert exc.value.report.exactness == 'refused'
    assert exc.value.report.per_op == {'plain': 'exact_if', 'gated': 'refused'}
    assert not list((tmp_path / 'refused').glob('*.svec'))
