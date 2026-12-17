"""Benign, offline round trips and measured logits on random tiny weights."""

import copy
import json
from pathlib import Path

import pytest
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM

from tenet.cli.main import main
from tenet.export.base import ExportError, ExportReport, targets
from tenet.export.parity import measure, opened_import
from tenet.export.targets import easysteer, lora, merged, obliteratus, svec
from tenet.format import read_file, write_file
from tenet.format.binding import actual_binding
from tenet.format.fingerprint import build_fingerprint
from tenet.testing import tiny_loaded


@pytest.fixture
def base(tmp_path, request):
    loaded = tiny_loaded(n_layers=2)
    loaded.model.to(getattr(request, 'param', torch.float32))
    root = tmp_path / 'base'
    loaded.model.save_pretrained(root)
    loaded.tokenizer.save_pretrained(root)
    loaded.model.config._name_or_path = str(root)
    actual = actual_binding(loaded)
    binding = {'architecture': actual.architecture, 'model_family': actual.model_family,
               'source': {'hf_repo': 'local/benign-test', 'revision': 'test-only'},
               'weights_digest': actual.weights_digest, 'tokenizer_digest': actual.tokenizer_digest,
               'chat_template_digest': actual.chat_template_digest, 'dims': actual.dims.model_dump()}
    return loaded, binding


def source(tmp_path, base, kind='ablate', site='mlp_out', *, mean=False, gated=False, alpha=None, **changes):
    loaded, binding = base
    op = {'id': 'test', 'kind': kind, 'site': site, 'layers': [0],
          'strength': {'unit': 'abs' if kind == 'add' else 'alpha', 'default': 1.}}
    if kind == 'add':
        tensors = {'vector': torch.linspace(-.1, .1, 64)[None]}
    else:
        op['rank'] = 2
        gen = torch.Generator().manual_seed(42)
        tensors = {'basis': torch.linalg.qr(torch.randn(64, 2, generator=gen))[0].T[None],
                   'alpha': torch.ones(1, 2) if alpha is None else alpha}
        if mean:
            tensors['ref_mean'] = torch.linspace(-.1, .1, 64)[None]
    op.update(changes)
    op['tensors'] = {k: f'op.test.{k}' for k in tensors}
    values = {f'op.test.{k}': v.contiguous() for k, v in tensors.items()}
    manifest = {'name': 'benign', 'binding': binding, 'ops': [op]}
    if gated:
        op['gate'] = {'id': 'condition'}
        manifest['gates'] = [{'id': 'condition', 'kind': 'cast_cosine', 'site': 'resid_pre',
                              'layer': 0, 'w': 'gate.condition.w', 'reduce': {'over': 'prompt', 'fn': 'mean'},
                              'fn': {'type': 'step', 'threshold': .5}, 'latch': 'after_prefill'}]
        values['gate.condition.w'] = torch.ones(64)
    path = tmp_path / 'source.tenet.safetensors'
    write_file(path, manifest, values)
    values.update(build_fingerprint(loaded, read_file(path), probes=2))
    write_file(path, manifest, values)
    return read_file(path)


@pytest.mark.parametrize('target,artifact', [('lora', 'adapter_model.safetensors'), ('merged', 'model.safetensors')])
def test_cli_weight_exports(tmp_path, base, target, artifact, monkeypatch, capsys):
    calls = []

    def load(name, device):
        calls.append((name, device))
        return base[0]

    monkeypatch.setattr('tenet.engine.load.load_model', load)
    source(tmp_path, base)
    args = ['export', str(tmp_path / 'source.tenet.safetensors'), '--to', target, '--json']
    assert main(args) == 2
    assert '--model' in json.loads(capsys.readouterr().out)['error']['message']
    args += ['--model', 'tiny', '--device', 'cpu']
    assert main([*args, '--out', str(tmp_path / 'out')]) == 0
    report = json.loads(capsys.readouterr().out)['data']
    assert calls == [('tiny', 'cpu')]
    assert (Path(report['output']) / artifact).is_file()
    assert report['parity']['status'] == 'measured'

    source(tmp_path, base, kind='add')
    assert main([*args, '--out', str(tmp_path / 'blocked'), '--allow-approx']) == 3
    refusal = json.loads(capsys.readouterr().out)['data']
    assert refusal['exactness'] == 'refused'
    assert refusal == json.loads((tmp_path / 'blocked' / f'source.{target}.export.json').read_text())


def test_cli_vector_skips_model(tmp_path, base, monkeypatch, capsys):
    monkeypatch.setattr('tenet.engine.load.load_model', lambda *a, **kw: pytest.fail('unexpected load'))
    source(tmp_path, base, kind='add', site='resid_post', apply={'positions': 'prompt[-1]'})
    args = ['export', str(tmp_path / 'source.tenet.safetensors'), '--to', 'svec',
            '--model', 'unused', '--out', str(tmp_path / 'out'), '--json']
    assert main(args) == 3
    assert json.loads(capsys.readouterr().out)['data']['exactness'] == 'refused'
    assert main([*args, '--allow-approx']) == 0
    report = json.loads(capsys.readouterr().out)['data']
    assert report['exactness'] == 'approximate'
    assert report['parity']['status'] == 'not_measured'


def test_discovery():
    assert set(targets()) >= {'svec', 'easysteer', 'obliteratus', 'lora', 'merged'}


@pytest.mark.parametrize('target', [easysteer, svec])
def test_add_roundtrip_and_parity(tmp_path, base, target):
    file = source(tmp_path, base, 'add', 'resid_post')
    report = target.export(file, tmp_path / 'out', loaded=base[0])
    assert report.parity['status'] == 'measured'
    imported = opened_import(target.import_file(report.output, binding=file.manifest.binding,
                                                layers=[0], site='resid_post'))
    sidecar = next((tmp_path / 'out').glob('*.export.json'))
    parity = measure(file, base[0], report, reimported=imported, report_path=sidecar)
    assert parity['max_logit_difference'] < 1e-6
    assert parity['kl'] < 1e-10
    assert json.loads(sidecar.read_text())['parity']['status'] == 'measured'
    if target == svec:
        assert set(json.loads(Path(report.output).read_text())['directions']) == {'1'}
        with pytest.raises(ValueError, match='explicit layers'):
            target.import_file(report.output, binding=file.manifest.binding)
    with pytest.raises(Exception, match='destination already exists'):
        target.export(file, tmp_path / 'out')


def test_cast_sidecar_roundtrip(tmp_path, base):
    file = source(tmp_path, base, 'add', 'resid_post', gated=True)
    report = svec.export(file, tmp_path / 'out')
    imported = opened_import(svec.import_file(report.output, binding=file.manifest.binding,
                                             layers=[0], site='resid_post'))
    parity = measure(file, base[0], report, reimported=imported)
    assert parity['max_logit_difference'] < 1e-6
    invocation = json.loads(Path(report.output + '.json').read_text())
    assert invocation['batch_size'] == 1
    assert invocation['gates']['condition']['comparator'] == 'smaller'
    assert 'invert_condition' not in invocation['gates']['condition']
    from tenet.ops.gates import cast_cosine_score, gate_value
    c = torch.tensor(invocation['gates']['condition']['direction'])
    h = torch.stack([c, torch.cat([torch.ones(32), -torch.ones(32)])])
    projected = (h @ c)[:, None] * c / (c @ c)
    score = torch.nn.functional.cosine_similarity(h, projected.tanh(), dim=-1)
    assert torch.allclose(score, cast_cosine_score(h, c))
    comparator = invocation['gates']['condition']['comparator']
    consumer = score < .5 if comparator == 'larger' else score > .5
    assert consumer.tolist() == [True, False]
    assert torch.equal(consumer, gate_value(score, 'step', .5).bool())


@pytest.mark.parametrize('mean', [False, True])
def test_concept_pack(tmp_path, base, mean):
    file = source(tmp_path, base, site='resid_post', mean=mean)
    report = obliteratus.export(file, tmp_path / 'out')
    imported = opened_import(obliteratus.import_file(report.output, binding=file.manifest.binding))
    assert measure(file, base[0], report, reimported=imported)['max_logit_difference'] < 1e-6
    path = Path(report.output)
    path.write_bytes(path.read_bytes() + b'changed')
    with pytest.raises(ValueError, match='sha256 mismatch'):
        obliteratus.import_file(path, binding=file.manifest.binding)


@pytest.mark.parametrize('base', [torch.float32, torch.bfloat16], indirect=True)
@pytest.mark.parametrize('site', ['mlp_out', 'attn_out'])
@pytest.mark.parametrize('target', [lora, merged])
def test_writer_checkpoint_logits(tmp_path, base, site, target):
    loaded, binding = base
    file = source(tmp_path, base, site=site, alpha=torch.tensor([[.4, .7]]))
    before = {k: v.clone() for k, v in loaded.model.state_dict().items()}
    report = target.export(file, tmp_path / 'out', loaded=loaded)
    if target == lora:
        exported = PeftModel.from_pretrained(copy.deepcopy(loaded.model), report.output)
    else:
        exported = AutoModelForCausalLM.from_pretrained(report.output, local_files_only=True)
        assert 'Weight-edited' in (Path(report.output) / 'README.md').read_text()
    assert report.parity['status'] == 'measured'
    assert json.loads(next((tmp_path / 'out').glob('*.export.json')).read_text())['parity'] == report.parity
    result = measure(file, loaded, report, exported_model=exported)
    tolerance = 2e-5 if loaded.dtype == torch.float32 else .25
    assert result['max_logit_difference'] < tolerance
    assert result['kl'] < (1e-10 if loaded.dtype == torch.float32 else .002)
    for key, value in loaded.model.state_dict().items():
        assert torch.equal(before[key], value)
    assert loaded.model.get_input_embeddings().weight is loaded.model.get_output_embeddings().weight


@pytest.mark.parametrize('target', [lora, merged])
@pytest.mark.parametrize('change', [
    {'kind': 'add'}, {'site': 'resid_post'}, {'apply': {'positions': 'prompt[-1]'}},
    {'schedule': {'type': 'exp_decay', 'half_life': 3.}},
    {'apply': {'phases': ['prompt']}},
])
def test_weight_export_refusals(tmp_path, base, target, change):
    change = dict(change)
    kind = change.pop('kind', 'ablate')
    file = source(tmp_path, base, kind=kind, **change)
    with pytest.raises(ExportError) as exc:
        target.export(file, tmp_path / 'out', loaded=base[0], allow_approx=True)
    assert exc.value.report.exactness == 'refused'
    assert not list((tmp_path / 'out').glob('*/adapter_model.safetensors'))


@pytest.mark.parametrize('target', [lora, merged])
def test_weights_require_loaded_model(tmp_path, base, target):
    file = source(tmp_path, base)
    with pytest.raises(ExportError, match='requires a loaded'):
        target.export(file, tmp_path / 'out')


@pytest.mark.parametrize('target', [easysteer, svec, obliteratus])
def test_activation_format_refusals(tmp_path, base, target):
    file = source(tmp_path, base, 'add', 'mlp_out')
    with pytest.raises(ExportError):
        target.export(file, tmp_path / 'out', allow_approx=True)


def test_concept_strength_refusal(tmp_path, base):
    file = source(tmp_path, base, site='resid_post', strength={'default': .5})
    with pytest.raises(ExportError, match='full removal'):
        obliteratus.export(file, tmp_path / 'out')


def test_easy_nonlinear_refusal(tmp_path, base):
    file = source(tmp_path, base, site='resid_post', alpha=torch.full((1, 2), .5))
    with pytest.raises(ExportError, match='checksum encoding is unspecified'):
        easysteer.export(file, tmp_path / 'out')


def test_parity_requires_one_artifact(tmp_path, base):
    file = source(tmp_path, base)
    with pytest.raises(ValueError, match='exactly one'):
        measure(file, base[0], ExportReport(file.digests.behavior_digest, 'test'))


@pytest.mark.parametrize('target', [lora, merged])
@pytest.mark.parametrize('feature', ['mean', 'gated', 'bias'])
def test_writer_inexpressible_features(tmp_path, base, target, feature):
    file = source(tmp_path, base, mean=feature == 'mean', gated=feature == 'gated')
    if feature == 'bias':
        base[0].blocks[0].mlp.down_proj.bias = torch.nn.Parameter(torch.zeros(64))
    with pytest.raises(ExportError):
        target.export(file, tmp_path / 'out', loaded=base[0], allow_approx=True)


def test_binding_mismatch_refused(tmp_path, base):
    file = source(tmp_path, base)
    manifest = file.manifest.to_json_obj()
    # Test-only identity deliberately disagrees with the actual local checkpoint.
    manifest['binding']['weights_digest'] = 'sha256:' + '0' * 64
    path = tmp_path / 'wrong.tenet.safetensors'
    write_file(path, manifest, {k: file.tensor(k) for k in file.raw})
    with pytest.raises(ExportError, match='binding_mismatch'):
        lora.export(path, tmp_path / 'out', loaded=base[0])


def full_source(tmp_path, base, *, attention=True):
    file = source(tmp_path, base, site='resid_post')
    manifest = file.manifest.to_json_obj()
    manifest.pop('digests', None)
    op = manifest['ops'][0]
    op['layers'] = [0, 1]
    pre = copy.deepcopy(op)
    pre.update(id='embed', site='resid_pre', layers=[0])
    manifest['ops'].append(pre)
    if attention:
        attn = copy.deepcopy(op)
        attn.update(id='attn', site='attn_out')
        manifest['ops'].append(attn)
    # Use shared tensor names only after separating the different layer dimensions.
    pre['tensors'] = {k: f'op.embed.{k}' for k in pre['tensors']}
    values = {f'op.embed.{k}': file.tensor(v) for k, v in op['tensors'].items()}
    values.update({v: file.tensor(v).repeat(2, 1, 1) if k == 'basis'
                   else file.tensor(v).repeat(2, 1) for k, v in op['tensors'].items()})
    if attention:
        attn['tensors'] = {k: f'op.attn.{k}' for k in op['tensors']}
        values.update({attn['tensors'][k]: values[v] for k, v in op['tensors'].items()})
    path = tmp_path / 'full.tenet.safetensors'
    write_file(path, manifest, values)
    file = read_file(path)
    values.update(build_fingerprint(base[0], file, probes=2))
    write_file(path, manifest, values)
    return read_file(path)


def test_full_coverage(tmp_path, base):
    file = full_source(tmp_path, base)
    report = lora.export(file, tmp_path / 'out', loaded=base[0])
    assert report.parity['max_logit_difference'] < 2e-5
    exported = PeftModel.from_pretrained(copy.deepcopy(base[0].model), report.output)
    result = measure(file, base[0], report, exported_model=exported)
    assert result['max_logit_difference'] < 2e-5
    with pytest.raises(ExportError, match='tie_word_embeddings'):
        merged.export(file, tmp_path / 'merged', loaded=base[0])


def test_block_output_only_is_not_writer_equivalent(tmp_path, base):
    complete = full_source(tmp_path, base)
    report = lora.export(complete, tmp_path / 'out', loaded=base[0])
    residual_only = full_source(tmp_path, base, attention=False)
    exported = PeftModel.from_pretrained(copy.deepcopy(base[0].model), report.output)
    result = measure(residual_only, base[0], ExportReport(residual_only.digests.behavior_digest, 'lora'),
                     exported_model=exported)
    assert result['max_logit_difference'] > .01
    with pytest.raises(ExportError, match='changes the MLP input'):
        lora.export(residual_only, tmp_path / 'refused', loaded=base[0])


def repack(tmp_path, file, manifest, values=None):
    path = tmp_path / 'modified.tenet.safetensors'
    write_file(path, manifest, values or {k: file.tensor(k) for k in file.raw})
    return read_file(path)


def test_cast_block_output_gate(tmp_path, base):
    file = source(tmp_path, base, 'add', 'resid_post', gated=True)
    manifest = file.manifest.to_json_obj()
    manifest['gates'][0]['site'] = 'resid_post'
    file = repack(tmp_path, file, manifest)
    report = svec.export(file, tmp_path / 'out', loaded=base[0])
    config = json.loads(Path(report.output + '.json').read_text())
    assert config['gates']['condition']['consumer_layer'] == 1
    restored = opened_import(svec.import_file(report.output, binding=file.manifest.binding,
                                              layers=[0], site='resid_post'))
    assert restored.manifest.gates[0].site == 'resid_post'
    assert report.parity['max_logit_difference'] < 1e-6
    manifest['gates'][0]['layer'] = 1
    file = repack(tmp_path, file, manifest)
    with pytest.raises(ExportError, match='no following CAST'):
        svec.export(file, tmp_path / 'last')


@pytest.mark.parametrize('target', [easysteer, svec])
def test_import_binding_family(tmp_path, base, target):
    file = source(tmp_path, base, 'add', 'resid_post')
    report = target.export(file, tmp_path / 'out')
    binding = file.manifest.binding.model_dump()
    binding['model_family'] = 'different-test-family'
    with pytest.raises(ValueError, match='disagrees with binding'):
        target.import_file(report.output, binding=binding, layers=[0], site='resid_post')


def test_svec_missing_sidecar_and_embedding_input(tmp_path, base):
    file = source(tmp_path, base, 'add', 'resid_post', gated=True)
    report = svec.export(file, tmp_path / 'out')
    Path(report.output + '.json').unlink()
    with pytest.raises(ValueError, match='explicit strength'):
        svec.import_file(report.output, binding=file.manifest.binding, layers=[0], site='resid_post')
    data = json.loads(Path(report.output).read_text())
    data['directions'] = {'0': data['directions']['1']}
    Path(report.output).write_text(json.dumps(data))
    restored = opened_import(svec.import_file(report.output, binding=file.manifest.binding,
                             layers=[0], site='resid_pre', strength=.5, gates='none'))
    assert restored.manifest.ops[0].site == 'resid_pre'
    assert not restored.manifest.gates
    assert torch.allclose(restored.tensor('op.v0.vector'), file.tensor('op.test.vector') * .5)


@pytest.mark.parametrize('target,sidecar', [(svec, '.svec.svec.json'),
                                           (obliteratus, '.obliteratus.json')])
def test_sidecar_collision_is_transactional(tmp_path, base, target, sidecar):
    from tenet.errors import TenetError
    file = source(tmp_path, base, 'add' if target == svec else 'ablate', 'resid_post')
    root = tmp_path / 'out'
    root.mkdir()
    existing = root / (file.digests.behavior_digest.replace(':', '-') + sidecar)
    existing.write_text('existing')
    with pytest.raises(TenetError) as exc:
        target.export(file, root)
    assert exc.value.code == 'destination_exists'
    assert list(root.iterdir()) == [existing]
    assert existing.read_text() == 'existing'


@pytest.mark.parametrize('mean_layers', [[0], [0, 1, 2]])
def test_concept_means_require_complete_matching_layers(tmp_path, base, mean_layers):
    import hashlib

    from safetensors.torch import load_file, save_file
    file = source(tmp_path, base, site='resid_post', mean=True)
    report = obliteratus.export(file, tmp_path / 'out')
    path = Path(report.output)
    values = load_file(path)
    values['subspaces.1'] = values['subspaces.0'].clone()
    for layer in mean_layers:
        values[f'reference_means.{layer}'] = values['reference_means.0'].clone()
    save_file(values, path)
    meta = json.loads(path.with_suffix('.json').read_text())
    meta['tensor_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    path.with_suffix('.json').write_text(json.dumps(meta))
    with pytest.raises(ValueError, match='mean layers must equal'):
        obliteratus.import_file(path, binding=file.manifest.binding)


def test_svec_explicit_approximation(tmp_path, base):
    file = source(tmp_path, base, 'add', 'resid_post', apply={'positions': 'prompt[-1]'})
    with pytest.raises(ExportError, match='requires allow_approx'):
        svec.export(file, tmp_path / 'refused')
    report = svec.export(file, tmp_path / 'out', allow_approx=True)
    assert report.exactness == 'approximate'
    assert report.dropped_features == ['test: positions']


def test_easy_erase_layout_and_consumer_math(tmp_path, base):
    import gguf

    from tenet.export.targets.gguf_common import read_gguf
    file = source(tmp_path, base, site='resid_post')
    report = easysteer.export(file, tmp_path / 'out', loaded=base[0])
    assert report.exactness == 'exact_if'
    assert report.parity['max_logit_difference'] < 1e-6
    invocation = json.loads((Path(report.output) / 'invocation.json').read_text())
    assert invocation['algorithm'] == 'erase'
    assert invocation['conflict'] == 'sequential'
    assert invocation['steer_multi_vector'] is True
    h = torch.linspace(-1., 1., 64)
    actual = h.clone()
    for name in invocation['vectors']:
        path = Path(report.output) / name
        meta, tensors = read_gguf(path)
        assert meta['controlvector.method'] == 'tenet'
        assert meta['controlvector.model_hint'] == file.manifest.binding.model_family
        assert meta['controlvector.layer_count'] == 1
        assert json.loads(meta['controlvector.easysteer'])['component'] == 'hidden_states'
        reader = gguf.GGUFReader(path)
        assert reader.fields['controlvector.layer_count'].types == [gguf.GGUFValueType.UINT32]
        u = tensors['direction.0']
        actual -= (actual @ u) / ((u @ u) + 1e-8) * u
    basis = file.tensor('op.test.basis')[0]
    assert torch.allclose(actual, h - (h @ basis.T) @ basis, atol=1e-6)


def test_weight_restoration_after_probe_failure(tmp_path, base, monkeypatch):
    from tenet.export.targets.lora import edited_weights, writer_factors
    file = source(tmp_path, base)
    loaded = base[0]
    factors = writer_factors(file, loaded, ExportReport(file.digests.behavior_digest, 'lora'))
    before = {name: p for name, p in loaded.model.named_parameters()}
    with pytest.raises(RuntimeError, match='test failure'):
        with edited_weights(loaded, factors):
            raise RuntimeError('test failure')
    assert all(p is before[name] for name, p in loaded.model.named_parameters())


def test_full_coverage_untied_merged(tmp_path, base):
    loaded = base[0]
    loaded.model.config.tie_word_embeddings = False
    loaded.model.get_output_embeddings().weight = torch.nn.Parameter(
        loaded.model.get_output_embeddings().weight.detach().clone())
    file = full_source(tmp_path, base)
    report = merged.export(file, tmp_path / 'out', loaded=loaded)
    exported = AutoModelForCausalLM.from_pretrained(report.output, local_files_only=True)
    assert measure(file, loaded, report, exported_model=exported)['max_logit_difference'] < 2e-5
    assert report.parity['status'] == 'measured'


@pytest.mark.parametrize('allow_approx', [False, True])
def test_svec_non_cast_gate_is_never_dropped(tmp_path, base, allow_approx):
    file = source(tmp_path, base, 'add', 'resid_post', gated=True)
    manifest = file.manifest.to_json_obj()
    manifest['gates'][0]['kind'] = 'linear_probe'
    file = repack(tmp_path, file, manifest)
    with pytest.raises(ExportError, match='non-CAST gate'):
        svec.export(file, tmp_path / 'refused', allow_approx=allow_approx)
    assert not list((tmp_path / 'refused').glob('*.svec'))


@pytest.mark.parametrize('target', sorted(targets()))
@pytest.mark.parametrize('allow_approx', [False, True])
def test_every_export_refuses_unsteered_prompt(tmp_path, base, target, allow_approx):
    file = source(tmp_path, base, 'add', 'resid_post', gated=True)
    manifest = file.manifest.to_json_obj()
    manifest['gates'][0]['read'] = 'unsteered_prompt'
    file = repack(tmp_path, file, manifest)
    destination = tmp_path / 'refused'
    with pytest.raises(ExportError, match='unsupported_gate_read') as exc:
        targets()[target].export(file, destination, allow_approx=allow_approx)
    assert exc.value.code == 'unsupported_gate_read'
    assert exc.value.report.exactness == 'refused'
    assert exc.value.report.per_op == {'test': 'refused'}
    assert all(p.name.endswith('.export.json') for p in destination.iterdir())


def test_model_card_uses_source_name(tmp_path, base):
    source(tmp_path, base)
    path = tmp_path / 'source.tenet.safetensors'
    report = merged.export(path, tmp_path / 'out', loaded=base[0])
    card = (Path(report.output) / 'README.md').read_text()
    assert str(tmp_path) not in card
    assert path.name in card and read_file(path).digests.behavior_digest in card
