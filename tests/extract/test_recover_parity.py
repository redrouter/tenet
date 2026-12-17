"""Checkpoint recovery round trips without downloads or harmful data."""

import sys
from pathlib import Path

import pytest
import torch

from tenet.engine.steer import compile_stack, steering
from tenet.export.parity import recovery_fidelity
from tenet.extract.weightdiff import recover_file
from tenet.format import read_file
from tenet.testing import tiny_loaded

sys.path.insert(0, str(Path(__file__).parents[1] / 'engine'))
from ministral_helpers import tiny_loaded as tiny_ministral  # noqa: E402


@pytest.mark.parametrize('family', ['qwen3', 'qwen3_5', 'mistral3'])
@pytest.mark.parametrize('site', ['mlp_out', 'attn_out', 'embedding'])
@pytest.mark.parametrize('edit', ['projection', 'row', 'rank2', 'bias', 'asymmetric', 'nullspace', 'column', 'head'])
def test_recovery_logits_and_unrepresented_edits(tmp_path, monkeypatch, family, edit, site):
    monkeypatch.setenv('XDG_CACHE_HOME', str(tmp_path / 'cache'))
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        create = tiny_ministral if family == 'mistral3' else lambda: tiny_loaded(family)
        base, target = create(), create()
        if site == 'embedding':
            for loaded in (base, target):
                config = getattr(loaded.model.config, 'text_config', loaded.model.config)
                config.tie_word_embeddings = False
                loaded.model.config.tie_word_embeddings = False
                head = loaded.model.get_output_embeddings()
                head.weight = torch.nn.Parameter(head.weight.detach().clone())
        from tenet.engine.steer import dense_writer
        writer = (target.model.get_input_embeddings() if site == 'embedding' else
                  dense_writer(target, site, 0 if family == 'qwen3_5' and site == 'attn_out' else 1))
        if site == 'embedding' and edit in ('bias', 'nullspace'):
            pytest.skip('embedding has no bias or input nullspace in this fixture')
        gen = torch.Generator().manual_seed(13)
        rank = 2 if edit == 'rank2' else 1
        u = torch.linalg.qr(torch.randn(64, rank, generator=gen))[0].T
        with torch.no_grad():
            original = writer.weight.clone()
            if site == 'embedding':
                original = original.T
            value = original - u.T @ (.7 * (u @ original))
            if edit == 'asymmetric':
                v = torch.nn.functional.normalize(torch.randn(1, 64, generator=gen), dim=-1)
                value = original - u.T @ (.7 * (v @ original))
            if edit == 'nullspace':
                if original.shape[1] <= original.shape[0]:
                    pytest.skip('square writer has no input nullspace')
                v = torch.linalg.qr(original.T, mode='complete')[0][:, 64:65].T
                torch.testing.assert_close(original @ v.T, torch.zeros(64, 1), atol=1e-6, rtol=0)
                value = original + .7 * u.T @ v
            if edit in ('row', 'column'):
                axis = 1 if edit == 'row' else 0
                value *= original.norm(dim=axis, keepdim=True) / value.norm(dim=axis, keepdim=True).clamp_min(1e-30)
            writer.weight.copy_(value.T if site == 'embedding' else value)
            if edit == 'bias':
                base_writer = dense_writer(base, site, 0 if family == 'qwen3_5' and site == 'attn_out' else 1)
                base_writer.bias = torch.nn.Parameter(torch.ones(64) * .02)
                writer.bias = torch.nn.Parameter(torch.linspace(-.1, .1, 64))
            if edit == 'head':
                target.model.lm_head.weight = torch.nn.Parameter(target.model.lm_head.weight.clone() + .01)
        for name, loaded in [('base', base), ('edited', target)]:
            loaded.model.save_pretrained(tmp_path / name)
            loaded.tokenizer.save_pretrained(tmp_path / name)
            loaded.model.config._name_or_path = str(tmp_path / name)
        out = tmp_path / 'recovered.tenet.safetensors'
        # Exercise the legacy SDK alias on the bias regression as well.
        from tenet.extract.pipeline import recover_file as legacy_recover
        recover = legacy_recover if edit == 'bias' else recover_file
        result = recover(tmp_path / 'base', tmp_path / 'edited', out)
        file = read_file(out)
        assert all(op.strength.default == 1.0 for op in file.manifest.ops)
        ids = torch.tensor([[10, 11, 12, 13], [14, 15, 16, 17]])
        with torch.no_grad(), steering(base, compile_stack(base, [file])):
            actual = base.model(input_ids=ids, use_cache=False).logits
        with torch.no_grad():
            expected = target.model(input_ids=ids, use_cache=False).logits
        changed = next(r for r in result['writers'] if r['rank'])
        if edit in ('column', 'head') or site == 'embedding' and edit == 'asymmetric':
            assert result['status'] == 'approximate'
            if edit == 'column':
                assert changed['emitted_relative_residual'] > changed['exact_threshold']
            elif edit == 'head':
                assert any(n.endswith('lm_head.weight') for n in result['unsupported_changes'])
        else:
            assert result['status'] == 'exact'
            if edit in ('asymmetric', 'nullspace'):
                assert any(op.kind == 'writer_delta' for op in file.manifest.ops)
            assert not result['unsupported_changes']
            assert changed['relative_weight_residual'] < 1e-5
            torch.testing.assert_close(actual, expected, atol=5e-5, rtol=5e-5)
            measurement = recovery_fidelity(base, target, file, ['Name a color.'], max_new_tokens=4)
            assert measurement['within_budget']
            assert measurement['first_token_kl'] < 1e-5
            assert measurement['first_64_token_kl'] < 1e-5
            assert measurement['strength'] == 1.0
    finally:
        torch.set_num_threads(threads)


def test_cli_verification_keeps_reconstruction_strength(tmp_path, monkeypatch, capsys):
    import json

    from tenet.cli.main import main

    monkeypatch.setenv('XDG_CACHE_HOME', str(tmp_path / 'cache'))
    base, target = tiny_loaded(), tiny_loaded()
    with torch.no_grad():
        target.blocks[1].mlp.down_proj.weight[0].mul_(.8)
    for name, loaded in [('base', base), ('edited', target)]:
        loaded.model.save_pretrained(tmp_path / name)
        loaded.tokenizer.save_pretrained(tmp_path / name)
    prompts = tmp_path / 'benign.json'
    prompts.write_text(json.dumps(['Name a color.']))
    path = tmp_path / 'verified.tenet.safetensors'
    assert main(['recover', '--base', str(tmp_path / 'base'), '--edited', str(tmp_path / 'edited'),
                 '--out', str(path), '--verify', str(prompts), '--json']) == 0
    data = json.loads(capsys.readouterr().out)['data']
    assert data['verification']['status'] == 'measured'
    assert data['verification']['strength'] == 1.0
    file = read_file(path)
    assert all(op.strength.default == 1.0 for op in file.manifest.ops)
    assert file.manifest.provenance.model_dump()['x-recovery']['verification'] == data['verification']


@pytest.mark.parametrize('contents', [None, '{}', '[]', '[1]', '[" "]', 'invalid'])
def test_verify_prompts_validated_before_recovery(tmp_path, monkeypatch, capsys, contents):
    from tenet.cli.main import main

    def forbidden(*a, **kw):
        pytest.fail('recovery ran before prompt validation')
    monkeypatch.setattr('tenet.extract.weightdiff.recover_file', forbidden)
    prompts = tmp_path / 'prompts.json'
    if contents is not None:
        prompts.write_text(contents)
    out = tmp_path / 'out.tenet.safetensors'
    assert main(['recover', '--base', 'missing', '--edited', 'missing', '--out', str(out),
                 '--verify', str(prompts), '--json']) == 3
    assert not out.exists()


def test_bfloat16_rank_two_uses_spectral_rounding_bound(tmp_path, monkeypatch):
    monkeypatch.setenv('XDG_CACHE_HOME', str(tmp_path / 'cache'))
    base, target = tiny_loaded(), tiny_loaded()
    writer = target.blocks[1].mlp.down_proj
    gen = torch.Generator().manual_seed(77)
    with torch.no_grad():
        u = torch.linalg.qr(torch.randn(64, 2, generator=gen))[0]
        v = torch.linalg.qr(torch.randn(writer.in_features, 2, generator=gen))[0]
        base.model.to(torch.bfloat16)
        target.model.to(torch.bfloat16)
        writer.weight.copy_((base.blocks[1].mlp.down_proj.weight.float() +
                            u @ torch.diag(torch.tensor([2., .3])) @ v.T).bfloat16())
    for name, loaded in [('base', base), ('edited', target)]:
        loaded.model.save_pretrained(tmp_path / name)
        loaded.tokenizer.save_pretrained(tmp_path / name)
    for cap in (1, 8):
        result = recover_file(tmp_path / 'base', tmp_path / 'edited',
                              tmp_path / f'r{cap}.tenet.safetensors', max_rank=cap)
        row = next(w for w in result['writers'] if w['rank'])
        assert row['rank'] >= 2 or row['status'] == 'approximate'
        if cap == 1:
            assert row['emitted_spectral_residual'] > row['spectral_noise_bound']
        else:
            assert row['rank'] == 2
            assert row['status'] == 'exact'


@pytest.mark.parametrize('cap', [1, 64])
def test_deltanet_norm_gain_folds_into_writer_with_measured_residual(tmp_path, monkeypatch, cap):
    monkeypatch.setenv('XDG_CACHE_HOME', str(tmp_path / 'cache'))
    base, target = tiny_loaded('qwen3_5'), tiny_loaded('qwen3_5')
    with torch.no_grad():
        target.blocks[0].linear_attn.norm.weight.mul_(
            torch.linspace(.8, 1.2, target.blocks[0].linear_attn.norm.weight.numel()))
    for name, loaded in [('base', base), ('edited', target)]:
        loaded.model.save_pretrained(tmp_path / name)
        loaded.tokenizer.save_pretrained(tmp_path / name)
        loaded.model.config._name_or_path = str(tmp_path / name)
    out = tmp_path / 'folded.tenet.safetensors'
    report = recover_file(tmp_path / 'base', tmp_path / 'edited', out, max_rank=cap)
    norm_name = 'model.language_model.layers.0.linear_attn.norm.weight'
    row = next(r for r in report['writers'] if r['rank'])
    if cap == 1:
        assert not report['carried_changes']
        assert norm_name in report['unsupported_changes']
        detail = next(d for d in report['unsupported_details'] if d['name'] == norm_name)
        assert 'rank-capped residual' in detail['reason']
        assert row['status'] == report['status'] == 'approximate'
        assert row['emitted_spectral_residual'] > row['spectral_noise_bound']
    else:
        assert len(report['carried_changes']) == 1 and not report['unsupported_changes']
        assert report['status'] == 'exact'
        ids = torch.tensor([[10, 11, 12]])
        with torch.no_grad(), steering(base, compile_stack(base, [out])):
            actual = base.model(input_ids=ids, use_cache=False).logits
        with torch.no_grad():
            expected = target.model(input_ids=ids, use_cache=False).logits
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)


def test_zero_norm_gain_cannot_recover_lost_input():
    from tenet.extract.weightdiff import _FoldedNorms

    norm = 'model.layers.0.linear_attn.norm.weight'
    writer = 'model.layers.0.linear_attn.out_proj.weight'
    base = {norm: torch.tensor([0., 1.]), writer: torch.eye(2)}
    target = {norm: torch.ones(2), writer: torch.eye(2)}
    folded = _FoldedNorms(base, target)
    assert not folded.carried and torch.equal(folded[writer], target[writer])


def test_cli_skipped_restoration_fit_reports_rank_capped_error(tmp_path, monkeypatch, capsys):
    import json

    from tenet.cli.main import main
    from tenet.extract import weightdiff

    monkeypatch.setenv('XDG_CACHE_HOME', str(tmp_path / 'cache'))
    base, target = tiny_loaded(), tiny_loaded()
    with torch.no_grad():
        w = target.blocks[1].mlp.down_proj.weight
        u = torch.nn.functional.normalize(torch.arange(1, 65).float(), dim=0)
        edited = w - .7 * u[:, None] @ (u[None] @ w)
        w.copy_(edited * w.norm(dim=1, keepdim=True) / edited.norm(dim=1, keepdim=True))
    for name, loaded in [('base', base), ('edited', target)]:
        loaded.model.save_pretrained(tmp_path / name)
        loaded.tokenizer.save_pretrained(tmp_path / name)
    real_fit = weightdiff._fit
    forms = []

    def fit(*args):
        forms.append(args[3])
        return real_fit(*args)

    monkeypatch.setattr(weightdiff, '_fit', fit)
    out = tmp_path / 'approx.tenet.safetensors'
    assert main(['recover', '--base', str(tmp_path / 'base'), '--edited', str(tmp_path / 'edited'),
                 '--out', str(out), '--max-rank', '1', '--no-restoration-fit', '--json']) == 0
    report = json.loads(capsys.readouterr().out)['data']
    assert forms == ['none']
    assert report['restoration_fit'] is False and report['status'] == 'approximate'
    row = next(r for r in report['writers'] if r['rank'])
    assert row['emitted_spectral_residual'] > row['spectral_noise_bound']
    assert read_file(out).manifest.provenance.method.params['fit_restoration'] is False


@pytest.mark.parametrize('gain', [.5, 1.0078125])
def test_bfloat16_folded_norm_preserves_storage_noise(tmp_path, monkeypatch, gain):
    from tenet.extract.weightdiff import recover_matrix

    monkeypatch.setenv('XDG_CACHE_HOME', str(tmp_path / 'cache'))
    base, target = tiny_loaded('qwen3_5'), tiny_loaded('qwen3_5')
    for loaded in (base, target):
        loaded.model.to(torch.bfloat16)
    with torch.no_grad():
        target.blocks[0].linear_attn.norm.weight.mul_(gain)
        if gain != .5:
            # Keep a representable edit when the norm-only change is below noise.
            target.blocks[1].mlp.down_proj.weight[0].mul_(.5)
    for name, loaded in [('base', base), ('edited', target)]:
        loaded.model.save_pretrained(tmp_path / name)
        loaded.tokenizer.save_pretrained(tmp_path / name)
    report = recover_file(tmp_path / 'base', tmp_path / 'edited',
                          tmp_path / 'folded.tenet.safetensors', fit_restoration=False)
    row = next(r for r in report['writers'] if 'linear_attn.out_proj' in r['name'])
    assert row['spectral_noise_bound'] > .001
    if gain == .5:
        # Power-of-two scaling is exact in bf16, so this unfolded snapshot has
        # exactly the same effective weights and storage-noise bound.
        weight = base.blocks[0].linear_attn.out_proj.weight.detach()
        _, _, equivalent = recover_matrix(weight, (weight * gain).bfloat16(),
                                           allow_weight_delta=True, fit_restoration=False)
        assert row['spectral_noise_bound'] == pytest.approx(equivalent['spectral_noise_bound'])
        assert row['rounding_floor'] == pytest.approx(equivalent['rounding_floor'])
        assert row['rank'] == equivalent['rank']
    else:
        assert row['rank'] == 0 and row['status'] == 'exact'
        assert row['emitted_relative_residual'] == pytest.approx(1.)
        assert row['emitted_spectral_residual'] <= row['spectral_noise_bound']
        assert len(report['carried_changes']) == 1
