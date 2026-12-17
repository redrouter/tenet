from dataclasses import replace

import pytest
import torch
from tokenizers import decoders

from tenet.engine.sites import register_site_hook
from tenet.format.binding import verify_binding
from tenet.format.fingerprint import SIGN_FLOOR, build_fingerprint, verify_fingerprint
from tenet.format.io import read_file, write_file
from tenet.testing import tiny_loaded
from tests.format.test_binding import declared


def fixture_file(tmp_path, loaded):
    # Bind the tiny on-disk checkpoint, using benign random bases/vectors.
    root = tmp_path / 'base'
    root.mkdir(exist_ok=True)
    loaded.model.save_pretrained(root)
    loaded.tokenizer.save_pretrained(root)
    from tenet.format.binding import binding_from_snapshot
    actual = binding_from_snapshot(root)
    manifest = {'name': 'benign fingerprint fixture', 'binding': declared(actual, derivatives={
        'policy': 'fingerprint', 'tolerance': {'rel': 0.02, 'sign_agree': 0.95}}).model_dump(), 'ops': []}
    tensors = {}
    for kind, site in [('add', 'resid_post'), ('ablate', 'mlp_out'), ('head_add', 'attn_heads')]:
        roles = ['basis', 'alpha'] if kind == 'ablate' else ['vector', 'head_mask'] if kind == 'head_add' else ['vector']
        op = {'id': kind, 'kind': kind, 'site': site, 'layers': [1, 2],
              'tensors': {r: f'op.{kind}.{r}' for r in roles}, 'strength': {'unit': 'abs' if kind != 'ablate' else 'alpha'}}
        if kind == 'ablate':
            op['rank'] = 2
            tensors['op.ablate.basis'] = torch.eye(loaded.spec.d_model)[:2].repeat(2, 1, 1)
            tensors['op.ablate.alpha'] = torch.ones(2, 2)
        elif kind == 'head_add':
            tensors['op.head_add.vector'] = torch.ones(2, loaded.spec.n_heads, loaded.spec.head_dim)
            tensors['op.head_add.head_mask'] = torch.ones(2, loaded.spec.n_heads, dtype=torch.uint8)
        else:
            tensors['op.add.vector'] = torch.ones(2, loaded.spec.d_model)
        manifest['ops'].append(op)
    path = tmp_path / 'test.tenet.safetensors'
    write_file(path, manifest, tensors)
    tensors.update(build_fingerprint(loaded, read_file(path)))
    write_file(path, manifest, tensors)
    return read_file(path), actual, manifest, tensors


def test_same_model_passes_different_weights_fail_and_binding_runs_probes(tmp_path):
    loaded = tiny_loaded()
    file, actual, _, _ = fixture_file(tmp_path, loaded)
    assert verify_fingerprint(loaded, file) == []
    assert verify_binding(file, replace(actual, loaded=loaded)) == []
    changed = tiny_loaded(seed=7)
    assert 'fingerprint_relative_mismatch' in {f.code for f in verify_fingerprint(changed, file)}
    assert verify_binding(file, replace(actual, loaded=changed))


def test_changed_layer_site_and_tokenizer_fail(tmp_path):
    loaded = tiny_loaded()
    file, _, _, _ = fixture_file(tmp_path, loaded)
    moved = replace(file, manifest=file.manifest.model_copy(deep=True))
    moved.manifest.ops[0].layers = [0, 1]
    assert verify_fingerprint(loaded, moved)[0].code == 'fingerprint_layout_mismatch'
    moved.manifest.ops[0].layers = [1, 2]
    moved.manifest.ops[0].site = 'attn_out'
    assert verify_fingerprint(loaded, moved)[0].code == 'fingerprint_layout_mismatch'
    loaded.tokenizer.add_tokens(['benign-new-token'])
    assert verify_fingerprint(loaded, file)[0].code == 'fingerprint_tokenizer_mismatch'


# 1e-3 is ~0.5% of the tiny model's weight scale (int8-like drift). Coordinate
# error relative to ||c|| rejected it; relative to the residual norm it passes.
@pytest.mark.parametrize(('scale', 'passes'), [(1e-6, True), (1e-3, True), (0.1, False)])
def test_simulated_quantization_noise(tmp_path, scale, passes):
    loaded = tiny_loaded()
    file, _, _, _ = fixture_file(tmp_path, loaded)
    generator = torch.Generator().manual_seed(19)
    with torch.no_grad():
        for param in loaded.model.parameters():
            param.add_(torch.randn(param.shape, generator=generator) * scale)
    assert (verify_fingerprint(loaded, file) == []) is passes


def test_missing_nonfinite_probes_and_tolerance_fail_closed(tmp_path):
    loaded = tiny_loaded()
    file, _, manifest, tensors = fixture_file(tmp_path, loaded)
    path = tmp_path / 'modified.tenet.safetensors'
    del tensors['fp.coords.add']
    write_file(path, manifest, tensors)
    assert verify_fingerprint(loaded, read_file(path))[0].code == 'fingerprint_invalid'
    tensors['fp.coords.add'] = file.tensor('fp.coords.add') * float('nan')
    write_file(path, manifest, tensors)
    assert verify_fingerprint(loaded, read_file(path))[0].code == 'fingerprint_bad_tensor'
    assert verify_fingerprint(loaded, file, rel=float('nan'))[0].code == 'fingerprint_tolerance_required'
    file.manifest.binding.derivatives.tolerance = None
    assert verify_fingerprint(loaded, file)[0].code == 'fingerprint_tolerance_required'


def test_unsteered_enforcement_hook_cleanup_and_training_restore(tmp_path):
    loaded = tiny_loaded()
    file, _, _, _ = fixture_file(tmp_path, loaded)
    with register_site_hook(loaded, 'resid_post', 1, lambda t: t + 1):
        with pytest.raises(ValueError, match='unsteered'):
            build_fingerprint(loaded, file)
    loaded.model.train()
    build_fingerprint(loaded, file, probes=2)
    assert loaded.model.training
    assert all(not m._forward_hooks and not m._forward_pre_hooks for m in loaded.model.modules())
    with pytest.raises(ValueError, match='between 1 and 8'):
        build_fingerprint(loaded, file, probes=9)


def test_quantized_exact_and_listed_files_require_real_probe_evidence(tmp_path):
    loaded = tiny_loaded()
    file, actual, _, _ = fixture_file(tmp_path, loaded)
    for policy in ['exact', 'listed']:
        file.manifest.binding.derivatives.policy = policy
        if policy == 'listed':
            from tenet.format.manifest import Listed
            file.manifest.binding.derivatives.listed = [Listed(weights_digest=actual.weights_digest)]
        quant = replace(actual, loaded=loaded, quantized=True)
        assert verify_binding(file, quant) == []
        assert verify_binding(file, replace(quant, loaded=tiny_loaded(seed=8)))


def test_sign_agreement_counts_only_coordinates_above_the_norm_floor(tmp_path):
    loaded = tiny_loaded()
    file, _, manifest, tensors = fixture_file(tmp_path, loaded)
    original = tensors['fp.coords.add'].clone()
    ratio = (original.abs() / tensors['fp.resid_norms.add'][..., None]).flatten()
    assert ratio.min() < SIGN_FLOOR < ratio.max()
    path = tmp_path / 'sign.tenet.safetensors'
    def flipped(index):
        coords = original.clone()
        coords.flatten()[index] *= -1
        tensors['fp.coords.add'] = coords
        write_file(path, manifest, tensors)
        return [f.code for f in verify_fingerprint(loaded, read_file(path), rel=3.0, sign_agree=1.0)]
    # A flipped significant coordinate fails sign agreement while magnitude passes.
    assert flipped(ratio.argmax()) == ['fingerprint_sign_mismatch']
    # A near-zero coordinate's sign is noise and is not counted.
    assert flipped(ratio.argmin()) == []


def test_long_probe_is_refused_not_truncated(tmp_path):
    loaded = tiny_loaded()
    loaded.tokenizer.chat_template = 'benign filler ' * 40 + loaded.tokenizer.chat_template
    file, *_ = fixture_file(tmp_path, tiny_loaded())
    with pytest.raises(ValueError, match='longer than 64'):
        build_fingerprint(loaded, file)
    assert verify_fingerprint(loaded, file)[0].code == 'fingerprint_invalid'


def test_tokenizer_check_survives_flag_normalization(tmp_path):
    # Same vocabulary and encodings, different serialized form (as after a
    # transformers/tokenizers upgrade): not a tokenizer change.
    loaded = tiny_loaded()
    file, *_ = fixture_file(tmp_path, loaded)
    before = loaded.tokenizer.backend_tokenizer.to_str()
    loaded.tokenizer.backend_tokenizer.decoder = decoders.Sequence([decoders.ByteLevel()])
    assert loaded.tokenizer.backend_tokenizer.to_str() != before
    assert verify_fingerprint(loaded, file) == []


def test_norms_are_residual_norms_for_writer_and_head_sites(tmp_path):
    loaded = tiny_loaded()
    _, _, _, tensors = fixture_file(tmp_path, loaded)
    assert torch.equal(tensors['fp.resid_norms.add'], tensors['fp.resid_norms.ablate'])
    assert torch.equal(tensors['fp.resid_norms.add'], tensors['fp.resid_norms.head_add'])
