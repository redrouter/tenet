"""Byte-definition tests use benign generated files, never checkpoint downloads."""
import hashlib
import json
import os
import time
from dataclasses import replace
from types import SimpleNamespace

import pytest
from transformers import AutoTokenizer

from tenet.format.binding import (
    _file_hash,
    actual_binding,
    binding_from_repository,
    binding_from_snapshot,
    sha256,
    verify_binding,
    weights_digest,
)
from tenet.format.manifest import Binding
from tenet.testing import tiny_loaded


def snapshot(tmp_path):
    loaded = tiny_loaded()
    loaded.model.save_pretrained(tmp_path)
    loaded.tokenizer.save_pretrained(tmp_path)
    return loaded, binding_from_snapshot(tmp_path, cache_path=tmp_path / 'hashes.sqlite')


def declared(actual, **kwargs):
    values = {key: getattr(actual, key) for key in Binding.model_fields if hasattr(actual, key)}
    values.update(kwargs)
    return Binding(**values)


def test_sorted_lines_and_empty_weights():
    files = {'z.bin': hashlib.sha256(b'z').hexdigest(), 'a.safetensors': hashlib.sha256(b'a').hexdigest()}
    expected = hashlib.sha256(''.join(f'{p}\t{files[p]}\n' for p in sorted(files)).encode()).hexdigest()
    assert weights_digest(files) == 'sha256:' + expected
    with pytest.raises(ValueError, match='no weight'):
        weights_digest({})
    with pytest.raises(ValueError, match='bare SHA'):
        weights_digest({'a': 'sha256:' + files['z.bin']})


def test_snapshot_and_cache_invalidation(tmp_path, monkeypatch):
    _, actual = snapshot(tmp_path)
    files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in tmp_path.glob('*.safetensors')}
    assert actual.weights_digest == weights_digest(files)
    assert actual.tokenizer_digest == sha256((tmp_path / 'tokenizer.json').read_bytes())
    assert verify_binding(declared(actual), actual) == []
    # Warm cache avoids rehashing files. Rewriting same-size bytes invalidates it.
    original = hashlib.file_digest
    def no_hash(*args):
        raise AssertionError('cache miss')
    monkeypatch.setattr(hashlib, 'file_digest', no_hash)
    assert binding_from_snapshot(tmp_path, cache_path=tmp_path / 'hashes.sqlite') == actual
    monkeypatch.setattr(hashlib, 'file_digest', original)
    path = tmp_path / 'model.safetensors'
    path.write_bytes(b'x' * path.stat().st_size)
    assert binding_from_snapshot(tmp_path, cache_path=tmp_path / 'hashes.sqlite').weights_digest != actual.weights_digest


def test_cache_blob_names_and_non_lfs_symlinks(tmp_path):
    _, original = snapshot(tmp_path)
    blobs = tmp_path / 'blobs'
    blobs.mkdir()
    path = tmp_path / 'model.safetensors'
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    path.rename(blobs / digest)
    path.symlink_to(blobs / digest)
    # A blob filename supplies the SHA; reading it is unnecessary.
    (blobs / digest).write_bytes(b'benign stand-in')
    assert binding_from_snapshot(tmp_path).weights_digest == original.weights_digest
    path.unlink()
    (blobs / digest).rename(blobs / 'git-sha1-not-sha256')
    path.symlink_to(blobs / 'git-sha1-not-sha256')
    assert binding_from_snapshot(tmp_path).weights_digest == weights_digest({'model.safetensors': hashlib.sha256(b'benign stand-in').hexdigest()})


def test_policy_checks_and_quantized_probe_requirement(tmp_path):
    _, actual = snapshot(tmp_path)
    other = replace(actual, weights_digest=sha256(b'other benign checkpoint'))
    assert [f.code for f in verify_binding(declared(actual), other)] == ['binding_weights_mismatch']
    listed = declared(actual, derivatives={'policy': 'listed', 'listed': [{'weights_digest': other.weights_digest}]})
    assert verify_binding(listed, other) == []
    # Listing derivatives widens the exact binding; the declared base still loads.
    assert verify_binding(listed, actual) == []
    third = replace(actual, weights_digest=sha256(b'unlisted benign checkpoint'))
    assert verify_binding(listed, third)[0].code == 'binding_weights_mismatch'
    fp = declared(actual, derivatives={'policy': 'fingerprint', 'tolerance': {'rel': 0.01, 'sign_agree': 0.99}})
    assert verify_binding(fp, other)[0].code == 'binding_fingerprint_required'
    assert verify_binding(fp, replace(other, fingerprint_findings=())) == []
    quant = replace(actual, quantized=True)
    assert verify_binding(declared(actual), quant)[0].code == 'binding_fingerprint_required'
    assert verify_binding(declared(actual), replace(quant, fingerprint_findings=())) == []
    for key, value in [('tokenizer_digest', sha256(b'changed')), ('chat_template_digest', None),
                       ('architecture', 'Other'), ('model_family', 'other'),
                       ('dims', actual.dims.model_copy(update={'n_layers': 99}))]:
        findings = verify_binding(fp, replace(other, fingerprint_findings=(), **{key: value}))
        assert findings[0].code == f'binding_{key}_mismatch'


def test_actual_binding_uses_local_checkpoint_and_runtime_template(tmp_path):
    loaded, actual = snapshot(tmp_path)
    loaded.model.config._name_or_path = str(tmp_path)
    loaded.tokenizer.name_or_path = str(tmp_path)
    assert actual_binding(loaded).weights_digest == actual.weights_digest
    loaded.tokenizer.chat_template += ' '
    assert actual_binding(loaded).chat_template_digest != actual.chat_template_digest
    loaded.tokenizer.chat_template = None
    assert actual_binding(loaded).chat_template_digest is None
    # Arbitrary local directories carry no invented source revision.
    assert actual_binding(loaded).source.revision == actual_binding(loaded).source.hf_repo == ''
    loaded.tokenizer.add_tokens(['benign-new-token'])
    with pytest.raises(ValueError, match='vocabulary differs'):
        actual_binding(loaded)


def test_actual_binding_accepts_added_tokens_the_snapshot_declares(tmp_path, monkeypatch):
    # Qwen3.5-4B's tokenizer_config.json declares added tokens that tokenizer.json lacks,
    # and transformers adds them at load. That is the snapshot, not an in-memory edit.
    loaded, actual = snapshot(tmp_path)
    config = json.loads((tmp_path / 'tokenizer_config.json').read_text())
    index = str(len(loaded.tokenizer))
    config.setdefault('added_tokens_decoder', {})[index] = {
        'content': '<|benign_extra|>', 'lstrip': False, 'normalized': False, 'rstrip': False,
        'single_word': False, 'special': True}
    (tmp_path / 'tokenizer_config.json').write_text(json.dumps(config))
    loaded.tokenizer = AutoTokenizer.from_pretrained(tmp_path)
    assert loaded.tokenizer.convert_tokens_to_ids('<|benign_extra|>') == int(index)
    loaded.model.config._name_or_path = str(tmp_path)
    current = actual_binding(loaded)
    assert current.tokenizer_digest != actual.tokenizer_digest
    assert current.tokenizer_digest == binding_from_snapshot(tmp_path).tokenizer_digest
    assert [f.code for f in verify_binding(declared(actual), current)] == ['binding_tokenizer_digest_mismatch']
    import huggingface_hub as hub
    entries = [SimpleNamespace(rfilename=p.name, lfs={'sha256': hashlib.sha256(p.read_bytes()).hexdigest()})
               for p in tmp_path.iterdir() if p.is_file()]
    monkeypatch.setattr(hub.HfApi, 'model_info', lambda *a, **kw: SimpleNamespace(sha='r', siblings=entries))
    monkeypatch.setattr(hub, 'hf_hub_download', lambda repo, name, revision: str(tmp_path / name))
    assert binding_from_repository('fixture/repo', 'r').tokenizer_digest == current.tokenizer_digest
    # Changing content or the special flag must also change identity with identical tokenizer.json.
    for field, value in [('content', '<|another_benign_extra|>'), ('special', False)]:
        changed = json.loads(json.dumps(config))
        changed['added_tokens_decoder'][index][field] = value
        (tmp_path / 'tokenizer_config.json').write_text(json.dumps(changed))
        assert binding_from_snapshot(tmp_path).tokenizer_digest != current.tokenizer_digest
    (tmp_path / 'tokenizer_config.json').write_text(json.dumps(config))
    loaded.tokenizer.add_tokens(['benign-new-token'])
    with pytest.raises(ValueError, match='vocabulary differs'):
        actual_binding(loaded)


def test_actual_binding_accepts_transformers_flag_normalization(tmp_path):
    # Qwen2Tokenizer rewrites ByteLevel flags at load, as on the real Qwen3 bases.
    sha = 'c' * 40
    root = tmp_path / 'models--benign--tiny' / 'snapshots' / sha
    root.mkdir(parents=True)
    loaded, _ = snapshot(root)
    data = json.loads((root / 'tokenizer.json').read_text())
    data['decoder'] = {'type': 'ByteLevel', 'add_prefix_space': False, 'trim_offsets': False, 'use_regex': False}
    (root / 'tokenizer.json').write_text(json.dumps(data))
    config = json.loads((root / 'tokenizer_config.json').read_text())
    (root / 'tokenizer_config.json').write_text(json.dumps({**config, 'tokenizer_class': 'Qwen2Tokenizer'}))
    loaded.tokenizer = AutoTokenizer.from_pretrained(root)
    assert json.loads(loaded.tokenizer.backend_tokenizer.to_str())['decoder'] != data['decoder']
    loaded.model.config._name_or_path = str(root)
    result = actual_binding(loaded)
    assert result.tokenizer_digest == sha256((root / 'tokenizer.json').read_bytes())
    assert (result.source.hf_repo, result.source.revision) == ('benign/tiny', sha)


def test_hash_survives_atime_update(tmp_path):
    path = tmp_path / 'model.safetensors'
    path.write_bytes(b'benign bytes')
    now = time.time()
    os.utime(path, (now - 3600, now - 60))
    assert _file_hash(path, tmp_path / 'hashes.sqlite') == hashlib.sha256(b'benign bytes').hexdigest()


def test_weight_set_is_the_loaded_safetensors_on_both_paths(tmp_path, monkeypatch):
    _, single = snapshot(tmp_path)
    for extra in ['pytorch_model.bin', 'training_args.bin', 'original/consolidated.00.pth', 'm.Q4.gguf']:
        (tmp_path / extra).parent.mkdir(exist_ok=True)
        (tmp_path / extra).write_bytes(b'benign extra')
    assert binding_from_snapshot(tmp_path, cache_path=tmp_path / 'h.sqlite').weights_digest == single.weights_digest
    (tmp_path / 'model.safetensors').rename(tmp_path / 'model-00001-of-00001.safetensors')
    (tmp_path / 'stray.safetensors').write_bytes(b'benign unindexed')
    index = {'weight_map': {'a': 'model-00001-of-00001.safetensors', 'b': 'model-00001-of-00001.safetensors'}}
    (tmp_path / 'model.safetensors.index.json').write_text(json.dumps(index))
    local = binding_from_snapshot(tmp_path, cache_path=tmp_path / 'h.sqlite')
    digest = hashlib.sha256((tmp_path / 'model-00001-of-00001.safetensors').read_bytes()).hexdigest()
    assert local.weights_digest == weights_digest({'model-00001-of-00001.safetensors': digest})
    import huggingface_hub as hub
    names = [p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob('*') if p.is_file()]
    entries = [SimpleNamespace(rfilename=n, lfs={'sha256': hashlib.sha256((tmp_path / n).read_bytes()).hexdigest()}
                               if n.endswith(('.bin', '.pth', '.gguf', '.safetensors')) else None) for n in names]
    monkeypatch.setattr(hub.HfApi, 'model_info', lambda *a, **kw: SimpleNamespace(sha='r', siblings=entries))
    monkeypatch.setattr(hub, 'hf_hub_download', lambda repo, name, revision: str(tmp_path / name))
    assert binding_from_repository('fixture/repo', 'r').weights_digest == local.weights_digest
    (tmp_path / 'model.safetensors.index.json').unlink()
    with pytest.raises(ValueError, match='only safetensors'):
        binding_from_snapshot(tmp_path, cache_path=tmp_path / 'h.sqlite')


def test_repository_metadata_never_downloads_weights(tmp_path, monkeypatch):
    _, local = snapshot(tmp_path)
    import huggingface_hub as hub
    entries = []
    for name in ['model.safetensors', 'tokenizer.json', 'config.json', 'tokenizer_config.json']:
        digest = hashlib.sha256((tmp_path / name).read_bytes()).hexdigest()
        entries.append(SimpleNamespace(rfilename=name, lfs=SimpleNamespace(sha256=digest) if name.endswith(('.safetensors', 'tokenizer.json')) else None))
    monkeypatch.setattr(hub.HfApi, 'model_info', lambda *a, **kw: SimpleNamespace(sha='fixture-revision', siblings=entries))
    requested = []
    def download(repo, name, revision):
        requested.append(name)
        assert name in ('config.json', 'tokenizer.json', 'tokenizer_config.json')
        return str(tmp_path / name)
    monkeypatch.setattr(hub, 'hf_hub_download', download)
    result = binding_from_repository('fixture/repo', 'fixture-revision')
    assert result.weights_digest == local.weights_digest
    assert result.tokenizer_digest == local.tokenizer_digest
    assert result.chat_template_digest == local.chat_template_digest
    assert requested == ['config.json', 'tokenizer.json', 'tokenizer_config.json', 'tokenizer_config.json']
    entries[0].lfs = None
    with pytest.raises(ValueError, match='no LFS'):
        binding_from_repository('fixture/repo', 'fixture-revision')


@pytest.mark.skipif(os.environ.get('TENET_RUN_NETWORK_TESTS') != '1', reason='network metadata test; opt in with TENET_RUN_NETWORK_TESTS=1')
def test_qwen_pinned_metadata_worked_example():
    # Recorded worked example, not invented fixture hashes. No weights downloaded.
    result = binding_from_repository('Qwen/Qwen3-1.7B', '70d244cc86ccca08cf5af4e1e306ecf908b1ad5e')
    assert result.weights_digest == 'sha256:0692f75e0c2663acf8c864f862d484a1ac8f02a9f6853c091c4fb6e9bfc9896c'
    assert result.tokenizer_digest == 'sha256:aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4'
    assert result.chat_template_digest == 'sha256:a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8'


def test_snapshot_without_tokenizer_json_is_refused(tmp_path):
    snapshot(tmp_path)
    (tmp_path / 'tokenizer.json').unlink()
    from tenet.format.errors import TenetFormatError
    with pytest.raises(TenetFormatError, match='tokenizer fallback is reserved') as exc:
        binding_from_snapshot(tmp_path, cache_path=tmp_path / 'hashes.sqlite')
    assert exc.value.code == 'tokenizer_required'


def test_repository_without_tokenizer_json_is_refused(monkeypatch):
    import huggingface_hub as hub

    from tenet.format.errors import TenetFormatError
    monkeypatch.setattr(hub.HfApi, 'model_info', lambda *a, **kw: SimpleNamespace(siblings=[]))
    def unexpected_download(*a, **kw):
        pytest.fail('missing tokenizer must be refused before any download')
    monkeypatch.setattr(hub, 'hf_hub_download', unexpected_download)
    with pytest.raises(TenetFormatError, match='tokenizer fallback is reserved') as exc:
        binding_from_repository('fixture/repo', 'fixture-revision')
    assert exc.value.code == 'tokenizer_required'
