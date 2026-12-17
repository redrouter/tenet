"""Workspace CLI resolution without loading models or checkpoints."""

import json
import shlex

import pytest

from tenet.app.workspace import Workspace
from tenet.cli.main import main
from tenet.concepts import load_concept
from tenet.concepts.io import dumps
from tenet.concepts.workspace import extraction_paths, output_path


def test_method_listing_declares_registered_row_requirements(capsys):
    from tenet.extract.pipeline import methods

    assert main(["extract", "--list", "--json"]) == 0
    listing = json.loads(capsys.readouterr().out)["data"]
    assert {m["name"]: m["needs_rows"] for m in listing} == {n: m.needs_rows for n, m in methods().items()}


@pytest.mark.parametrize('source', ['explicit', 'workspace_env', 'runs_env', 'cwd'])
def test_extract_and_recover_workspace_defaults(tmp_path, monkeypatch, capsys, source):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv('TENET_WORKSPACE_DIR', raising=False)
    monkeypatch.delenv('TENET_RUNS_DIR', raising=False)
    root = tmp_path / ('chosen folder' if source == 'explicit' else 'workspace')
    extra = ['--workspace', str(root)] if source == 'explicit' else []
    if source == 'workspace_env':
        monkeypatch.setenv('TENET_WORKSPACE_DIR', str(root))
        monkeypatch.setenv('TENET_RUNS_DIR', str(tmp_path / 'ignored'))
    if source == 'runs_env':
        monkeypatch.setenv('TENET_RUNS_DIR', str(tmp_path / 'runs'))
        root = tmp_path / 'runs' / 'workspace'
    concept = load_concept('uppercase').model_copy(update={'name': 'garden'})
    Workspace(root).save('concepts', 'garden.json', dumps(concept).encode())
    calls = []

    def extract(concept, method, loaded, output, **kwargs):
        calls.append((concept, output, kwargs['command']))
        return {'path': output, 'behavior_digest': 'synthetic-test', 'warnings': []}

    def recover(base, edited, output, **kwargs):
        calls.append((base, output, kwargs['command']))
        return {'path': output, 'status': 'test', 'writers': []}

    monkeypatch.setattr('tenet.cli.commands.extract._load', lambda *a: object())
    monkeypatch.setattr('tenet.extract.pipeline.extract', extract)
    monkeypatch.setattr('tenet.extract.weightdiff.recover_file', recover)
    assert main(['extract', '--concept', 'garden', '--method', 'diff_means', '--model', 'test',
                 '--out', 'garden.tenet.safetensors', '--json', *extra]) == 0
    assert calls[-1][:2] == (str(root / 'concepts/garden.json'), str(root / 'files/garden.tenet.safetensors'))
    assert main(['recover', '--base', 'base folder', '--edited', 'edited folder',
                 '--out', 'recovered.tenet.safetensors', '--json', *extra]) == 0
    assert calls[-1][:2] == ('base folder', str(root / 'files/recovered.tenet.safetensors'))
    assert shlex.split(calls[-1][2])[3] == 'base folder'
    for _, _, command in calls:
        assert shlex.split(command)[-2:] == ["--workspace", str(root)]
    assert json.loads(capsys.readouterr().out.splitlines()[-1])['ok']


def test_explicit_paths_bundled_priority_and_symlinks(tmp_path):
    workspace = Workspace(tmp_path / 'workspace')
    assert extraction_paths('uppercase', './explicit.tenet.safetensors', workspace.root) == (
        'uppercase', './explicit.tenet.safetensors')
    assert extraction_paths('./concept.json', '/tmp/output.tenet.safetensors', workspace.root) == (
        './concept.json', '/tmp/output.tenet.safetensors')
    target = workspace.path('files', 'linked.tenet.safetensors')
    target.parent.mkdir(parents=True)
    target.symlink_to(tmp_path / 'outside')
    with pytest.raises(ValueError, match='symlink'):
        output_path(target.name, workspace.root)
    assert not (tmp_path / 'outside').exists()


def test_missing_concept_precedes_model_load(tmp_path, monkeypatch):
    def forbidden(*args):
        pytest.fail('model loaded before concept validation')
    monkeypatch.setattr('tenet.cli.commands.extract._load', forbidden)
    assert main(['extract', '--concept', 'missing', '--method', 'diff_means', '--model', 'test',
                 '--out', 'out.tenet.safetensors', '--workspace', str(tmp_path)]) != 0
    assert not (tmp_path / 'files').exists()


@pytest.mark.parametrize('name', ['bad name.tenet.safetensors', '.hidden.tenet.safetensors', 'linked.tenet.safetensors'])
def test_recover_invalid_output_is_usage_error(tmp_path, monkeypatch, capsys, name):
    def forbidden(*args, **kwargs):
        pytest.fail('checkpoints read before output validation')
    monkeypatch.setattr('tenet.extract.weightdiff.recover_file', forbidden)
    files = tmp_path / 'files'
    files.mkdir()
    (files / 'linked.tenet.safetensors').symlink_to(tmp_path / 'outside')
    assert main(['recover', '--base', 'base', '--edited', 'edited', '--out', name,
                 '--workspace', str(tmp_path), '--json']) == 2
    assert json.loads(capsys.readouterr().out)['error']['code'] == 'usage'


@pytest.mark.parametrize('command', ['extract', 'recover'])
def test_output_help_explains_bare_names(command, capsys):
    assert main([command, '--help']) == 0
    assert 'bare filename goes in <workspace>/files' in ' '.join(capsys.readouterr().out.split())


@pytest.mark.parametrize('command', ['extract', 'recover'])
def test_success_prints_resolved_output(tmp_path, monkeypatch, capsys, command):
    output = str(tmp_path / 'files/out.tenet.safetensors')
    monkeypatch.setattr('tenet.cli.commands.extract._load', lambda *a: object())
    monkeypatch.setattr('tenet.extract.pipeline.extract', lambda *a, **k: {
        'path': a[3], 'behavior_digest': 'synthetic-test', 'warnings': []})
    monkeypatch.setattr('tenet.extract.weightdiff.recover_file', lambda *a, **k: {
        'path': a[2], 'status': 'test', 'writers': []})
    options = (['--concept', 'uppercase', '--method', 'diff_means', '--model', 'test']
               if command == 'extract' else ['--base', 'base', '--edited', 'edited'])
    assert main([command, *options, '--out', 'out.tenet.safetensors', '--workspace', str(tmp_path)]) == 0
    assert 'Wrote ' + output in capsys.readouterr().out


@pytest.mark.parametrize('case,code,exit_code', [('suffix', 'usage', 2),
                                               ('exists', 'output_exists', 3),
                                               ('identical', 'no_difference', 3)])
def test_recover_preserves_error_codes(tmp_path, capsys, case, code, exit_code):
    from tenet.testing import tiny_loaded

    out = tmp_path / ('bad.bin' if case == 'suffix' else 'out.tenet.safetensors')
    base = tmp_path / 'base'
    if case == 'exists':
        out.touch()
    if case == 'identical':
        loaded = tiny_loaded()
        loaded.model.save_pretrained(base)
        loaded.tokenizer.save_pretrained(base)
    assert main(['recover', '--base', str(base), '--edited', str(base),
                 '--out', str(out), '--json']) == exit_code
    assert json.loads(capsys.readouterr().out)['error']['code'] == code
