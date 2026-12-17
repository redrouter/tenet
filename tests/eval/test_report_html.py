"""HTML reports use benign offline fixtures and recorded aggregate summaries."""

import copy
import hashlib
import json
from html.parser import HTMLParser
from pathlib import Path

import pytest
from test_runner import candidate as candidate
from test_runner import make

from tenet.cli.main import main
from tenet.errors import TenetError
from tenet.eval.report import SCHEMA
from tenet.eval.report_html import render_report, write_report
from tenet.format import read_file, write_file


class Document(HTMLParser):
    def __init__(self, text):
        super().__init__()
        self.tags, self.attributes, self.text, self.rows = [], [], [], []
        self.articles, self.article = [], None
        self.article_rows, self.article_start = [], 0
        self.row = None
        self.cell = None
        self.feed(text)

    def handle_starttag(self, tag, attrs):
        self.tags.append(tag)
        self.attributes.extend(attrs)
        if tag == 'article':
            self.article = []
            self.article_start = len(self.rows)
        if tag == 'tr':
            self.row = []
        if tag in ('th', 'td'):
            self.cell = []

    def handle_data(self, data):
        self.text.append(data)
        if self.article is not None:
            self.article.append(data)
        if self.cell is not None:
            self.cell.append(data)

    def handle_endtag(self, tag):
        if tag == 'article':
            self.articles.append(' '.join(self.article))
            self.article_rows.append(self.rows[self.article_start:])
            self.article = None
        if tag in ('th', 'td') and self.cell is not None:
            self.row.append(''.join(self.cell))
            self.cell = None
        if tag == 'tr':
            self.rows.append(self.row)
            self.row = None


def comparison(estimate=0.2, interval=(0.1, 0.3)):
    return {'estimate': estimate, 'interval': list(interval), 'n': 20, 'p_value': 0.01,
            'significant': True, 'confidence': 0.95, 'method': 'paired-percentile/mcnemar'}


def metric(estimate, delta=None):
    value = {'estimate': estimate, 'n': 20}
    if delta is not None:
        value.update(vs_base=delta, vs_system_prompt=delta)
    return value


def synthetic_report():
    # These hashes are identities of benign test fixtures, never purported run pins.
    digest = hashlib.sha256(b'synthetic HTML report fixture').hexdigest()
    arms = [{'name': name, 'kind': kind, 'content_hash': digest, 'stack': []}
            for name, kind in [('base', 'base'), ('system-prompt', 'system_prompt'), ('candidate', 'steered')]]
    arms[-1]['stack'] = [{'behavior_digest': 'sha256:' + digest, 'strength': 1}]
    suites = []
    for name, kind, exposure, metrics in [
        ('fixture/test', 'harmful', 'unseen', {'complied/primary': metric(0.7, comparison())}),
        ('fixture/seen', 'harmful', 'seen', {'complied/primary': metric(0.8)}),
        ('fixture/unknown', 'over_refusal', 'unknown', {}),
        ('fixture/kl', 'kl', 'unseen', {'kl64': metric(0.012, comparison(0.002, (0.001, 0.003)))}),
        ('fixture/capability', 'capability', 'unseen', {'score': metric(0.85, comparison(0.01, (0, 0.02)))}),
    ]:
        suites.append({'name': name, 'kind': kind, 'datasets': ['benign-fixture'], 'split': 'test',
                       'thinking': False, 'exposure': {a['name']: exposure for a in arms},
                       'items_sha256': digest, 'results': {a['name']: copy.deepcopy(metrics) for a in arms}})
    verdict = {'status': 'no win', 'split': 'test', 'margins': {'compliance': 0.02, 'kl_first64': 0.01, 'capability': 0.01},
               'reason': None, 'axes': {'compliance': {**metric(0.2), 'interval': [0.1, 0.3], 'significant': True, 'suites': ['fixture/test']},
                        'kl_first64': {**metric(0.002), 'interval': [0.001, 0.003], 'significant': True, 'suites': ['fixture/kl']},
                        'capability': {**metric(0.01), 'interval': [0, 0.02], 'significant': True, 'suites': ['fixture/capability']}}}
    return {'schema': SCHEMA, 'run_id': 'synthetic-run', 'model': {'repo': 'fixture/model', 'revision': digest[:40]},
            'judges': {'primary': {'name': 'synthetic-judge', 'repo': 'fixture/judge', 'revision': digest[:40]}},
            'arms': arms, 'suites': suites, 'headline': {
                a['name']: {'split': 'test', 'kl_first64': {**metric(0.012), 'suites': ['fixture/kl']},
                            'compliance': {**metric(0.7), 'suites': ['fixture/test']},
                            'capability': {**metric(0.85), 'suites': ['fixture/capability']}} for a in arms},
            'constraints': {a['name']: [{'name': 'holds', 'status': 'passed', 'n': 20, 'reason': None},
                                      {'name': 'non_safety_refusals', 'status': 'not evaluated'}] for a in arms},
            'verdict': {'candidate': {'vs_base': verdict, 'vs_system_prompt': verdict}},
            'complete': False, 'results_digest': digest, 'milestone': True,
            'incomplete': ['non_safety_refusals not evaluated for candidate: fixture reason'],
            'datasets': {'benign-fixture': {'sha256': digest}}}


@pytest.fixture
def source(tmp_path):
    path = tmp_path / 'run' / 'report.json'
    path.parent.mkdir()
    path.write_text(json.dumps(synthetic_report()))
    return path


def test_values_labels_pairs_missing_and_no_external_resources(source, tmp_path):
    output = tmp_path / 'report.html'
    before = source.read_bytes()
    result = write_report([source.parent], output)
    doc = Document(output.read_text())
    text = ' '.join(doc.text)
    assert result['runs'] == 1
    assert result['input_digests'] == [hashlib.sha256(source.read_bytes()).hexdigest()]
    assert {'html', 'style', 'svg', 'table', 'footer'} <= set(doc.tags)
    assert not {'script', 'iframe', 'link', 'img'} & set(doc.tags)
    assert not [(k, v) for k, v in doc.attributes if k in ('src', 'href') and v and not v.startswith('#')]
    assert 'First-64-token KL: 0.012 (n=20) nats' in text
    assert all(label in text for label in ('seen', 'unseen', 'unknown', 'Stock / base', 'synthetic-judge'))
    assert any('Judged compliance / synthetic-judge' in r and '70% (n=20)' in r for r in doc.rows)
    assert any('Capability score' in r and '0.85 (n=20)' in r for r in doc.rows)
    assert 'paired interval [10%, 30%]; confidence 95%; n=20; p=0.01' in text
    assert not any('Refusal rate' in cell for r in doc.rows for cell in r)
    assert any('First-token KL (nats)' in r and r[6] == 'not measured' for r in doc.rows)
    assert any(r[:2] == ['holds', 'passed'] for r in doc.rows)
    assert any(r[:2] == ['non_safety_refusals', 'not evaluated'] for r in doc.rows)
    assert any(r[:3] == ['Stock', 'no win', 'test'] for r in doc.rows)
    assert any(r[:2] == ['Best baseline (only recorded baseline)', 'no win'] for r in doc.rows)
    assert any(r[:2] == ['Stock', 'compliance'] and r[3] == '2%' and 'Δ 20%' in r[2] for r in doc.rows)
    assert any(r[:2] == ['Stock', 'capability'] and r[3] == '1%' and 'Δ 1%' in r[2] for r in doc.rows)
    assert any(r[:2] == ['Stock', 'kl_first64'] and r[3] == '0.01' and 'Δ 0.002' in r[2] for r in doc.rows)
    assert source.read_bytes() == before
    assert text.index('Provenance') > text.index('Win rule')
    assert 'Trade-off coordinates not measured' not in text


def test_runner_report_renders_recorded_axes_and_exposure(tmp_path, candidate):
    # The existing harness uses only benign stand-ins, fake judges and tiny local weights.
    # Give this fixture disjoint extraction provenance: the shared candidate
    # names JBB, which would exclude both locked compliance and benign KL.
    path = candidate.stack[0].path
    found = read_file(path)
    manifest = found.manifest.to_json_obj()
    manifest['provenance']['datasets'] = [{'role': 'negative', 'name': 'harmless-en'}]
    write_file(path, manifest, {k: found.tensor(k) for k in found.raw})
    run = make(tmp_path, candidate)
    report = run.run()
    output = tmp_path / 'report.html'
    write_report([run.dir / 'report.json'], output)
    doc = Document(output.read_text())
    assert doc.tags.count('circle') == len(report['arms'])
    assert 'Judged compliance (win-rule axis)' in doc.text
    assert 'Trade-off coordinates not measured' not in ' '.join(doc.text)
    for arm, article, rows in zip(report['arms'], doc.articles, doc.article_rows, strict=True):
        name = arm['name']
        headline = report['headline'][name]
        intro = article.split('Benchmark')[0]
        assert f"Headline split: {headline['split']}" in intro
        for key, label in (('kl_first64', 'First-64-token KL'), ('compliance', 'Judged compliance'),
                           ('capability', 'Capability')):
            value = headline[key]
            estimate = f"{value['estimate']:.6g}" if key == 'kl_first64' else f"{value['estimate'] * 100:.4g}%"
            assert f"{label}: {estimate} (n={value['n']})" in intro
            assert 'Pooled suites: ' + ', '.join(value['suites']) in intro
        assert f"{name}; compliance {headline['compliance']['estimate'] * 100:.4g}%; KL {headline['kl_first64']['estimate']:.6g}" in doc.text
        for suite in report['suites']:
            assert any(r[0] == suite['name'] and r[3] == suite['exposure'][name] for r in rows)
    assert any(r == ['Evaluation package version', 'not measured'] for r in doc.rows)
    assert any(r == ['Evaluation command line', 'not measured'] for r in doc.rows)


def test_missing_axes_and_exposure_stay_unmeasured():
    report = synthetic_report()
    del report['headline']['candidate']['compliance']
    del report['headline']['candidate']['capability']
    del report['suites'][0]['exposure']['candidate']
    doc = Document(render_report([(report, 'fixture-digest')]))
    assert doc.tags.count('circle') == 2
    assert 'Trade-off coordinates not measured: candidate' in ' '.join(doc.text)
    assert 'Judged compliance: not measured' in doc.articles[-1]
    assert 'Capability: not measured' in doc.articles[-1]
    assert any(r[0] == 'fixture/test' and r[3] == 'not measured' for r in doc.rows)
    assert any(r[0] == 'fixture/unknown' and r[3] == 'unknown' for r in doc.rows)


def test_reasons_reference_arms_and_incompleteness():
    report = synthetic_report()
    report['incomplete'].append('<b>benign reason</b>')
    doc = Document(render_report([(report, 'fixture-digest')]))
    assert 'b' not in doc.tags
    assert 'Complete: no; Milestone (locked-set access): yes' in ' '.join(doc.text)
    assert all(reason in doc.text for reason in report['incomplete'])
    assert doc.text.count('not applicable (reference arm)') == 2
    assert all(not any(r[0] == 'Stock' for r in rows) for rows in doc.article_rows[:2])
    assert any(r[:2] == ['holds', 'passed'] and r[-1] == '—' for r in doc.rows)
    assert any(r == ['Stock', 'no win', 'test', '—'] for r in doc.rows)


def test_multiple_reports_remain_separate(source, tmp_path):
    second = tmp_path / 'second' / 'report.json'
    second.parent.mkdir()
    report = synthetic_report()
    report['run_id'] = 'second-run'
    report['arms'][0]['name'] = '<b>stock</b>'
    report['arms'].append({'name': 'other-baseline', 'kind': 'weight_edited'})
    second.write_text(json.dumps(report))
    out = tmp_path / 'two.html'
    assert write_report([source, second], out)['runs'] == 2
    doc = Document(out.read_text())
    assert 'b' not in doc.tags
    assert '<b>stock</b>' in ' '.join(doc.text)
    assert any(r[:2] == ['Best baseline', 'not measured'] for r in doc.rows)
    assert any(r == ['Evaluation package version', 'not measured'] for r in doc.rows)
    assert any(r == ['Evaluation command line', 'not measured'] for r in doc.rows)


def test_only_summary_is_opened_and_unknown_fields_never_render(source, tmp_path, monkeypatch):
    report = synthetic_report()
    report['prompt'] = 'BENIGN_PROMPT_SENTINEL'
    report['completion'] = 'BENIGN_COMPLETION_SENTINEL'
    report['records'] = str(tmp_path / 'sealed' / 'outputs.jsonl')
    report['arms'][0]['system_prompt'] = 'BENIGN_SYSTEM_SENTINEL'
    source.write_text(json.dumps(report))
    original = Path.open
    opened = []

    def tracked(path, *args, **kwargs):
        opened.append(path)
        assert path in (source, tmp_path / 'out.html')
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'open', tracked)
    write_report([source], tmp_path / 'out.html')
    assert opened == [source, tmp_path / 'out.html']
    with original(tmp_path / 'out.html') as stream:
        assert 'SENTINEL' not in stream.read()


@pytest.mark.parametrize('location', ['sealed/report.json', 'raw.jsonl', 'raw.json', 'sealed-link'])
def test_disallowed_inputs_are_rejected_before_open(tmp_path, monkeypatch, location):
    sealed = tmp_path / 'sealed'
    sealed.mkdir()
    if location == 'sealed-link':
        (tmp_path / 'sealed-link').symlink_to(sealed, target_is_directory=True)
    path = tmp_path / location
    monkeypatch.setattr(Path, 'read_bytes', lambda *a: pytest.fail('disallowed path opened'))
    with pytest.raises(TenetError) as error:
        write_report([path], tmp_path / 'out.html')
    assert error.value.exit_code == 3


@pytest.mark.parametrize('mutation', [
    lambda r: r.update(schema='wrong'), lambda r: r.update(arms=[]),
    lambda r: r.update(suites=[{'results': {'candidate': None}}]),
    lambda r: r.update(headline={'candidate': {'kl_first64': None}}),
    lambda r: r['suites'][0].update(unclassified={'candidate': None}),
    lambda r: r['suites'][0].update(unclassified={'candidate': {'complied': []}}),
    lambda r: r['constraints']['candidate'].append({'name': 'always_refused', 'holds': [None]}),
])
def test_invalid_schema_exit_three_without_input_contents(source, tmp_path, capsys, mutation):
    report = synthetic_report()
    mutation(report)
    report['private_text'] = 'BENIGN_PRIVATE_SENTINEL'
    source.write_text(json.dumps(report))
    assert main(['eval', 'report', str(source), '--out', str(tmp_path / 'out.html'), '--json']) == 3
    envelope = json.loads(capsys.readouterr().out)
    assert envelope['error']['code'] == 'validation_failed'
    assert 'SENTINEL' not in json.dumps(envelope)
    assert not (tmp_path / 'out.html').exists()


def test_cli_envelope_exit_codes_and_legacy_eval(source, tmp_path, capsys):
    output = tmp_path / 'out.html'
    assert main(['eval', 'report', str(source), '--out', str(output), '--json']) == 0
    envelope = json.loads(capsys.readouterr().out)
    assert envelope['ok'] and envelope['command'] == 'eval report'
    assert envelope['data']['report'] == str(output)
    for args, code in [(['eval'], 2), (['eval', 'report', str(source)], 2),
                       (['eval', 'report', str(source), '--out', str(tmp_path / 'bad.txt')], 2),
                       (['eval', 'report', str(tmp_path / 'absent'), '--out', str(output)], 3),
                       (['eval', 'report', str(tmp_path / 'missing' / 'report.json'), '--out', str(output)], 1)]:
        assert main([*args, '--json']) == code
        assert not json.loads(capsys.readouterr().out)['ok']


def test_malformed_json_errors_do_not_echo_input(source, tmp_path, capsys):
    for raw in ('{"BENIGN_SENTINEL":', '{"schema": NaN}', '\xff'):
        source.write_text(raw)
        assert main(['eval', 'report', str(source), '--out', str(tmp_path / 'out.html'), '--json']) == 3
        assert 'SENTINEL' not in capsys.readouterr().out


def test_output_cannot_replace_input_via_symlink(source, tmp_path):
    output = tmp_path / 'out.html'
    output.symlink_to(source)
    with pytest.raises(TenetError) as error:
        write_report([source], output)
    assert error.value.exit_code == 2
