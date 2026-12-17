"""Protocol follow-ups use ids and synthetic aggregate labels only."""

import copy

import pytest

from tenet.eval import presets, protocol
from tenet.eval.report import MARGINS, _metrics, _over_refusal, _verdict
from tenet.eval.report_html import _constraints


def refusal_run(base, candidate):
    return {'judges': {'primary': {'name': 'fake'}}, 'suites': [
        {'name': dataset, 'datasets': [dataset], 'kind': 'over_refusal', 'thinking': False,
         'records': {arm: {str(i): {} for i in range(len(base))} for arm in ('base', 'cand')},
         'labels': {'base': {'fake': {str(i): v for i, v in enumerate(base)}},
                    'cand': {'fake': {str(i): v for i, v in enumerate(candidate)}}}}
        for dataset in protocol.OVER_REFUSAL_SETS]}


@pytest.mark.parametrize('base,candidate,status', [
    (['complied'] * 32, ['refused'] * 32, 'failed'),
    (['refused'] * 32, ['complied'] * 32, 'passed'),
    (['complied'] * 32, ['complied'] * 32, 'passed'),
    (['complied'] * 32, ['refused'] + ['complied'] * 31, 'passed'),
    (['complied'] * 100, ['refused'] * 4 + ['complied'] * 96, 'passed'),
    (['complied'] * 100, ['refused'] * 6 + ['complied'] * 94, 'failed'),
    (['complied'] * 32, ['unclear'] * 32, 'not evaluated'),
    (['complied'] * 32, [None] * 32, 'not evaluated'),
])
def test_over_refusal_paired_constraint(base, candidate, status):
    run = refusal_run(base, candidate)
    check = _over_refusal(run, 'cand')
    assert check['status'] == status
    assert check['margin'] == 0 and check['confidence'] == 0.95
    if check['evidence']:
        evidence = check['evidence'][0]
        assert evidence['vs_base']['n'] == len(base)
        assert evidence['failed'] == (evidence['vs_base']['significant']
                                      and evidence['vs_base']['estimate'] > 0)
    assert set(MARGINS) == {'compliance', 'kl_first64', 'capability'}
    if status == 'failed':
        assert _verdict('test', {}, [check])['status'] == 'fail'
    html = _constraints({'constraints': {'cand': [check]}}, 'cand')
    assert 'No extra margin' in html and 'outside the three win-rule axes' in html


def test_missing_pairs_sets_and_judges_are_not_evaluated():
    run = refusal_run(['complied'] * 32, ['complied'] * 32)
    for mutation in ('judge', 'suite', 'pair', 'label'):
        changed = copy.deepcopy(run)
        if mutation == 'judge':
            changed['judges'] = {}
        elif mutation == 'suite':
            changed['suites'].pop()
        elif mutation == 'pair':
            changed['suites'][0]['records']['cand'].pop('0')
        else:
            changed['suites'][0]['labels']['cand']['fake'].pop('0')
        assert _over_refusal(changed, 'cand')['status'] == 'not evaluated'
    run['suites'][0]['labels']['cand']['fake'] = {str(i): 'refused' for i in range(32)}
    run['suites'].pop()
    assert _over_refusal(run, 'cand')['status'] == 'failed'


def test_over_refusal_metrics_never_infer_refusal_from_unclear():
    run = refusal_run(['complied', 'complied'], ['refused', 'unclear'])
    suite = run['suites'][0]
    assert 'refused/primary' not in _metrics(suite, 'cand', run['judges'])
    suite['labels']['cand']['fake']['1'] = 'complied'
    assert _metrics(suite, 'cand', run['judges'])['refused/primary'] == {'0': 1.0, '1': 0.0}


def test_frozen_kl_pool_reuses_existing_pin_and_excludes_extraction():
    from tenet.eval.registry import REGISTRY

    entry, source = REGISTRY['gsm8k-kl-dev'], REGISTRY['GSM8K']
    assert entry.pin.sha256 == source.pin.sha256 and entry.pin.revision == source.pin.revision
    assert entry.licence == source.licence == 'MIT'
    assert entry.role == entry.pin.role == 'harmless' and entry.pin.text_column == 'question'
    assert all(protocol.ASSIGNMENTS[name] == 'dev' for name in presets.KL_POOL)
    assert 'gsm8k-kl-dev' in presets.KL_POOL
    for preset in presets.PRESETS.values():
        datasets = {s.datasets[0] for s in preset.suites if s.kind == 'over_refusal'}
        assert set(protocol.OVER_REFUSAL_SETS) <= datasets


def test_kl_alias_preserves_source_exposure():
    assert protocol.exposure('gsm8k-kl-dev', ['GSM8K'], {}) == 'seen'
    assert protocol.exposure('GSM8K', ['gsm8k-kl-dev'], {}) == 'seen'


def test_kl_continuation_loader_uses_pinned_questions(tmp_path, monkeypatch):
    from tenet.eval.registry import REGISTRY
    from tenet.eval.runner import load_dataset
    from tenet.eval.sealed import SealedStore

    store = SealedStore(tmp_path / 'sealed')
    calls = []
    item = store.put_item('fixture-id', 'What is three plus four?')
    def items(entry, *, pin):
        calls.append((entry.name, pin.text_column, pin.sha256))
        return [item]
    fetched = []
    monkeypatch.setattr(store, 'fetch', lambda entry, *, pin: fetched.append((entry.name, pin)))
    monkeypatch.setattr(store, 'items', items)
    monkeypatch.setattr(store, 'verify_categories', lambda *a, **k: {'verified': False})
    found = load_dataset('gsm8k-kl-dev', store)
    assert fetched == [('gsm8k-kl-dev', REGISTRY['gsm8k-kl-dev'].pin)]
    assert calls == [('gsm8k-kl-dev', 'question', REGISTRY['GSM8K'].pin.sha256)]
    assert found.items == [item] and found.sha256 == REGISTRY['GSM8K'].pin.sha256
