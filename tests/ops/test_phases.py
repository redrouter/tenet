import pytest
import torch

from tenet.ops.phases import (
    Phase,
    PhaseError,
    PhaseTracker,
    batch_role_mask,
    combine_masks,
    fallback_mask,
    role_mask,
)

MARKERS = dict(think_open=10, think_close=11, tool_open=12, tool_close=13,
               turn_open=14, turn_close=15)


def test_marker_positions_and_incremental_parity():
    tokens = [1, 2, 10, 3, 11, 4, 12, 5, 13, 14, 15, 6]
    tracker = PhaseTracker(MARKERS)
    full = tracker.phases_for(tokens, 2)
    assert full.tolist() == [0, 0, 1, 1, 2, 2, 3, 3, 2, 2, 2, 2]
    assert tracker.phases_for(tokens[:4], 2).tolist() == [0, 0, 1, 1]
    assert [tracker.step(t) for t in tokens[4:]] == full[4:].tolist()
    tracker.reset()
    assert tracker.step(1) == Phase.answer


def test_history_and_prompt_boundary_state():
    tokens = [14, 1, 10, 2, 11, 3, 15, 14, 10, 2, 11, 3]
    assert PhaseTracker(MARKERS).phases_for(tokens, 9).tolist() == [0] * 9 + [1, 2, 2]
    assert PhaseTracker(MARKERS, include_history=True).phases_for(
        tokens, 9, role_spans=[(2, 6, "assistant"), (8, 12, "assistant")]).tolist() == [
        0, 0, 1, 1, 2, 2, 0, 0, 1, 1, 2, 2]
    assert PhaseTracker({}).phases_for([1, 2], 1).tolist() == [0, 2]


@pytest.mark.parametrize('padding', ['left', 'right'])
def test_batch(padding):
    rows = [[1, 10, 2, 11], [1, 12, 13], []]
    padded = [([0] * (5 - len(r)) + r if padding == 'left' else r + [0] * (5 - len(r)))
              for r in rows]
    tracker = PhaseTracker(MARKERS)
    actual, _ = tracker.batch_phases_for(padded, [1, 1, 0], [4, 3, 0], padding=padding)
    for i, row in enumerate(rows):
        start = 5 - len(row) if padding == 'left' else 0
        assert actual[i, start:start + len(row)].tolist() == tracker.phases_for(row, min(1, len(row))).tolist()
        assert (actual[i] != -1).sum() == len(row)
    trackers = [PhaseTracker(MARKERS), PhaseTracker(MARKERS)]
    assert tracker.batch_step([10, 12], trackers).tolist() == [1, 3]
    assert tracker.batch_step([11, 1], trackers).tolist() == [2, 3]
    with pytest.raises(ValueError):
        tracker.batch_step([1, 2], [tracker, tracker])


def test_roles_and_combination():
    spans = [(0, 1, 'system'), (1, 2, 'user'), (2, 4, 'assistant'), (4, 5, 'tool')]
    roles = role_mask(spans, 5, ['assistant'])
    assert roles.tolist() == [False, False, True, True, False]
    mask = combine_masks(torch.ones(5, dtype=torch.bool), torch.tensor([0, 0, 1, 2, 3]),
                         ['answer', 'tool_call'], roles)
    assert mask.tolist() == [False, False, False, True, False]
    assert batch_role_mask([spans, []], [5, 0], 6, ['assistant'], padding='left').tolist() == [
        [False, False, False, True, True, False], [False] * 6]
    assert not combine_masks(torch.ones(1, dtype=torch.bool), torch.tensor([-1]), []).any()
    with pytest.raises(ValueError):
        role_mask([(0, 6, 'user')], 5, ['user'])


def test_fallback_reports_downgrade():
    with pytest.raises(PhaseError) as error:
        fallback_mask(2, 4, ['thinking'])
    assert error.value.code == 'phase_tracker_required'
    result = fallback_mask(2, 4, ['thinking', 'tool_call'], fallback='generated')
    assert result.mask.tolist() == [False, False, True, True]
    assert result.downgraded and 'generated' in result.report
    exact = fallback_mask(2, 4, ['prompt'])
    assert exact.mask.tolist() == [True, True, False, False]
    assert not exact.downgraded and exact.report is None
    assert fallback_mask(2, 4, ['prompt', 'answer'], fallback='generated').mask.all()


@pytest.mark.parametrize('markers', [{'unknown': 1}, {'think_open': -1},
                                      {'think_open': 1, 'think_close': 1}])
def test_invalid_markers(markers):
    with pytest.raises(ValueError):
        PhaseTracker(markers)


@pytest.mark.parametrize("padding", ["left", "right"])
@pytest.mark.parametrize("include_history", [False, True])
def test_batched_prefill_primes_decode(padding, include_history):
    rows = [[14, 1, 2, 15, 14, 3, 10], [14, 3, 12]]
    spans = [[(4, 7, "assistant")], [(0, 3, "assistant")]]
    padded = [([0] * (8 - len(r)) + r if padding == "left" else r + [0] * (8 - len(r)))
              for r in rows]
    tracker = PhaseTracker(MARKERS, include_history=include_history)
    ids, trackers = tracker.batch_phases_for(
        padded, [7, 3], [7, 3], padding=padding, role_spans=spans)
    singles = [PhaseTracker(MARKERS, include_history=include_history) for _ in rows]
    for i, (single, row) in enumerate(zip(singles, rows)):
        expected = single.phases_for(row, len(row), role_spans=spans[i])
        start = 8 - len(row) if padding == "left" else 0
        torch.testing.assert_close(ids[i, start:start + len(row)], expected)
    decoded = []
    for tokens in [[1, 1], [2, 13], [11, 2], [3, 3]]:
        actual = PhaseTracker.batch_step(tokens, trackers)
        assert actual.tolist() == [s.step(t) for s, t in zip(singles, tokens)]
        decoded.append(actual.tolist())
    assert [r[0] for r in decoded] == [1, 1, 2, 2]
    assert [r[1] for r in decoded] == [3, 2, 2, 2]


def test_assistant_history_without_thinking_markers():
    tokens = [14, 1, 15, 14, 2, 3, 15, 14, 4, 15, 14, 5]
    spans = [(0, 3, "user"), (3, 7, "assistant"), (7, 10, "user"),
             (10, 12, "assistant")]
    tracker = PhaseTracker(MARKERS, include_history=True)
    assert tracker.phases_for(tokens, 12, role_spans=spans).tolist() == [
        0, 0, 0, 2, 2, 2, 2, 0, 0, 0, 2, 2]
    assert tracker.step(6) == Phase.answer
    with pytest.raises(PhaseError) as error:
        tracker.phases_for(tokens, 12)
    assert error.value.code == "phase_role_spans_required"
    assert PhaseTracker(MARKERS).phases_for(tokens, 12, role_spans=spans).tolist() == [0] * 12


def test_role_transition_resets_marker_state():
    tokens = [1, 10, 2, 3, 12, 4, 13, 5, 6]
    spans = [(0, 3, "assistant"), (3, 4, "user"), (4, 9, "assistant")]
    assert PhaseTracker(MARKERS, include_history=True).phases_for(
        tokens, 8, role_spans=spans).tolist() == [2, 1, 1, 0, 3, 3, 2, 2, 2]
