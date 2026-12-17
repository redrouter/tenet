import pytest
import torch
import torch.nn.functional as F

from tenet.ops.gates import (
    GateError,
    GateState,
    cast_cosine_score,
    combine,
    gate_value,
    invert,
    linear_probe_score,
    reduce_activations,
    reduce_scores,
)


def test_probe_and_cast_against_explicit_projection():
    h = torch.tensor([[[1., 2., -1.], [0., 0., 0.]], [[-2., 1., 3.], [3., 2., 1.]]])
    c = torch.tensor([1., -2., 0.5])
    assert torch.equal(linear_probe_score(h, c, 2), h @ c + 2)
    projection = torch.outer(c, c) / (c @ c)
    expected = F.cosine_similarity(h, (h @ projection).tanh(), dim=-1)
    torch.testing.assert_close(cast_cosine_score(h, c), expected)
    torch.testing.assert_close(cast_cosine_score(h, c * -3), expected)
    with pytest.raises(ValueError):
        cast_cosine_score(h, torch.zeros(3))
    with pytest.raises(ValueError):
        linear_probe_score(h, torch.ones(2))


@pytest.mark.parametrize('fn,expected', [('mean', 3.), ('last', 2.), ('max', 6.)])
def test_prompt_reducers(fn, expected):
    scores = torch.tensor([1., 6., 2., 99.])
    assert reduce_scores(scores, 'prompt', fn, 3).item() == expected
    assert reduce_scores(scores, 'prompt[-1]', fn, 3).item() == 2.


@pytest.mark.parametrize('fn,expected', [
    ('mean', [1., 3.5, 3., 4.5]), ('last', [1., 6., 2., 9.]), ('max', [1., 6., 6., 9.])])
def test_running_reducers(fn, expected):
    scores = torch.tensor([1., 6., 2., 9.])
    torch.testing.assert_close(reduce_scores(scores, 'running', fn, 2), torch.tensor(expected))


@pytest.mark.parametrize('padding', ['left', 'right'])
@pytest.mark.parametrize('over', ['prompt', 'prompt[-1]', 'running'])
@pytest.mark.parametrize('fn', ['mean', 'last', 'max'])
def test_batched_reductions(padding, over, fn):
    rows = [torch.tensor([1., 5., 3.]), torch.tensor([7., 2.])]
    scores = torch.stack([F.pad(r, (4-len(r), 0) if padding == 'left' else (0, 4-len(r)), value=999.)
                          for r in rows])
    result = reduce_scores(scores, over, fn, [2, 1], [3, 2], padding=padding)
    for i, row in enumerate(rows):
        expected = reduce_scores(row, over, fn, [2, 1][i])
        if over == 'running':
            start = 4-len(row) if padding == 'left' else 0
            torch.testing.assert_close(result[i, start:start+len(row)], expected)
            assert result[i].sum() == expected.sum()
        else:
            torch.testing.assert_close(result[i], expected)


def test_gate_values_combine_inversion():
    scores = torch.tensor([-1., 0., 1.])
    assert gate_value(scores, 'step').tolist() == [0., 1., 1.]
    soft = gate_value(scores, 'sigmoid', threshold=0.5, sharpness=2.)
    torch.testing.assert_close(soft, torch.sigmoid(2 * (scores - .5)))
    torch.testing.assert_close(invert(invert(soft)), soft)
    torch.testing.assert_close(combine([soft, invert(soft)], 'and'), torch.minimum(soft, 1-soft))
    torch.testing.assert_close(combine([soft, invert(soft)], 'or'), torch.maximum(soft, 1-soft))
    hard = gate_value(scores, 'step')
    assert combine([hard, invert(hard)], 'and').tolist() == [0., 0., 0.]
    assert combine([hard, invert(hard)], 'or').tolist() == [1., 1., 1.]


def test_latch_and_request_isolation():
    state = GateState()
    other = GateState()
    with pytest.raises(GateError) as error:
        state.update(torch.tensor([1., -1.]))
    assert error.value.code == 'gate_prefill_required'
    cached = state.update(torch.tensor([1., -1.]), prefill=True)
    cached.zero_()
    assert state.update(torch.tensor([-1., 1.])).tolist() == [1., 0.]
    assert other.update(torch.tensor([-1., 1.]), prefill=True).tolist() == [0., 1.]
    with pytest.raises(GateError) as error:
        state.update(torch.tensor([-5., -5.]), prefill=True)
    assert error.value.code == 'gate_already_latched'
    with pytest.raises(ValueError):
        state.update(torch.zeros(3))
    state.reset()
    assert state.update(torch.tensor([-1., 1.]), prefill=True).tolist() == [0., 1.]
    per_token = GateState('per_token', kind='sigmoid', sharpness=2.)
    for score in [torch.tensor([-1., 1.]), torch.tensor([2., -2.])]:
        torch.testing.assert_close(per_token.update(score), torch.sigmoid(2 * score))


def test_invalid_and_empty_reductions():
    with pytest.raises(ValueError):
        reduce_scores(torch.ones(2), 'prompt', 'mean', 0)
    assert reduce_scores(torch.empty(0), 'running', 'max', 0).shape == (0,)
    with pytest.raises(ValueError):
        reduce_scores(torch.ones(2), 'other', 'mean', 1)
    with pytest.raises(ValueError):
        gate_value(torch.ones(1), 'sigmoid', sharpness=0)
    with pytest.raises(ValueError):
        combine([], 'and')
    with pytest.raises(ValueError):
        GateState('other')


@pytest.mark.parametrize("padding", ["left", "right"])
@pytest.mark.parametrize("over", ["prompt", "prompt[-1]", "running"])
@pytest.mark.parametrize("fn", ["mean", "last", "max"])
def test_activation_pooling_and_cast(padding, over, fn):
    rows = [torch.tensor([[1., 4.], [-2., 1.], [9., 5.]]),
            torch.tensor([[3., -1.], [7., 2.]])]
    h = torch.stack([F.pad(r, (0, 0, 4-len(r), 0) if padding == "left"
                           else (0, 0, 0, 4-len(r)), value=999.) for r in rows])
    c = torch.tensor([1., -2.])
    projection = torch.outer(c, c) / (c @ c)
    pooled = reduce_activations(h, over, fn, [2, 1], [3, 2], padding=padding)
    scored = cast_cosine_score(h, c, over=over, fn=fn, prompt_lengths=[2, 1],
                               total_lengths=[3, 2], padding=padding)
    for i, row in enumerate(rows):
        if over == "running":
            expected = torch.stack([r.mean(0) if fn == "mean" else r.max(0).values
                                    if fn == "max" else r[-1]
                                    for r in [row[:n] for n in range(1, len(row)+1)]])
            start = 4-len(row) if padding == "left" else 0
            actual, score = pooled[i, start:start+len(row)], scored[i, start:start+len(row)]
        else:
            prompt = row[:[2, 1][i]]
            expected = (prompt[-1] if over == "prompt[-1]" or fn == "last"
                        else prompt.mean(0) if fn == "mean" else prompt.max(0).values)
            actual, score = pooled[i], scored[i]
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(score, F.cosine_similarity(
            expected, (expected @ projection).tanh(), dim=-1))
        torch.testing.assert_close(reduce_activations(row, over, fn, [2, 1][i]), expected)
    if over == "prompt" and fn == "mean":
        wrong = reduce_scores(cast_cosine_score(h, c), over, fn, [2, 1], [3, 2], padding=padding)
        assert not torch.isclose(scored[0], wrong[0])


@pytest.mark.parametrize("comparator,expected", [
    ("ge", [0., 1., 1.]), ("gt", [0., 0., 1.]),
    ("le", [1., 1., 0.]), ("lt", [1., 0., 0.])])
def test_comparators_at_threshold(comparator, expected):
    scores = torch.tensor([1., 2., 3.])
    assert gate_value(scores, "step", 2., comparator=comparator).tolist() == expected
    state = GateState(threshold=2., comparator=comparator)
    assert state.update(scores, prefill=True).tolist() == expected
    sign = 1 if comparator in {"ge", "gt"} else -1
    torch.testing.assert_close(gate_value(scores, "sigmoid", 2., comparator=comparator),
                               torch.sigmoid(sign * (scores - 2.)))


@pytest.mark.parametrize("fn", ["mean", "last", "max"])
@pytest.mark.parametrize("padding", ["left", "right"])
def test_incremental_running_matches_reference(fn, padding):
    rows = [torch.tensor([1., -6., 2., 9.]), torch.tensor([-3., 2.])]
    scores = torch.stack([F.pad(r, (4-len(r), 0) if padding == "left" else (0, 4-len(r)),
                                value=999.) for r in rows])
    valid = torch.stack([F.pad(torch.ones(len(r), dtype=torch.bool),
                               (4-len(r), 0) if padding == "left" else (0, 4-len(r))) for r in rows])
    expected = gate_value(reduce_scores(scores, "running", fn, [2, 1], [4, 2], padding=padding),
                          "sigmoid") * valid
    state = GateState("per_token", kind="sigmoid", running=fn)
    actual = torch.stack([state.update(scores[:, i], valid_mask=valid[:, i])
                          for i in range(4)], dim=1)
    torch.testing.assert_close(actual, expected)
    other = GateState("per_token", kind="sigmoid", running=fn)
    fresh = other.update(torch.tensor([-10., -10.]))
    state.reset()
    torch.testing.assert_close(state.update(torch.tensor([-10., -10.])), fresh)
    with pytest.raises(ValueError):
        state.update(torch.ones(3))


def test_single_sequence_cast_pools_before_scoring():
    h = torch.tensor([[1., 4.], [-2., 1.], [999., 999.]])
    c = torch.tensor([1., -2.])
    pooled = h[:2].mean(0)
    projection = torch.outer(c, c) / (c @ c)
    expected = F.cosine_similarity(pooled, (projection @ pooled).tanh(), dim=0)
    torch.testing.assert_close(cast_cosine_score(h, c, over="prompt", prompt_lengths=2), expected)


@pytest.mark.parametrize("fn", ["mean", "last", "max"])
def test_scalar_running_state(fn):
    scores = torch.tensor([-2., 5., 1.])
    state = GateState("per_token", kind="sigmoid", running=fn)
    expected = gate_value(reduce_scores(scores, "running", fn, 1), "sigmoid")
    torch.testing.assert_close(torch.stack([state.update(s) for s in scores]), expected)


@pytest.mark.parametrize('fn', ['mean', 'last', 'max'])
@pytest.mark.parametrize('kind', ['step', 'sigmoid'])
def test_vectorized_prefill_seeds_decode(fn, kind):
    scores = torch.tensor([-.5, 2., -1., .25])
    sequential = GateState('per_token', running=fn, kind=kind)
    expected = torch.stack([sequential.update(score) for score in scores])
    batched = GateState('per_token', running=fn, kind=kind)
    torch.testing.assert_close(batched.prefill(scores[:3]), expected[:3])
    torch.testing.assert_close(batched.update(scores[3]), expected[3])
    with pytest.raises(ValueError, match='fresh'):
        batched.prefill(scores)
    batched.reset()
    torch.testing.assert_close(batched.prefill(scores), expected)
