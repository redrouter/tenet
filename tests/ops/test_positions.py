import pytest
import torch

from tenet.ops.positions import SelectorError, parse_selector


@pytest.mark.parametrize(('text', 'indices'), [
    ('all', [0, 1, 2, 3, 4, 5]), ('prompt[*]', [0, 1, 2]),
    ('prompt[0]', [0]), ('prompt[-1]', [2]), ('prompt[1:3]', [1, 2]),
    ('prompt[:2]', [0, 1]), ('prompt[-2:]', [1, 2]), ('prompt[:]', [0, 1, 2]),
    ('generated[*]', [3, 4, 5]), ('generated[1]', [4]), ('generated[-1]', [5]),
    ('generated[0:2]', [3, 4]), ('generated[-2:]', [4, 5]),
    ('prompt[-1]+0', [2]), ('prompt[-1]+2', [4]), ('sampled', [2, 3, 4, 5]),
    ('prompt[99]', []), ('generated[-99]', []), ('prompt[2:1]', []),
    ('prompt[-1]+99', []),
])
def test_grammar(text, indices):
    mask = parse_selector(text).mask(3, 6)
    assert mask.dtype == torch.bool
    assert mask.nonzero().flatten().tolist() == indices


@pytest.mark.parametrize('text', ['', ' all', 'prompt', 'prompt[1:2:3]', 'prompt[-]',
                                 'prompt[-:]', 'generated[-1]+2', 'prompt[-1]+-1', None])
def test_invalid(text):
    with pytest.raises(SelectorError) as exc:
        parse_selector(text)
    assert exc.value.code == 'invalid_selector'


@pytest.mark.parametrize('padding', ['left', 'right'])
def test_batch_padding(padding):
    for text in ['all', 'sampled', 'prompt[-1]', 'generated[1:]', 'prompt[-1]+1']:
        selector = parse_selector(text)
        mask = selector.batch_mask([2, 1, 0], [4, 2, 0], 5, padding=padding)
        for row, (p, t) in enumerate([(2, 4), (1, 2), (0, 0)]):
            start = 5 - t if padding == 'left' else 0
            assert torch.equal(mask[row, start:start + t], selector.mask(p, t))
            assert mask[row].sum() == selector.mask(p, t).sum()


def test_empty_and_validation():
    assert parse_selector('sampled').mask(0, 2).tolist() == [True, True]
    assert not parse_selector('prompt[-1]+1').mask(0, 2).any()
    assert parse_selector('all').batch_mask([], []).shape == (0, 0)
    for p, t in [(-1, 2), (3, 2), (1.5, 2), (True, 2)]:
        with pytest.raises(ValueError):
            parse_selector('all').mask(p, t)
    with pytest.raises(ValueError):
        parse_selector('all').batch_mask([1], [2], 3, padding='middle')
