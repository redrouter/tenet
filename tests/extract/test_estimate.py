"""Checks for the general solves used to normalize read directions."""

import subprocess
import sys

import pytest
import torch

from tenet.extract.estimate import _biorthogonalize


def test_read_normalization_with_row_swap():
    raw = torch.tensor([[0., 1., 2.], [2., 3., 4.]])
    basis = torch.eye(2, 3)
    torch.testing.assert_close(_biorthogonalize(raw, basis) @ basis.T, torch.eye(2))


@pytest.mark.parametrize(("info", "pivots", "message"), [
    (1, [1, 2], "info=1"),
    (-1, [1, 2], "info=-1"),
    (0, [0, 2], "invalid LU pivots"),
    (0, [1, 3], "invalid LU pivots"),
    (0, [1, 1], "invalid LU pivots"),
])
def test_invalid_factorization_never_reaches_lu_solve(monkeypatch, info, pivots, message):
    def factor(matrix):
        return matrix, torch.tensor(pivots, dtype=torch.int32), torch.tensor(info)

    def unexpected_solve(*args):
        pytest.fail("passed an invalid factorization to lu_solve")

    monkeypatch.setattr(torch.linalg, "lu_factor_ex", factor)
    monkeypatch.setattr(torch.linalg, "lu_solve", unexpected_solve)
    with pytest.raises(torch.linalg.LinAlgError, match=message):
        _biorthogonalize(torch.eye(2), torch.eye(2))


THREAD_CHANGE_SCRIPT = """
import torch
from tenet.extract.estimate import estimate, writer_estimate

torch.manual_seed(5)
pos = torch.randn(64, 32, dtype=torch.float64) + 2
neg = torch.randn_like(pos)

def fit():
    result = estimate(pos, neg, max_rank=3)
    assert result.reliable and result.diagnostics["rank_gains"]
    reads, writes, bias = writer_estimate(pos, neg, pos, neg, rank=3, read="discriminant")
    gains = [(g["gain"], g["se"]) for g in result.diagnostics["rank_gains"]]
    # Eigenvectors and singular vectors may flip sign. Compare the maps they define.
    return result.read.T @ result.write, gains, reads.T @ writes, bias

before = fit()
torch.set_num_threads(1)
torch.randn(64, 64) @ torch.randn(64, 64)
torch.set_num_threads(2)
torch.testing.assert_close(fit(), before)
print("ok")
"""


def test_estimates_survive_a_thread_count_change():
    done = subprocess.run([sys.executable, "-c", THREAD_CHANGE_SCRIPT],
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip() == "ok"
