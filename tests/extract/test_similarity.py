"""Benign, offline similarity tests."""

import pytest
import torch

from tenet.errors import TenetError
from tenet.extract.similarity import compare_files, principal_cosines
from tenet.format.io import read_file, write_file


def test_same_and_orthogonal_files(tmp_path, benign_file):
    a = benign_file(tmp_path, vector=torch.tensor([[1., 0, 0, 0]]).repeat(2, 1))
    b = benign_file(tmp_path, vector=torch.tensor([[0., 1, 0, 0]]).repeat(2, 1), name="other")
    for row in compare_files(a, a)["layers"]:
        assert row["principal_angle_cosines"] == pytest.approx([1.])
    for row in compare_files(a, b)["layers"]:
        assert row["principal_angle_cosines"] == pytest.approx([0.])


def test_principal_angles_ignore_basis_rotation_and_handle_rank():
    basis = torch.eye(4)[:2]
    rotated = torch.tensor([[1., 1.], [1., -1.]]) @ basis
    cosines, ra, rb = principal_cosines(basis, rotated)
    assert cosines == pytest.approx([1., 1.]) and ra == rb == 2
    assert principal_cosines(basis, basis[:1])[1:] == (2, 1)
    assert principal_cosines(torch.zeros(1, 4), basis) == ([], 0, 2)
    with pytest.raises(ValueError):
        principal_cosines(basis, torch.ones(1, 3))


def test_rejects_different_bases(tmp_path, benign_file):
    a = benign_file(tmp_path)
    file = read_file(a)
    manifest = file.manifest.to_json_obj()
    manifest["binding"]["weights_digest"] = "sha256:" + "0" * 64  # deliberate mismatch fixture
    b = tmp_path / "other.tenet.safetensors"
    write_file(b, manifest, {k: file.tensor(k) for k in file.raw})
    with pytest.raises(TenetError) as exc:
        compare_files(a, b)
    assert exc.value.exit_code == 4


def test_compare_read_and_write_spaces(tmp_path, benign_file):
    add = benign_file(tmp_path, vector=torch.tensor([[0., 0., 1., 0.]]).repeat(2, 1))
    source = benign_file(tmp_path, name="ablate", kind="ablate")
    file = read_file(source)
    m = file.manifest.to_json_obj()
    m["ops"][0]["tensors"]["write"] = "op.edit.write"
    m["ops"][0]["orthonormal"] = False
    tensors = {k: file.tensor(k) for k in file.raw}
    tensors["op.edit.write"] = torch.eye(4)[2:].repeat(2, 1, 1)
    separate = tmp_path / "separate.tenet.safetensors"
    write_file(separate, m, tensors)
    rows = compare_files(add, separate)["layers"]
    assert all(r["principal_angle_cosines"] == pytest.approx([1.]) for r in rows if r["role"] == "write")
    assert all(not r["comparable"] for r in rows if r["role"] == "read")
    assert {r["role"] for r in compare_files(source, separate)["layers"]} == {"read", "write"}
