import json

import pytest
import torch
from safetensors.torch import save_file

from tenet.extract.weightdiff import (
    WriterRule,
    recover_matrix,
    recover_snapshots,
    recover_tensors,
)


@pytest.fixture(autouse=True)
def small_thread_pool():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def example(rank=1, form="none", noise=0):
    generator = torch.Generator().manual_seed(12)
    w = torch.randn(32, 96, generator=generator, dtype=torch.float64)
    u = torch.linalg.qr(torch.randn(32, rank, generator=generator, dtype=w.dtype))[0].T
    alpha = torch.tensor([0.8, 0.45][:rank], dtype=w.dtype)
    e = w - u.T @ (alpha[:, None] * (u @ w))
    if form != "none":
        axis = 1 if form == "row" else 0
        e *= w.norm(dim=axis, keepdim=True) / e.norm(dim=axis, keepdim=True)
    e += noise * torch.randn(e.shape, generator=generator, dtype=e.dtype)
    return w, e, u, alpha


@pytest.mark.parametrize("rank", [1, 2])
@pytest.mark.parametrize("form", ["none", "row", "column"])
@pytest.mark.parametrize("noise", [0, 0.0015])
def test_known_ablation(rank, form, noise):
    w, e, u, expected = example(rank, form, noise)
    basis, alpha, report = recover_matrix(w, e)
    assert basis.shape == u.shape
    assert torch.all((basis @ u.T).abs().diagonal() > 0.999)
    torch.testing.assert_close(alpha, expected, atol=1e-3, rtol=0)
    assert report["norm_restoration"] == form
    assert report["status"] == ("exact" if noise == 0 and form == "none" else "approximate")
    assert report["explained_fraction"] > 0.99
    assert len(report["singular_values"]) == min(w.shape)
    if form == "none" and not noise:
        assert report["effective_rank"] == rank
    json.dumps(report, allow_nan=False)


def test_full_projection_and_degenerate_strengths():
    w, _, u, _ = example(2)
    e = w - u.T @ (u @ w)
    for axis in (0, 1):
        restored = e * w.norm(dim=axis, keepdim=True) / e.norm(dim=axis, keepdim=True)
        basis, alpha, report = recover_matrix(w, restored, rank=2)
        # Repeated eigenvalues identify a subspace, not its particular basis.
        torch.testing.assert_close(basis.T @ basis, u.T @ u, atol=1e-5, rtol=0)
        torch.testing.assert_close(alpha, torch.ones_like(alpha), atol=1e-5, rtol=0)
        assert report["status"] == "approximate"
        assert report["op_residual"] > report["exact_threshold"]


RULES = [WriterRule(r"blocks\.(?P<layer>\d+)\.attention", "attn_out"),
         WriterRule(r"blocks\.(?P<layer>\d+)\.down", "mlp_out"),
         WriterRule(r"tokens", "embedding", transpose=True)]


def models():
    w, e, _, _ = example()
    w2, e2, _, _ = example(2)
    base = {"blocks.1.attention": w, "blocks.4.attention": w,
            "blocks.1.down": w, "blocks.4.down": w2, "tokens": w.T.contiguous(),
            "unselected": torch.ones(3)}
    edited = {**base, "blocks.1.attention": e, "blocks.4.attention": e,
              "blocks.4.down": e2, "tokens": e.T.contiguous()}
    return base, edited


def test_subsets_padding_embeddings_and_agreement():
    base, edited = models()
    ops, report = recover_tensors(base, edited, RULES)
    assert set(ops) == {"attn_out", "mlp_out", "resid_pre"}
    assert ops["attn_out"]["layers"] == [1, 4]
    assert ops["mlp_out"]["basis"].shape == (2, 2, 32)
    assert not ops["mlp_out"]["alpha"][0].any()
    assert ops["resid_pre"]["basis"].shape == (1, 1, 32)
    assert ops["resid_pre"]["layers"] == [0]
    for operation in ops.values():
        for b in operation["basis"]:
            torch.testing.assert_close(b @ b.T, torch.eye(len(b), dtype=b.dtype))
    agreements = report["cross_layer_agreement"]
    assert any(pair["first"] == "blocks.1.attention" and pair["second"] == "tokens"
               and pair["absolute_cosines"][0][0] > 0.999 for pair in agreements)
    assert report["layers"][0]["leading_direction_cosine"] > 0.999
    assert len(report["layers"]) == 5
    json.dumps(report, allow_nan=False)


def test_shards_match_plain_tensors(tmp_path, monkeypatch):
    base, edited = models()
    for directory, tensors in (("base", base), ("edited", edited)):
        path = tmp_path / directory
        path.mkdir()
        items = [(name, tensor.clone()) for name, tensor in tensors.items()]
        save_file(dict(items[:3]), path / "part1.safetensors")
        save_file(dict(items[3:]), path / "part2.safetensors")
    import tenet.extract.weightdiff as module

    safe_open = module.safe_open
    loaded = []

    class Tracked:
        def __init__(self, *args, **kwargs):
            self.handle = safe_open(*args, **kwargs)

        def __enter__(self):
            self.shard = self.handle.__enter__()
            return self

        def __exit__(self, *args):
            return self.handle.__exit__(*args)

        def keys(self):
            return self.shard.keys()

        def get_tensor(self, name):
            loaded.append(name)
            return self.shard.get_tensor(name)

    monkeypatch.setattr(module, "safe_open", Tracked)
    ops, report = recover_snapshots(tmp_path / "base", tmp_path / "edited", RULES)
    expected_ops, expected_report = recover_tensors(base, edited, RULES)
    assert report == expected_report
    for site in ops:
        torch.testing.assert_close(ops[site]["basis"], expected_ops[site]["basis"])
    assert "unselected" not in loaded
    assert len(loaded) == 10


def test_non_ablation_reports_approximate():
    w, e, _, _ = example()
    e[:, 3] += 0.3
    _, _, report = recover_matrix(w, e, rank=1)
    assert report["status"] == "approximate"
    assert report["relative_residual"] > 0.01


@pytest.mark.parametrize("kind", ["shape", "nan", "integer", "rank"])
def test_invalid_matrices(kind):
    w, e, _, _ = example()
    options = {}
    if kind == "shape":
        e = e.T
    elif kind == "nan":
        e[0, 0] = float("nan")
    elif kind == "integer":
        w = w.long()
    else:
        options["rank"] = 100
    with pytest.raises(ValueError):
        recover_matrix(w, e, **options)


def test_invalid_mappings_and_shards(tmp_path):
    base, edited = models()
    with pytest.raises(ValueError, match="Missing edited"):
        recover_tensors(base, {}, RULES)
    with pytest.raises(ValueError, match="Multiple writer"):
        recover_tensors(base, edited, RULES + RULES)
    with pytest.raises(ValueError, match="No writer"):
        recover_tensors(base, edited, [])
    with pytest.raises(ValueError, match="Duplicate writer"):
        recover_tensors(base, edited, [WriterRule(r"blocks.*", "attn_out")])
    with pytest.raises(ValueError, match="No safetensors"):
        recover_snapshots(tmp_path, tmp_path, RULES)
    save_file({"x": torch.ones(1)}, tmp_path / "a.safetensors")
    save_file({"x": torch.ones(1)}, tmp_path / "b.safetensors")
    with pytest.raises(ValueError, match="Duplicate tensor"):
        recover_snapshots(tmp_path, tmp_path, RULES)


@pytest.mark.parametrize("form", ["none", "row", "column"])
def test_bfloat16_checkpoint_rounding(form):
    w, e, u, expected = example(2, form)
    basis, alpha, report = recover_matrix(w.bfloat16(), e.bfloat16(), rank=2)
    assert torch.all((basis @ u.T).abs().diagonal() > 0.999)
    torch.testing.assert_close(alpha, expected, atol=1e-3, rtol=0)
    assert report["status"] == ("exact" if form == "none" else "approximate")
    assert report["rounding_floor"] > 0
    if form == "none":
        assert report["op_residual"] < report["exact_threshold"]
    e[:, 3] += 3
    _, _, unrelated = recover_matrix(w.bfloat16(), e.bfloat16(), rank=2)
    assert unrelated["status"] == "approximate"


@pytest.mark.parametrize("form", ["none", "row", "column"])
def test_chunked_recovery_never_forms_full_svd_or_graph(monkeypatch, form):
    import tenet.extract.weightdiff as module

    monkeypatch.setattr(module, "_CHUNK", 17)

    def forbidden(*args, **kwargs):
        pytest.fail("Recovery must not materialize right singular vectors")

    monkeypatch.setattr(torch.linalg, "svd", forbidden)
    saved_shapes = []

    def pack(tensor):
        saved_shapes.append(tuple(tensor.shape))
        return tensor

    w, e, u, expected = example(2, form)
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        basis, alpha, report = recover_matrix(w, e, rank=2)
    assert w.shape not in saved_shapes
    assert w.T.shape not in saved_shapes
    assert torch.all((basis @ u.T).abs().diagonal() > 0.999)
    torch.testing.assert_close(alpha, expected, atol=1e-3, rtol=0)
    assert report["norm_restoration"] == form


def test_snapshot_index_excludes_stray_tensors(tmp_path):
    base, edited = models()
    for directory, tensors in (("base", base), ("edited", edited)):
        path = tmp_path / directory
        path.mkdir()
        save_file({name: value.clone() for name, value in tensors.items()},
                  path / "model.safetensors")
        save_file({"blocks.999.attention": torch.ones(3, 3)}, path / "stray.safetensors")
        (path / "model.safetensors.index.json").write_text(json.dumps(
            {"weight_map": {name: "model.safetensors" for name in tensors}}))
    _, report = recover_snapshots(tmp_path / "base", tmp_path / "edited", RULES)
    assert len(report["layers"]) == 5


def test_extra_edited_writer_rejected():
    base, edited = models()
    edited["blocks.999.attention"] = edited["blocks.1.attention"]
    with pytest.raises(ValueError, match="missing original writers"):
        recover_tensors(base, edited, RULES)


@pytest.mark.parametrize("form", ["none", "row", "column"])
def test_report_measures_emitted_operation(form):
    w, e, _, _ = example(2, form)
    basis, alpha, report = recover_matrix(w, e, rank=2)
    emitted = w - basis.T @ (alpha[:, None] * (basis @ w))
    actual = float((emitted - e).norm() / (e - w).norm())
    assert report["op_residual"] == pytest.approx(actual, abs=1e-14)
    if form != "none":
        assert report["reconstruction_residual"] < 1e-5
        assert report["status"] == "approximate"


def test_nonzero_mixed_ranks_keep_operations_and_orthonormality():
    w1, e1, _, _ = example(1)
    w2, e2, _, _ = example(2)
    operations, _ = recover_tensors(
        {"blocks.1.attention": w1, "blocks.2.attention": w2},
        {"blocks.1.attention": e1, "blocks.2.attention": e2}, RULES)
    op = operations["attn_out"]
    assert op["alpha"][0, 1] == 0
    for w, e, b, a in zip((w1, w2), (e1, e2), op["basis"], op["alpha"], strict=True):
        torch.testing.assert_close(b @ b.T, torch.eye(2, dtype=b.dtype))
        torch.testing.assert_close(w - b.T @ (a[:, None] * (b @ w)), e)


@pytest.mark.parametrize("form", ["row", "column"])
def test_restoration_with_zero_rows_and_columns(form):
    w, _, u, expected = example(2)
    w[0] = 0
    w[:, 0] = 0
    u[:, 0] = 0
    u = torch.linalg.qr(u.T)[0].T
    e = w - u.T @ (expected[:, None] * (u @ w))
    axis = 1 if form == "row" else 0
    e *= w.norm(dim=axis, keepdim=True) / e.norm(dim=axis, keepdim=True).clamp_min(1e-30)
    basis, alpha, report = recover_matrix(w, e, rank=2)
    assert torch.all((basis @ u.T).abs().diagonal() > 0.999)
    torch.testing.assert_close(alpha, expected, atol=1e-3, rtol=0)
    assert report["norm_restoration"] == form
    assert report["relative_residual"] < 1e-5
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("dtype", [torch.float64, torch.bfloat16])
@pytest.mark.parametrize("zero", [False, True])
def test_unchanged_writer_has_zero_relative_rounding_floor(dtype, zero):
    w = example()[0].to(dtype)
    if zero:
        w.zero_()
    basis, alpha, report = recover_matrix(w, w.clone())
    assert basis.shape == (0, w.shape[0])
    assert alpha.numel() == 0
    assert report["op_residual"] == report["rounding_floor"] == 0
    assert report["exact_threshold"] == 1e-5
    assert report["status"] == "exact"
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("offset", [0, 1, 3, 7])
@pytest.mark.parametrize("transpose", [False, True])
def test_recovery_is_independent_of_storage_layout(offset, transpose):
    w, e, _, _ = example()

    def relocated(tensor):
        source = tensor.T if transpose else tensor
        storage = torch.empty(source.numel() + offset, dtype=source.dtype)
        view = storage[offset:].view(source.shape)
        view.copy_(source)
        return view.T if transpose else view

    expected_basis, expected_alpha, expected_report = recover_matrix(w, e)
    basis, alpha, report = recover_matrix(relocated(w), relocated(e))
    assert report == expected_report
    torch.testing.assert_close(basis, expected_basis, rtol=0, atol=0)
    torch.testing.assert_close(alpha, expected_alpha, rtol=0, atol=0)


def test_indexed_snapshots_in_the_hugging_face_cache_layout(tmp_path):
    """Cache snapshots hold symlinks into a shared blobs directory; the shard name is contained."""
    base, edited = models()
    for name, tensors in (("base", base), ("edited", edited)):
        blobs, snapshot = tmp_path / name / "blobs", tmp_path / name / "snapshots" / "rev"
        blobs.mkdir(parents=True)
        snapshot.mkdir(parents=True)
        save_file({k: v.clone() for k, v in tensors.items()}, blobs / "0123abcd")
        (snapshot / "model-00001-of-00001.safetensors").symlink_to("../../blobs/0123abcd")
        (snapshot / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": dict.fromkeys(tensors, "model-00001-of-00001.safetensors")}))
    ops, report = recover_snapshots(tmp_path / "base/snapshots/rev", tmp_path / "edited/snapshots/rev", RULES)
    expected_ops, expected_report = recover_tensors(base, edited, RULES)
    assert report == expected_report
    assert ops.keys() == expected_ops.keys()
    for site, operation in ops.items():
        assert operation.keys() == expected_ops[site].keys()
        for key, value in operation.items():
            if isinstance(value, torch.Tensor):
                torch.testing.assert_close(value, expected_ops[site][key], rtol=0, atol=0)
            else:
                assert value == expected_ops[site][key]
    for shard in ("../../blobs/0123abcd", str(tmp_path / "base/blobs/0123abcd"), "missing.safetensors"):
        (tmp_path / "base/snapshots/rev/model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"tokens": shard}}))
        with pytest.raises(ValueError, match="Invalid indexed shard"):
            recover_snapshots(tmp_path / "base/snapshots/rev", tmp_path / "edited/snapshots/rev", RULES)


@pytest.mark.parametrize("indexed", [False, True])
@pytest.mark.parametrize("cache_layout", [False, True])
def test_snapshot_rejects_shard_target_outside_repository(tmp_path, indexed, cache_layout):
    from tenet.extract.weightdiff import _Snapshot

    directory = tmp_path / "repo" / "snapshots" / "rev" if cache_layout else tmp_path / "snapshot"
    directory.mkdir(parents=True)
    outside = tmp_path / "outside.safetensors"
    save_file({"tokens": torch.ones(2, 2)}, outside)
    (directory / "model.safetensors").symlink_to(outside)
    if indexed:
        (directory / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"tokens": "model.safetensors"}}))
    with pytest.raises(ValueError, match="Invalid .*shard"):
        _Snapshot(directory)


def test_snapshot_supports_shared_hub_blobs(tmp_path):
    from tenet.extract.weightdiff import _Snapshot

    snapshot = tmp_path / 'hub/models--local--tiny/snapshots/rev'
    snapshot.mkdir(parents=True)
    blob = tmp_path / 'hub/blobs/ab/abcdef'
    blob.parent.mkdir(parents=True)
    save_file({'writer': torch.ones(2, 3)}, blob)
    (snapshot / 'model.safetensors').symlink_to(blob)
    assert _Snapshot(snapshot)['writer'].shape == (2, 3)
