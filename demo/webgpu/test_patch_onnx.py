"""Checks for patch_onnx.py on a tiny synthetic graph (no model download).

Run: python -m pytest demo/webgpu/test_patch_onnx.py (needs onnx and onnxruntime;
skipped otherwise, and outside the default test paths).
"""

from __future__ import annotations

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")
from onnx import TensorProto, helper  # noqa: E402
from patch_onnx import patch  # noqa: E402

H = 8
NODE = "/model/layers.1/input_layernorm/SkipLayerNorm"


def _tiny_model(path, inputs=("root", "skip", "w"), outputs=("norm", "", "", "resid")):
    g = helper.make_graph(
        [
            helper.make_node(
                "SkipSimplifiedLayerNormalization",
                list(inputs),
                list(outputs),
                name=NODE,
                domain="com.microsoft",
                epsilon=1e-6,
            )
        ],
        "tiny",
        [
            helper.make_tensor_value_info("inputs_embeds", TensorProto.FLOAT, [1, "s", H]),
            helper.make_tensor_value_info("root", TensorProto.FLOAT, [1, "s", H]),
            helper.make_tensor_value_info("skip", TensorProto.FLOAT, [1, "s", H]),
        ],
        [
            helper.make_tensor_value_info("norm", TensorProto.FLOAT, None),
            helper.make_tensor_value_info("resid", TensorProto.FLOAT, None),
        ],
        [
            helper.make_tensor("w", TensorProto.FLOAT, [H], np.linspace(0.5, 1.5, H).tolist()),
            helper.make_tensor("b", TensorProto.FLOAT, [H], [0.1] * H),
        ],
    )
    m = helper.make_model(
        g, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)]
    )
    onnx.save(m, path)


def _run(path, feeds):
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    names = [o.name for o in sess.get_outputs()]
    feeds = {k: v for k, v in feeds.items() if k in {i.name for i in sess.get_inputs()}}
    return dict(zip(names, sess.run(names, feeds)))


def _rms_norm(x, w):
    return x / np.sqrt(np.mean(x * x, -1, keepdims=True) + 1e-6) * w


@pytest.fixture
def graphs(tmp_path):
    src, dst = tmp_path / "m.onnx", tmp_path / "m.tenet.onnx"
    _tiny_model(src)
    patch(str(src), str(dst), [0])
    return src, dst


def _feeds(add=None, direction=None):
    rng = np.random.default_rng(0)
    return {
        "inputs_embeds": np.zeros((1, 3, H), np.float32),
        "root": rng.normal(size=(1, 3, H)).astype(np.float32),
        "skip": rng.normal(size=(1, 3, H)).astype(np.float32),
        "tenet_add.0": np.zeros(H, np.float32) if add is None else add,
        "tenet_dir.0": np.zeros((1, H), np.float32) if direction is None else direction,
    }


def test_zero_inputs_match_original(graphs):
    src, dst = graphs
    feeds = _feeds()
    a, b = _run(src, feeds), _run(dst, feeds)
    np.testing.assert_allclose(b["resid"], a["resid"], atol=1e-6)
    np.testing.assert_allclose(b["norm"], a["norm"], atol=1e-5)
    np.testing.assert_allclose(b["tenet_resid.0"], a["resid"], atol=1e-6)


def _orthonormal_rows(r):
    q, _ = np.linalg.qr(np.random.default_rng(1).normal(size=(H, r)))
    return q.T.astype(np.float32)


@pytest.mark.parametrize("rank", [1, 2, 3])
def test_add_and_project_rank_k(graphs, rank):
    _, dst = graphs
    w = np.linspace(0.5, 1.5, H).astype(np.float32)
    add = np.arange(H, dtype=np.float32) / H
    d = _orthonormal_rows(rank)
    feeds = _feeds(add=add, direction=d)
    out = _run(dst, feeds)
    s = feeds["root"] + feeds["skip"]
    want = s - (s @ d.T) @ d + add
    np.testing.assert_allclose(out["resid"], want, atol=1e-5)
    np.testing.assert_allclose(out["norm"], _rms_norm(want, w), atol=1e-4)


def test_zero_row_is_off_alongside_a_real_row(graphs):
    # A zero row contributes nothing, so [d; 0] removes exactly what [d] removes.
    _, dst = graphs
    d = _orthonormal_rows(1)
    padded = np.concatenate([d, np.zeros((1, H), np.float32)])
    one, two = _run(dst, _feeds(direction=d)), _run(dst, _feeds(direction=padded))
    np.testing.assert_allclose(two["resid"], one["resid"], atol=1e-6)


def test_missing_node_is_an_error(tmp_path):
    src = tmp_path / "m.onnx"
    _tiny_model(src)
    with pytest.raises(SystemExit, match="expected fused node"):
        patch(str(src), str(tmp_path / "x.onnx"), [5])


@pytest.mark.parametrize(
    "inputs, outputs, msg",
    [
        (("root", "skip", "w", "b"), ("norm", "", "", "resid"), "bias input"),
        (("root", "skip", "w"), ("norm", "mean", "", "resid"), "mean/inv_std_var"),
        (("root", "skip", "w"), ("norm", "", "inv_std", "resid"), "mean/inv_std_var"),
        (("root", "skip", "w"), ("norm", "", ""), "residual output is not exposed"),
    ],
)
def test_unsupported_fused_node_is_an_error(tmp_path, inputs, outputs, msg):
    src = tmp_path / "m.onnx"
    _tiny_model(src, inputs, outputs)
    with pytest.raises(SystemExit, match=msg):
        patch(str(src), str(tmp_path / "x.onnx"), [0])


def test_duplicate_layers_are_an_error(tmp_path):
    src = tmp_path / "m.onnx"
    _tiny_model(src)
    with pytest.raises(SystemExit, match="duplicate block"):
        patch(str(src), str(tmp_path / "x.onnx"), [0, 0])
