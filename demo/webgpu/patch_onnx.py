"""Add run-time residual-stream steering inputs to an onnx-community Qwen3.5 decoder.

For each patched decoder block k the fused ``SkipSimplifiedLayerNormalization``
at the input of block k + 1 (which computes the residual ``s = h_k + mlp_k``)
is replaced by explicit nodes:

    s' = s - (s D_k^T) D_k + a_k
    out_0 = SimplifiedLayerNormalization(s')   # what block k + 1 reads
    out_3 = s'                                 # residual carried forward

``a_k`` (``tenet_add.k``, shape [hidden]) and ``D_k`` (``tenet_dir.k``, shape
[r, hidden] with a free rank r per block) are new float32 graph inputs. Feeding
a zero ``a_k`` and one zero row for ``D_k`` leaves the residual unchanged, so one
patched graph serves both the stock and the steered column; a zero row of
``D_k`` is "off". The rows of ``D_k`` must be orthonormal for a full rank-r
subspace ablation (format 0.1 ``ablate`` with alpha 1). Each patched block also gets an
extra graph output ``tenet_resid.k`` (the edited residual) for capture.

Block k ranges over 0 .. num_layers - 2. The last block's residual feeds the
final norm, not a ``layers.{k+1}`` node, so it cannot be steered by this patch.

The patch refuses a fused node that uses the optional ``bias`` input or the
optional mean / inv_std_var outputs, since the rewrite would drop them.

Only the small ``.onnx`` protobuf is rewritten; the weight file
(``*.onnx_data``) is referenced unchanged, so the patched graph must sit next
to the original weight file.
"""

from __future__ import annotations

import argparse

import onnx
from onnx import TensorProto, helper


def patch(src: str, dst: str, layers: list[int]) -> None:
    if len(set(layers)) != len(layers):
        raise SystemExit(f"duplicate block in --layers: {layers}")
    model = onnx.load(src, load_external_data=False)
    graph = model.graph
    nodes = {n.name: n for n in graph.node}
    hidden = None
    for inp in graph.input:
        if inp.name == "inputs_embeds":
            hidden = inp.type.tensor_type.shape.dim[2].dim_value
    if not hidden:
        raise SystemExit("inputs_embeds with a static hidden size not found")

    for k in layers:
        name = f"/model/layers.{k + 1}/input_layernorm/SkipLayerNorm"
        old = nodes.get(name)
        if old is None or old.op_type != "SkipSimplifiedLayerNormalization":
            raise SystemExit(f"block {k}: expected fused node {name}")
        if len(old.input) > 3 and old.input[3]:
            raise SystemExit(f"block {k}: fused node has a bias input; refusing to drop it")
        if any(len(old.output) > i and old.output[i] for i in (1, 2)):
            raise SystemExit(
                f"block {k}: fused node exposes mean/inv_std_var; refusing to drop them"
            )
        root, skip, weight = old.input[0], old.input[1], old.input[2]
        if len(old.output) < 4 or not old.output[3]:
            raise SystemExit(f"block {k}: residual output is not exposed")
        out0, out3 = old.output[0], old.output[3]
        eps = next(a.f for a in old.attribute if a.name == "epsilon")
        p = f"/tenet/block{k}"
        add_in, dir_in = f"tenet_add.{k}", f"tenet_dir.{k}"
        graph.input.extend(
            [
                helper.make_tensor_value_info(add_in, TensorProto.FLOAT, [hidden]),
                helper.make_tensor_value_info(
                    dir_in, TensorProto.FLOAT, [f"tenet_rank_{k}", hidden]
                ),
            ]
        )
        new = [
            helper.make_node("Add", [root, skip], [f"{p}/sum"], name=f"{p}/Sum"),
            helper.make_node("Transpose", [dir_in], [f"{p}/dT"], name=f"{p}/DirT", perm=[1, 0]),
            helper.make_node("MatMul", [f"{p}/sum", f"{p}/dT"], [f"{p}/coef"], name=f"{p}/Coef"),
            helper.make_node("MatMul", [f"{p}/coef", dir_in], [f"{p}/proj"], name=f"{p}/Proj"),
            helper.make_node(
                "Sub", [f"{p}/sum", f"{p}/proj"], [f"{p}/ablated"], name=f"{p}/Ablate"
            ),
            helper.make_node("Add", [f"{p}/ablated", add_in], [out3], name=f"{p}/AddVec"),
            helper.make_node(
                "SimplifiedLayerNormalization",
                [out3, weight],
                [out0],
                name=f"{p}/Norm",
                axis=-1,
                epsilon=eps,
                stash_type=1,
            ),
            helper.make_node("Identity", [out3], [f"tenet_resid.{k}"], name=f"{p}/Capture"),
        ]
        graph.output.append(
            helper.make_tensor_value_info(f"tenet_resid.{k}", TensorProto.FLOAT, None)
        )
        idx = list(graph.node).index(old)
        graph.node.remove(old)
        for offset, node in enumerate(new):
            graph.node.insert(idx + offset, node)

    onnx.save(model, dst)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--layers", default="all", help="comma list of block indices, or 'all'")
    ap.add_argument("--num-layers", type=int, default=24)
    args = ap.parse_args()
    if args.layers == "all":
        layers = list(range(args.num_layers - 1))
    else:
        layers = [int(x) for x in args.layers.split(",")]
    patch(args.src, args.dst, layers)
    print(f"patched blocks {layers} -> {args.dst}")


if __name__ == "__main__":
    main()
