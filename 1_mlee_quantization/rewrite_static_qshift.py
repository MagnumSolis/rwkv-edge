"""Static Q-shift rewrite (approved option (a), doc 10 Review decision).

Replaces every ScatterND in the Q-shift rolls of vrwkv_tiny_sim_clean.onnx with
static Slice+Concat ops on a constant-indices pattern, producing
vrwkv_tiny_static_raw.onnx (then onnxsim -> vrwkv_tiny_static.onnx).

Pattern verified on the clean graph (192 ScatterND nodes, reduction='none'):
    ScatterND(data, indices_const, updates)
where indices_const is an int64 tensor of shape (N, 1) holding a contiguous
ascending range [s, e). ScatterND semantics with reduction='none' therefore
reduce to a contiguous block overwrite along axis 0:

    out = Concat(data[0:s], updates, data[e:L])

which Slice+Concat computes with primitive ops only. The rewrite is per-scatter
and mechanical; bit-exactness is enforced by the external gate script
(gate/static_gate_cosine.py, cosine >= 0.99999 on 10 diverse inputs).
"""
import sys
import numpy as np
import onnx
from onnx import helper, numpy_helper

SRC = "/home/visionary-solis/qnn/vrwkv_tiny_sim_clean.onnx"
DST = "/home/visionary-solis/qnn/vrwkv_tiny_static_raw.onnx"
# optional argv overrides (same rewrite, other graphs — e.g. the cumsum export):
#   python rewrite_static_qshift.py <src.onnx> <dst.onnx>
if len(sys.argv) == 3:
    SRC, DST = sys.argv[1], sys.argv[2]


def tensor_shape(name, inits, shapes):
    if name in inits:
        return list(inits[name].dims)
    if name in shapes:
        return [d.dim_value for d in shapes[name].type.tensor_type.shape.dim]
    return None


def main():
    model = onnx.load(SRC)
    graph = model.graph
    inits = {i.name: i for i in graph.initializer}
    inferred = onnx.shape_inference.infer_shapes(model)
    shapes = {v.name: v for v in inferred.graph.value_info}

    new_nodes = []
    n_rewritten = 0
    uid = [0]

    def const_i64(name, vals):
        return numpy_helper.from_array(np.asarray(vals, dtype=np.int64), name)

    for node in graph.node:
        if node.op_type != "ScatterND":
            new_nodes.append(node)
            continue

        data, indices, updates = node.input[0], node.input[1], node.input[2]
        # reduction must be 'none' (or absent) for overwrite semantics
        red = [a.s.decode() for a in node.attribute if a.name == "reduction"]
        assert red in ([], ["none"]), (node.name, red)

        assert indices in inits, (node.name, "indices not an initializer")
        idx = numpy_helper.to_array(inits[indices]).flatten().tolist()
        if idx == []:
            # no-op scatter (empty indices/updates — the q-shift zero-roll case):
            # data passes through unchanged (verified pattern from the sim_clean
            # repair, doc 10 step "Proof by minimal repair").
            new_nodes.append(helper.make_node(
                "Identity", [data], [node.output[0]], name=f"{node.name}_noop_id"))
            n_rewritten += 1
            continue
        assert idx == list(range(idx[0], idx[0] + len(idx))), (node.name, "non-contiguous indices")
        s, e = idx[0], idx[0] + len(idx)

        ds = tensor_shape(data, inits, shapes)
        us = tensor_shape(updates, inits, shapes)
        assert ds is not None and us is not None, (node.name, "shape unknown", data, updates)
        L = ds[0]
        assert us[0] == e - s and us[1:] == ds[1:], (node.name, "update shape mismatch", ds, us)

        pieces = []
        pre_name = f"{node.output[0]}_static_pre"
        post_name = f"{node.output[0]}_static_post"
        if s > 0:
            new_nodes.append(helper.make_node(
                "Slice", [data, "qshift_start0", f"qshift_ends_s{uid[0]}", "qshift_ax0"],
                [pre_name], name=f"{node.name}_slice_pre"))
            graph.initializer.append(const_i64(f"qshift_ends_s{uid[0]}", [s]))
            pieces.append(pre_name)
        pieces.append(updates)
        if e < L:
            new_nodes.append(helper.make_node(
                "Slice", [data, f"qshift_ends_e{uid[0]}", f"qshift_ends_L{uid[0]}", "qshift_ax0"],
                [post_name], name=f"{node.name}_slice_post"))
            graph.initializer.append(const_i64(f"qshift_ends_e{uid[0]}", [e]))
            graph.initializer.append(const_i64(f"qshift_ends_L{uid[0]}", [L]))
            pieces.append(post_name)
        new_nodes.append(helper.make_node(
            "Concat", pieces, [node.output[0]], axis=0, name=f"{node.name}_concat"))
        uid[0] += 1
        n_rewritten += 1

    graph.initializer.append(const_i64("qshift_start0", [0]))
    graph.initializer.append(const_i64("qshift_ax0", [0]))

    del graph.node[:]
    graph.node.extend(new_nodes)
    onnx.checker.check_model(model)
    onnx.save(model, DST)
    print(f"rewrote {n_rewritten} ScatterND -> Slice+Concat; saved {DST}")

    m2 = onnx.load(DST)
    ops = {}
    for n in m2.graph.node:
        ops[n.op_type] = ops.get(n.op_type, 0) + 1
    print("op counts:", {k: v for k, v in sorted(ops.items())})
    assert ops.get("ScatterND", 0) == 0, "ScatterND remains"


if __name__ == "__main__":
    sys.exit(main())
