"""GatherElements rewrite, formulation 2 (doc 10 third review decision, Track 1).

Formulation 1 (flat 1-D data + big-const-index Gather) FAILED HTP float-mode
op creation: probe synthetics show qnn q::Gather accepts ONLY scalar (rank-0)
indices in float graphs (4-element and 192-element 1-D indices both fail;
the model's own 2,304 scalar-index Gathers pass). q::QNN_GatherElements is
likewise float-mode-blocked ("no properties registered" -> "could not create
op" in FP32 compiles, while quantized compiles create it fine).

Formulation 2, per family (all 312 GatherElements have constant indices):

Family A (168 ops): data [1,32,7,192], idx [1,32,1,192] axis=2, values in
  {0} or {0,v}. Two-valued static gather == select between two slices:
      out = Where(idx!=0 mask, Slice(data, v:v+1, axis=2), Slice(data, 0:1, axis=2))
  all-zero idx -> just Slice(data, 0:1, axis=2).

Family B (144 ops): data [1,196,192], idx [1,32,192] axis=1, and idx is
  verified CONSTANT along the last axis -> pure row selection ->
      out = Reshape(P[32,196] one-hot 0/1 const @ Reshape(data,[196,192]),
                    [1,32,192])
  exact for finite data (0*w + 1*x sum preserves x bit-exactly), and MatMul
  is the proven HTP op class.

Output: vrwkv_tiny_static_v2_raw.onnx (then onnxsim -> v2). Verified by the
10-input bit-exact gate (gate/v2_gate_cosine.py).
"""
import sys
import hashlib
import numpy as np
import onnx
from onnx import helper, numpy_helper

SRC = "/home/visionary-solis/qnn/vrwkv_tiny_static.onnx"
DST = "/home/visionary-solis/qnn/vrwkv_tiny_static_v2_raw.onnx"


def main():
    model = onnx.load(SRC)
    graph = model.graph
    inits = {i.name: i for i in graph.initializer}
    inferred = onnx.shape_inference.infer_shapes(model)
    shapes = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
              for v in inferred.graph.value_info}

    dedup = {}

    def shared_init(arr, prefix):
        key = hashlib.md5(arr.tobytes()).hexdigest()
        if key not in dedup:
            name = f"{prefix}_{len(dedup)}"
            graph.initializer.append(numpy_helper.from_array(arr, name))
            dedup[key] = name
        return dedup[key]

    new_nodes = []
    stats = {"A_slice": 0, "A_where": 0, "B_matmul": 0}
    for node in graph.node:
        if node.op_type != "GatherElements":
            new_nodes.append(node)
            continue
        data, idx_name = node.input[0], node.input[1]
        k = [a.i for a in node.attribute if a.name == "axis"][0]
        idx = numpy_helper.to_array(inits[idx_name])
        dshape = shapes.get(data)
        assert dshape is not None, (node.name, "data shape unknown", data)

        if k == 2:  # Family A
            uvals = np.unique(idx)
            assert set(uvals.tolist()) <= {0} or len(uvals) == 2, (node.name, uvals)
            s0 = f"{node.output[0]}_ge2g_s0"
            new_nodes.append(helper.make_node(
                "Slice", [data, "ge2g_st0", "ge2g_en1", "ge2g_ax2"], [s0],
                name=f"{node.name}_slice0"))
            if len(uvals) == 1:  # all-zero -> just the 0-slice
                # rename s0 output to the original output
                new_nodes[-1].output[0] = node.output[0]
                stats["A_slice"] += 1
            else:
                v = int(uvals.max())
                assert uvals.min() == 0
                sv = f"{node.output[0]}_ge2g_sv"
                sname = shared_init(np.array([v], dtype=np.int64), "ge2g_stv")
                ename = shared_init(np.array([v + 1], dtype=np.int64), "ge2g_env")
                new_nodes.append(helper.make_node(
                    "Slice", [data, sname, ename, "ge2g_ax2"], [sv],
                    name=f"{node.name}_slicev"))
                mask = shared_init((idx != 0), "ge2g_mask")
                new_nodes.append(helper.make_node(
                    "Where", [mask, sv, s0], [node.output[0]],
                    name=f"{node.name}_where"))
                stats["A_where"] += 1
        elif k == 1:  # Family B: row selection via one-hot MatMul
            assert idx.shape == (1, 32, 192), (node.name, idx.shape)
            # verify idx constant along last axis
            assert np.all(idx == idx[:, :, :1]), (node.name, "idx varies along l")
            rows = idx[0, :, 0].astype(np.int64)  # [32]
            assert rows.min() >= 0 and rows.max() < dshape[1], node.name
            P = np.zeros((32, dshape[1]), dtype=np.float32)
            P[np.arange(32), rows] = 1.0
            pname = shared_init(P, "ge2g_oh")
            flat = f"{node.output[0]}_ge2g_flat"
            mm_out = f"{node.output[0]}_ge2g_mm"
            d2 = shared_init(np.array([dshape[1], dshape[2]], dtype=np.int64),
                             "ge2g_d2")
            o2 = shared_init(np.array([1, 32, dshape[2]], dtype=np.int64),
                             "ge2g_o2")
            new_nodes.append(helper.make_node(
                "Reshape", [data, d2], [flat], name=f"{node.name}_flat"))
            new_nodes.append(helper.make_node(
                "MatMul", [pname, flat], [mm_out], name=f"{node.name}_mm"))
            new_nodes.append(helper.make_node(
                "Reshape", [mm_out, o2], [node.output[0]], name=f"{node.name}_unflat"))
            stats["B_matmul"] += 1
        else:
            raise AssertionError((node.name, "unexpected axis", k))

    for name, val in [("ge2g_st0", [0]), ("ge2g_en1", [1]), ("ge2g_ax2", [2])]:
        graph.initializer.append(numpy_helper.from_array(
            np.array(val, dtype=np.int64), name))

    del graph.node[:]
    graph.node.extend(new_nodes)
    onnx.checker.check_model(model)
    onnx.save(model, DST)
    print(f"rewrote 312 GatherElements (stats {stats}); saved {DST}")

    import collections
    m2 = onnx.load(DST)
    ops = collections.Counter(n.op_type for n in m2.graph.node)
    print("op counts:", {k_: v for k_, v in sorted(ops.items())})
    assert ops.get("GatherElements", 0) == 0, "GatherElements remains"


if __name__ == "__main__":
    sys.exit(main())
