"""On-device synthetic isolation models (doc 10 second-rewrite review decision).

Builds three small ONNX models + raw inputs and 8-frame calibration sets,
faithful to the classes used by vrwkv_tiny_static.onnx:

  ge18   : 1 GatherElements (data [1,32,7,192], static int64 indices
           [1,32,1,192] axis=2 — the model's WKV last-k usage) + MatMul
  wh18   : 100 chained Where ops (static bool cond, dynamic X, zeros
           false-branch — the model's WKV mask usage) + MatMul
  scon18 : the static-rewrite pattern: Slice(updates) + Slice + Slice +
           Concat(axis=0) (out = Concat(data[:1], updates, data[3:])) + MatMul

Outputs to ~/qnn/iso/. Each model then runs through the full pipeline:
convert -> naive INT8 per-tensor quantize -> HTP compile (v81/sm8845) ->
push -> qnn-net-run on the OnePlus 15R.
"""
import os
import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper

OUT = os.path.expanduser("~/qnn/iso")
RNG = np.random.default_rng(18)


def build_ge18():
    # GatherElements usage copied from the model: data [1,32,7,192],
    # indices const [1,32,1,192] (all 6), axis=2 -> [1,32,1,192]
    idx = np.full((1, 32, 1, 192), 6, dtype=np.int64)
    w = RNG.standard_normal((6144, 8)).astype(np.float32)
    nodes = [
        helper.make_node("GatherElements", ["X", "idx"], ["g"], axis=2),
        helper.make_node("Reshape", ["g", "rshape"], ["r"]),
        helper.make_node("MatMul", ["r", "W"], ["Y"]),
    ]
    graph = helper.make_graph(
        nodes, "ge18",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 32, 7, 192])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 8])],
        [numpy_helper.from_array(idx, "idx"),
         numpy_helper.from_array(np.array([1, 6144], dtype=np.int64), "rshape"),
         numpy_helper.from_array(w, "W")],
    )
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    m.ir_version = 8
    return m, [("X", (1, 32, 7, 192))]


def build_wh18():
    w = RNG.standard_normal((16, 8)).astype(np.float32)
    nodes = []
    inits = [numpy_helper.from_array(w, "W"),
             numpy_helper.from_array(np.zeros((1, 16), dtype=np.float32), "zeros")]
    cur = "X"
    for i in range(100):
        # alternating static bool conds (mixed values: not foldable)
        cond = np.tile(np.array([[True, False]]), (1, 8)).astype(bool) if i % 2 == 0 \
            else (~np.tile(np.array([[True, False]]), (1, 8))).astype(bool)
        inits.append(numpy_helper.from_array(cond, f"cond_{i}"))
        nodes.append(helper.make_node("Where", [f"cond_{i}", cur, "zeros"], [f"xw_{i}"]))
        cur = f"xw_{i}"
    nodes.append(helper.make_node("MatMul", [cur, "W"], ["Y"]))
    graph = helper.make_graph(
        nodes, "wh18",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 16])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 8])],
        inits,
    )
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    m.ir_version = 8
    return m, [("X", (1, 16))]


def build_wh18b():
    # non-degenerate Where chain: two alternating mixed cond patterns
    # (never complementary -> values persist, ranges stay nonzero).
    # First attempt (wh18) used complementary patterns + zeros and its
    # activations collapsed to exactly 0 after 2 ops -> cDSP crash was
    # a suspected zero-range-encoding artifact, not op-class evidence.
    w = RNG.standard_normal((16, 8)).astype(np.float32)
    nodes = []
    inits = [numpy_helper.from_array(w, "W"),
             numpy_helper.from_array(np.zeros((1, 16), dtype=np.float32), "zeros")]
    cur = "X"
    a = np.array([[True, False] * 8], dtype=bool)
    b = np.array([[True, True, False, False] * 4], dtype=bool)
    for i in range(100):
        cond = a if i % 2 == 0 else b
        inits.append(numpy_helper.from_array(cond, f"cond_{i}"))
        nodes.append(helper.make_node("Where", [f"cond_{i}", cur, "zeros"], [f"xw_{i}"]))
        cur = f"xw_{i}"
    nodes.append(helper.make_node("MatMul", [cur, "W"], ["Y"]))
    graph = helper.make_graph(
        nodes, "wh18b",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 16])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 8])],
        inits,
    )
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    m.ir_version = 8
    return m, [("X", (1, 16))]


def build_mul18():
    # control: 100 chained Mul + MatMul (same shapes as wh18/wh18b), no
    # exotic ops. Built to test whether INT8-quantized synthetics fail
    # regardless of op class (they do) while the FP32 build runs.
    rng = np.random.default_rng(118)
    w = rng.standard_normal((16, 8)).astype(np.float32)
    nodes, inits = [], [numpy_helper.from_array(w, "W")]
    cur = "X"
    for i in range(100):
        c = rng.uniform(0.9, 1.1, (1, 16)).astype(np.float32)
        inits.append(numpy_helper.from_array(c, f"c_{i}"))
        nodes.append(helper.make_node("Mul", [cur, f"c_{i}"], [f"xm_{i}"]))
        cur = f"xm_{i}"
    nodes.append(helper.make_node("MatMul", [cur, "W"], ["Y"]))
    graph = helper.make_graph(
        nodes, "mul18",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 16])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 8])],
        inits,
    )
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    m.ir_version = 8
    return m, [("X", (1, 16))]


def build_matq18():
    # Track-2 decisive cell (third review decision): ONE MatMul, nothing
    # else, INT8 per-tensor. Even this fails on-device (with and without
    # snpe-dlc-graph-prepare) -> quantized execution itself is broken on
    # this stack; it is not op content or graph size.
    rng = np.random.default_rng(11)
    w = rng.standard_normal((16, 8)).astype(np.float32)
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["X", "W"], ["Y"])], "matq18",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 16])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 8])],
        [numpy_helper.from_array(w, "W")],
    )
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    m.ir_version = 8
    return m, [("X", (1, 16))]


def build_scon18():
    # rewrite pattern: out = Concat(data[0:1], updates[1:3], data[3:4], axis=0)
    w = RNG.standard_normal((192, 8)).astype(np.float32)
    nodes = [
        helper.make_node("Slice", ["D", "s0", "e1", "ax0"], ["p"]),        # data[0:1]
        helper.make_node("Slice", ["D", "s1", "e3", "ax0"], ["u"]),        # updates = data[1:3]
        helper.make_node("Slice", ["D", "s3", "e4", "ax0"], ["q"]),        # data[3:4]
        helper.make_node("Concat", ["p", "u", "q"], ["c"], axis=0),
        helper.make_node("Reshape", ["c", "rshape"], ["r"]),
        helper.make_node("MatMul", ["r", "W"], ["Y"]),
    ]
    graph = helper.make_graph(
        nodes, "scon18",
        [helper.make_tensor_value_info("D", TensorProto.FLOAT, [4, 48])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 8])],
        [numpy_helper.from_array(w, "W"),
         numpy_helper.from_array(np.array([0], dtype=np.int64), "s0"),
         numpy_helper.from_array(np.array([1], dtype=np.int64), "e1"),
         numpy_helper.from_array(np.array([1], dtype=np.int64), "s1"),
         numpy_helper.from_array(np.array([3], dtype=np.int64), "e3"),
         numpy_helper.from_array(np.array([3], dtype=np.int64), "s3"),
         numpy_helper.from_array(np.array([4], dtype=np.int64), "e4"),
         numpy_helper.from_array(np.array([0], dtype=np.int64), "ax0"),
         numpy_helper.from_array(np.array([1, 192], dtype=np.int64), "rshape")],
    )
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    m.ir_version = 8
    return m, [("D", (4, 48))]


def main():
    os.makedirs(OUT, exist_ok=True)
    for name, builder in [("ge18", build_ge18), ("wh18", build_wh18),
                          ("wh18b", build_wh18b), ("mul18", build_mul18),
                          ("matq18", build_matq18), ("scon18", build_scon18)]:
        m, inputs = builder()
        onnx.checker.check_model(m)
        path = os.path.join(OUT, f"{name}.onnx")
        onnx.save(m, path)
        # calibration + device inputs (raw float32 LE)
        calib_list = []
        for k in range(8):
            for tname, shape in inputs:
                x = RNG.standard_normal(shape).astype(np.float32)
                fn = os.path.join(OUT, f"calib_{name}_{k}.bin")
                x.tofile(fn)
                calib_list.append(fn)
                break  # single-input models
        with open(os.path.join(OUT, f"calib_{name}_list.txt"), "w") as f:
            f.write("\n".join(calib_list) + "\n")
        # device input + qnn-net-run list ("# tensor" header)
        tname, shape = inputs[0]
        x = RNG.standard_normal(shape).astype(np.float32)
        x.tofile(os.path.join(OUT, f"in_{name}.bin"))
        with open(os.path.join(OUT, f"list_{name}.txt"), "w") as f:
            f.write(f"# {tname}\nin_{name}.bin\n")
        print(f"built {path} (inputs {inputs})")
    print("done")


if __name__ == "__main__":
    main()
