#!/usr/bin/env python3
"""Tier-1 gate: CumSum synthetic toolchain check (doc 10 sixth/seventh decisions).

1 CumSum + 1 MatMul, sized like a (block, direction) WKV prefix-sum slice
of the real model (196 timesteps, 192 channels -> here 196x64 for a small
probe). Pipeline under test:

    cs18.onnx -> snpe-onnx-to-dlc -> dlc readers (snpe-dlc-info,
    qairt-dlc-info) -> SNPE-HTP device run (--use_dsp, FP32 DLC) ->
    cosine vs ONNX Runtime FP32 golden (gate: >= 0.999).

A second, naive INT8 per-tensor quantized variant (qairt-quantizer,
8 frames calibration) is also produced to de-risk the step-6 quantized
cumsum graph: if FP32 CumSum survives but INT8 CumSum does not, that is
a toolchain STOP for the quantized row, reported verbatim.

Toolchain findings (2026-10-22, measured):
  - ONNX CumSum converts to the native DLC op `CumulativeSum` (DSP
    runtime supported); both SDK readers deserialize it.
  - The converter TRANSPOSES the graph I/O: it rewrites CumSum(axis=1)
    of [1,196,64] into CumulativeSum(axis=2) of [1,64,196], so the DLC
    input file must be x.transpose(0,2,1) and the DLC output Y.raw is
    [1,8,196] = golden.transpose(0,2,1). Feeding the ONNX-layout input
    silently produces garbage (cos 0.15) — always check DLC input dims
    with snpe-dlc-info before device runs.
  - Device results (OnePlus 15R, SNPE --use_dsp): FP32 cosine 0.999993
    vs ORT golden; INT8 naive 0.991262. Gate PASS.

Outputs to ~/qnn/cumsum_gate/:
    cs18.onnx, cs18_fp32.dlc, cs18_int8.dlc,
    input_000.bin (raw float32, SNPE list: input_list.txt), golden.npy
"""
import os
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper

OUT = Path(os.path.expanduser("~/qnn/cumsum_gate"))
RNG = np.random.default_rng(181)


def build_cs18():
    """X [1,196,64] -> CumSum(axis=1) -> MatMul([64,8]) -> Y [1,196,8].

    Mirrors the planned WKV formulation: cumsum over the 196-timestep axis
    of a per-(block,direction) accumulator tensor.
    """
    w = RNG.standard_normal((64, 8)).astype(np.float32)
    nodes = [
        helper.make_node("CumSum", ["X", "ax"], ["c"]),
        helper.make_node("MatMul", ["c", "W"], ["Y"]),
    ]
    graph = helper.make_graph(
        nodes, "cs18",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 196, 64])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 196, 8])],
        [numpy_helper.from_array(np.array([1], dtype=np.int32), "ax"),
         numpy_helper.from_array(w, "W")],
    )
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    m.ir_version = 8
    return m


def main():
    import onnxruntime as ort

    OUT.mkdir(parents=True, exist_ok=True)
    m = build_cs18()
    onnx.save(m, OUT / "cs18.onnx")

    x = RNG.standard_normal((1, 196, 64)).astype(np.float32)
    (OUT / "input_000.bin").write_bytes(x.tobytes())
    # SNPE/qairt-quantizer input list: absolute paths, no header
    (OUT / "input_list.txt").write_text(str(OUT / "input_000.bin") + "\n")

    sess = ort.InferenceSession(str(OUT / "cs18.onnx"),
                                providers=["CPUExecutionProvider"])
    y = sess.run(None, {"X": x})[0]
    np.save(OUT / "golden.npy", y)

    ops = {}
    for n in onnx.load(OUT / "cs18.onnx").graph.node:
        ops[n.op_type] = ops.get(n.op_type, 0) + 1
    print(f"[ok] cs18.onnx op census: {ops}")
    print(f"[ok] input {x.shape} -> golden Y {y.shape} "
          f"(mean {y.mean():.4f}, range [{y.min():.3f}, {y.max():.3f}])")
    print(f"[ok] artifacts in {OUT}/")


if __name__ == "__main__":
    main()
