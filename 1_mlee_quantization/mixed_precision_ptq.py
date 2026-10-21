#!/usr/bin/env python3
"""Mixed-precision static PTQ for VRWKV-Tiny ONNX.

Pipeline (per the Notion Quantization RWKV page / session-log decisions):
  1. Naive full-INT8 first: quantize all MatMul/Conv with static activation
     calibration -> measure cosine vs FP32 (documents the collapse data point).
  2. Mixed precision: keep the recurrent WKV subgraph in float by excluding the
     MatMul nodes whose inputs are produced by the WKV elementwise chain
     (Exp/Mul/Where/Max fusions). INT8 stays on the bulk GEMM projections.

Calibration data: by default synthetic gaussian frames (pipeline validation).
For the real benchmark run, pass --calib_dir with .npy files of shape
(1,3,224,224) preprocessed frames (100-200 per the methodology).

Usage:
  python mixed_precision_ptq.py --onnx vrwkv_tiny.onnx --mode naive
  python mixed_precision_ptq.py --onnx vrwkv_tiny.onnx --mode mixed
"""
import argparse
import glob
import os
import sys

import numpy as np
import onnx
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod,
                                      QuantFormat, QuantType,
                                      quantize_static)

INPUT_SHAPE = (1, 3, 224, 224)


def load_model(path):
    model = onnx.load(path)
    if model.graph.node and any(n.op_type == "MatMul" for n in model.graph.node):
        return model, None
    return None, None


class FrameReader(CalibrationDataReader):
    def __init__(self, num, calib_dir=None, seed=0):
        self.rewind()
        self.num = num
        self.calib_dir = calib_dir
        self.files = sorted(glob.glob(os.path.join(calib_dir, "*.npy"))) if calib_dir else []
        self.rng = np.random.default_rng(seed)
        if calib_dir and not self.files:
            sys.exit(f"[error] no .npy files in {calib_dir}")

    def get_next(self):
        if self.i >= self.num:
            return None
        if self.files:
            f = self.files[self.i % len(self.files)]
            x = np.load(f).astype(np.float32)
            if x.shape != INPUT_SHAPE:
                sys.exit(f"[error] {f} has shape {x.shape}, expected {INPUT_SHAPE}")
        else:
            x = self.rng.standard_normal(INPUT_SHAPE).astype(np.float32)
        self.i += 1
        return {"input": x}  # name fixed by export_onnx.py

    def rewind(self):
        self.i = 0


def wkv_sensitive_matmuls(model):
    """MatMul nodes whose non-weight input descends from the WKV elementwise
    chain (Exp/Where/Max/ScatterND) -> keep these in float (mixed precision)."""
    producers = {}
    for n in model.graph.node:
        for o in n.output:
            producers[o] = (n.op_type, n.name)
    wkv_ops = {"Exp", "Where", "Max", "ScatterND", "Scatter", "GatherElements"}
    excluded = []
    for n in model.graph.node:
        if n.op_type != "MatMul":
            continue
        src = None
        for inp in n.input:
            t = model.graph.output.name if False else inp
            info = producers.get(inp)
            if info and info[0] in wkv_ops:
                src = info[0]
                break
        if src:
            excluded.append(n.name)
    return excluded


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--mode", choices=["naive", "mixed"], default="naive")
    ap.add_argument("--num", type=int, default=150)
    ap.add_argument("--calib_dir", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    base = os.path.splitext(args.onnx)[0]
    out = args.out or f"{base}_{args.mode}_int8.onnx"

    model = onnx.load(args.onnx)
    graph = model.graph
    input_name = graph.input[0].name if graph.input else "input"
    reader_cls = FrameReader
    if input_name != "input":
        class _R(FrameReader):
            def get_next(self):
                d = super().get_next()
                return {input_name: d["input"]} if d else None
        reader_cls = _R
    reader = reader_cls(args.num, args.calib_dir, args.seed)

    nodes_to_exclude = []
    if args.mode == "mixed":
        nodes_to_exclude = wkv_sensitive_matmuls(model)
        print(f"[mixed] excluding {len(nodes_to_exclude)} WKV-feeding MatMuls from INT8")

    quantize_static(
        model_input=args.onnx,
        model_output=out,
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        calibrate_method=CalibrationMethod.MinMax,
        nodes_to_exclude=nodes_to_exclude,
        per_channel=True,
    )
    print(f"[ok] wrote {out}")

    import onnxruntime as ort
    fp = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
    q = ort.InferenceSession(out, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(123)
    cosines = []
    for k in range(20):
        x = rng.standard_normal(INPUT_SHAPE).astype(np.float32)
        yf = fp.run(None, {input_name: x})[0].ravel()
        yq = q.run(None, {input_name: x})[0].ravel()
        cos = float(np.dot(yf, yq) / (np.linalg.norm(yf) * np.linalg.norm(yq) + 1e-12))
        cosines.append(cos)
    c = float(np.mean(cosines))
    print(f"[verify] {args.mode}: mean cosine FP32 vs INT8 over 20 frames = {c:.6f} "
          f"(min {min(cosines):.6f})")
    if c < 0.98:
        print("[warn] cosine below 0.98 target — inspect sqnr_profile.py output")


if __name__ == "__main__":
    main()
