#!/usr/bin/env python3
"""Count multiply-accumulates (MACs) and parameters of a static ONNX graph.

Counts Conv (out_elems * Cin/groups * kH * kW), ConvTranspose, MatMul and Gemm from
shape inference. Elementwise ops, Resize and concat are not MACs and are not counted.
Also prints the analytic RRDBNet x4 figure for --analytic HxW so gate E3 can compare.

Usage:
    python 3_edge_demo/common/count_macs.py model.onnx [--analytic 128]
"""
import argparse
import json
from collections import defaultdict

import numpy as np
import onnx
from onnx import shape_inference


def shapes_of(model):
    inf = shape_inference.infer_shapes(model, strict_mode=False)
    out = {}
    for vi in list(inf.graph.value_info) + list(inf.graph.input) + list(inf.graph.output):
        dims = [d.dim_value for d in vi.type.tensor_type.shape.dim]
        out[vi.name] = dims
    for init in model.graph.initializer:
        out[init.name] = list(init.dims)
    return out


def count(model):
    sh = shapes_of(model)
    by_op = defaultdict(lambda: [0, 0])
    per_node = []
    for n in model.graph.node:
        macs = 0
        if n.op_type == "Conv":
            w = sh[n.input[1]]                       # [Cout, Cin/g, kH, kW]
            o = sh[n.output[0]]                      # [N, Cout, H, W]
            assert all(d > 0 for d in o), f"{n.name}: unknown output shape {o}"
            macs = int(np.prod(o)) * int(np.prod(w[1:]))
        elif n.op_type == "ConvTranspose":
            w = sh[n.input[1]]                       # [Cin, Cout/g, kH, kW]
            i = sh[n.input[0]]
            macs = int(np.prod(i)) * int(np.prod(w[1:]))
        elif n.op_type in ("MatMul", "Gemm"):
            a, b = sh[n.input[0]], sh[n.input[1]]
            macs = int(np.prod(a)) * b[-1]
        if macs:
            by_op[n.op_type][0] += 1
            by_op[n.op_type][1] += macs
            per_node.append((n.name or n.output[0], n.op_type, macs))
    # parameters = initializers consumed by weight-bearing ops; other initializers are
    # graph constants (Resize scales, the 0.2 residual scalar) and are not parameters
    weight_inputs = {i for n in model.graph.node
                     if n.op_type in ("Conv", "ConvTranspose", "MatMul", "Gemm")
                     for i in n.input[1:]}
    params = sum(int(np.prod(i.dims)) for i in model.graph.initializer
                 if i.name in weight_inputs)
    total = sum(v[1] for v in by_op.values())
    return total, params, dict(by_op), per_node


def analytic_rrdbnet_x4(h, w, nf=64, gc=32, nb=23):
    """MACs of RRDBNet x4 at input HxW (3x3 convs, same padding)."""
    px = h * w
    rdb = 9 * (nf * gc + (nf + gc) * gc + (nf + 2 * gc) * gc + (nf + 3 * gc) * gc
               + (nf + 4 * gc) * nf)
    body = 3 * nb * rdb * px
    conv_first = 9 * 3 * nf * px
    conv_body = 9 * nf * nf * px
    up1 = 9 * nf * nf * (4 * px)
    up2 = 9 * nf * nf * (16 * px)
    hr = 9 * nf * nf * (16 * px)
    last = 9 * nf * 3 * (16 * px)
    parts = {"conv_first": conv_first, "body": body, "conv_body": conv_body, "conv_up1": up1,
             "conv_up2": up2, "conv_hr": hr, "conv_last": last}
    return sum(parts.values()), parts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("onnx")
    ap.add_argument("--analytic", type=int, default=None, help="input side for the formula")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    model = onnx.load(args.onnx)
    total, params, by_op, per_node = count(model)
    print(f"{args.onnx}: nodes {len(model.graph.node)}  params {params:,}  "
          f"MACs {total:,} = {total / 1e9:.3f} GMAC")
    for op, (n, m) in sorted(by_op.items(), key=lambda kv: -kv[1][1]):
        print(f"  {op:14s} x{n:4d}  {m / 1e9:.3f} GMAC")
    rec = {"onnx": args.onnx, "nodes": len(model.graph.node), "params": params, "macs": total,
           "gmac": total / 1e9, "by_op": by_op}
    if args.analytic:
        a, parts = analytic_rrdbnet_x4(args.analytic, args.analytic)
        rel = abs(total - a) / a
        print(f"analytic RRDBNet x4 @ {args.analytic}x{args.analytic}: {a:,} = {a / 1e9:.3f} GMAC"
              f"  rel diff {rel:.5%}")
        rec.update(analytic_macs=a, analytic_parts=parts, rel_diff=rel)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(rec, f, indent=2)
    return rec


if __name__ == "__main__":
    main()
