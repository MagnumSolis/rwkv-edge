#!/usr/bin/env python3
"""Layer-wise SQNR sensitivity profile: FP32 vs INT8 ONNX models.

Augments the FP32 model with every MatMul node's output as a graph output,
runs identical inputs through both models, and ranks nodes by SQNR
(dB). Low-SQNR nodes are the evidence-driven candidates for the
nodes-to-exclude list in mixed_precision_ptq.py.

Usage:
  python sqnr_profile.py --fp32 vrwkv_tiny.onnx --int8 vrwkv_tiny_naive_int8.onnx \
      --num 20 --out sqnr_report.csv
"""
import argparse
import os

import numpy as np
import onnx
import onnxruntime as ort

INPUT_SHAPE = (1, 3, 224, 224)


def sqnr_db(x, y):
    noise = x - y
    p_sig = float(np.sum(x.astype(np.float64) ** 2))
    p_noise = float(np.sum(noise.astype(np.float64) ** 2))
    if p_noise == 0:
        return float("inf")
    return 10.0 * np.log10(p_sig / p_noise)


def augmented_model(model, input_name):
    """Add every MatMul output as a graph output (deduped)."""
    outputs = {o.name for o in model.graph.output}
    added, seen = [], set()
    for n in model.graph.node:
        if n.op_type in ("MatMul", "Conv", "LayerNormalization") and n.name:
            for o in n.output:
                if o and o not in seen and o not in outputs:
                    vi = onnx.helper.make_tensor_value_info(o, onnx.TensorProto.UNDEFINED, None)
                    model.graph.output.append(vi)
                    seen.add(o)
                    added.append((n.name, n.op_type, o))
    return added


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fp32", required=True)
    ap.add_argument("--int8", required=True)
    ap.add_argument("--num", type=int, default=20)
    ap.add_argument("--out", default="sqnr_report.csv")
    ap.add_argument("--seed", type=int, default=123)
    args = ap.parse_args()

    model = onnx.load(args.fp32)
    input_name = model.graph.input[0].name
    added = augmented_model(model, input_name)
    aug_path = "/tmp/_sqnr_aug.onnx"
    onnx.save(model, aug_path)

    fp = ort.InferenceSession(aug_path, providers=["CPUExecutionProvider"])
    fp_out_names = [o.name for o in fp.get_outputs()]

    q_model = onnx.load(args.int8)
    augmented_model(q_model, input_name)
    q_aug_path = "/tmp/_sqnr_aug_int8.onnx"
    onnx.save(q_model, q_aug_path)
    q = ort.InferenceSession(q_aug_path, providers=["CPUExecutionProvider"])
    q_out_names = {o.name: i for i, o in enumerate(q.get_outputs())}

    rng = np.random.default_rng(args.seed)
    rows = []
    acc = {a[2]: [] for a in added}
    missing = 0
    for _ in range(args.num):
        x = rng.standard_normal(INPUT_SHAPE).astype(np.float32)
        yf = fp.run(None, {input_name: x})
        yq = q.run(None, {input_name: x})
        fmap = dict(zip(fp_out_names, yf))
        qmap = dict(zip(q_out_names, yq))
        for _, _, out_name in added:
            if out_name in fmap and out_name in qmap:
                acc[out_name].append(sqnr_db(fmap[out_name], qmap[out_name]))
            else:
                missing += 1

    with open(args.out, "w") as f:
        f.write("node,op,sqnr_db_mean,sqnr_db_min\n")
        for name, op, out_name in added:
            v = acc[out_name]
            if not v:
                continue
            f.write(f"{name},{op},{np.mean(v):.2f},{np.min(v):.2f}\n")

    import csv
    with open(args.out) as f:
        data = sorted(csv.DictReader(f), key=lambda r: float(r["sqnr_db_mean"]))
    print(f"[ok] wrote {args.out} ({len(data)} nodes ranked)")
    print("[worst 15] node, op, SQNR dB (mean/min):")
    for r in data[:15]:
        print(f"  {r['node']}  {r['op']}  {r['sqnr_db_mean']} / {r['sqnr_db_min']}")


if __name__ == "__main__":
    main()
