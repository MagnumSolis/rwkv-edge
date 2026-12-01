#!/usr/bin/env python3
"""Score device output tensors against the host FP32 reference.

For each variant directory of device outputs (Result_<i>/features.raw, the
layout written by snpe-net-run and qnn-net-run), report:

  * cosine vs host FP32 reference (mean and min over frames), the S1 metric;
  * ImageNet top-1 accuracy, using the pretrained classifier the export
    stripped (GlobalAveragePooling -> head.fc, per the mmcls config
    vrwkv_tiny_8xb128_in1k.py; the backbone already applies its final norm);
  * top-1 agreement with the FP32 reference (same predicted class).

The reference comes from onnxruntime on the cumsum ONNX graph (the DLC
source), on the NCHW .npy frames, cached to --cache. Labels come from the
frame manifest written by 2_qnn_hardware_deployment/build_real_frames.py.

Usage (conda env torch: needs numpy, onnxruntime, torch):
  python scripts/eval_outputs.py --bench ~/qnn/real_bench \\
      --onnx ~/qnn/vrwkv_tiny_cumsum_static.onnx \\
      --ckpt ~/qnn/ckpts/vrwkv_t_in1k_224.pth \\
      --variant fp32_snpe=~/qnn/demo_run_X/fp32_snpe \\
      --variant fp32_qnn=~/qnn/demo_run_X/fp32_qnn \\
      --out ~/qnn/demo_run_X/eval.json
With no --variant it only scores the host FP32 reference.
"""
import argparse
import json
from pathlib import Path

import numpy as np

FEAT_SHAPE = (192, 14, 14)


def load_head(ckpt):
    import torch

    sd = torch.load(ckpt, map_location="cpu", weights_only=False)
    sd = sd.get("state_dict", sd)
    return sd["head.fc.weight"].numpy(), sd["head.fc.bias"].numpy()


def classify(feats, w, b):
    pooled = feats.reshape(feats.shape[0], FEAT_SHAPE[0], -1).mean(axis=2)  # GAP
    return (pooled @ w.T + b).argmax(axis=1)


def cosine_rows(a, b):
    a = a.reshape(a.shape[0], -1).astype(np.float64)
    b = b.reshape(b.shape[0], -1).astype(np.float64)
    num = (a * b).sum(1)
    den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    return num / np.maximum(den, 1e-12)


def reference(bench, onnx_path, n, cache):
    if cache and Path(cache).exists():
        ref = np.load(cache)
        if ref.shape[0] == n:
            return ref
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    ref = np.stack([sess.run(None, {name: np.load(bench / f"frame_{i:03d}.npy")})[0][0]
                    for i in range(n)])
    if cache:
        np.save(cache, ref)
    return ref


def load_variant(d, n):
    out = []
    for i in range(n):
        f = Path(d) / f"Result_{i}" / "features.raw"
        if not f.exists():
            cand = sorted((Path(d) / f"Result_{i}").glob("*.raw"))
            if not cand:
                raise FileNotFoundError(f"no output for frame {i} under {d}")
            f = cand[0]
        x = np.fromfile(f, dtype=np.float32)
        if x.size != np.prod(FEAT_SHAPE):
            raise ValueError(f"{f}: {x.size} floats, expected {np.prod(FEAT_SHAPE)}")
        out.append(x.reshape(FEAT_SHAPE))  # outputs are ONNX layout (docs/10, I/O note)
    return np.stack(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", type=Path, required=True)
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--variant", action="append", default=[], help="name=dir")
    ap.add_argument("--cache", default=None, help="npy cache for the FP32 reference")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    manifest = json.loads((args.bench / "manifest.json").read_text())
    labels = np.array([fr["label"] for fr in manifest["frames"]])
    n = len(labels)
    w, b = load_head(args.ckpt)
    ref = reference(args.bench, args.onnx, n, args.cache)
    ref_pred = classify(ref, w, b)

    rows = [{"variant": "host_fp32_onnxruntime", "frames": n,
             "top1": float((ref_pred == labels).mean()),
             "top1_correct": int((ref_pred == labels).sum())}]
    for spec in args.variant:
        name, d = spec.split("=", 1)
        feats = load_variant(Path(d).expanduser(), n)
        cos = cosine_rows(feats, ref)
        pred = classify(feats, w, b)
        rows.append({"variant": name, "frames": n,
                     "cosine_mean": float(cos.mean()), "cosine_min": float(cos.min()),
                     "top1": float((pred == labels).mean()),
                     "top1_correct": int((pred == labels).sum()),
                     "top1_agree_with_fp32": float((pred == ref_pred).mean())})

    print(f"{'variant':24s} {'cos mean':>9s} {'cos min':>9s} {'top-1':>12s} {'agree':>7s}")
    for r in rows:
        cm = f"{r['cosine_mean']:.6f}" if "cosine_mean" in r else "ref"
        cn = f"{r['cosine_min']:.6f}" if "cosine_min" in r else "ref"
        ag = f"{r['top1_agree_with_fp32']:.2f}" if "top1_agree_with_fp32" in r else "-"
        print(f"{r['variant']:24s} {cm:>9s} {cn:>9s} "
              f"{r['top1_correct']:>3d}/{n} {r['top1']:.2f} {ag:>7s}")
    if args.out:
        args.out.write_text(json.dumps(rows, indent=2))
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
