#!/usr/bin/env python3
"""Host CPU benchmark of the ESRGAN ONNX graph with onnxruntime (the demo's host engine).

    python 3_edge_demo/esrgan/host_bench.py --onnx ~/rwkv-work/esrgan/onnx/esrgan_x4_128.onnx \
        --images ~/rwkv-work/esrgan/images --size 128 [--warmup 3 --runs 10]

Reports ms per frame (mean, median, min, max over --runs after --warmup) and the effective
GMAC/s from the ONNX MAC count. Writes <onnx dir>/host_bench_<size>.json.
"""
import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from count_macs import count  # noqa: E402

DEMO = ["kodim23", "kodim19", "kodim05"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--images", type=Path, default=Path("~/rwkv-work/esrgan/images").expanduser())
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--threads", type=int, default=0, help="0 = onnxruntime default")
    args = ap.parse_args()

    so = ort.SessionOptions()
    if args.threads:
        so.intra_op_num_threads = args.threads
    sess = ort.InferenceSession(str(args.onnx), so, providers=["CPUExecutionProvider"])
    xs = [np.load(args.images / f"{n}_{args.size}.npy") for n in DEMO]
    for _ in range(args.warmup):
        sess.run(None, {"lr": xs[0]})
    times = []
    for i in range(args.runs):
        x = xs[i % len(xs)]
        t0 = time.perf_counter()
        sess.run(None, {"lr": x})
        times.append((time.perf_counter() - t0) * 1000.0)
    t = np.array(times)
    macs = count(onnx.load(str(args.onnx)))[0]
    rec = {"onnx": str(args.onnx), "size": args.size, "warmup": args.warmup, "runs": args.runs,
           "onnxruntime": ort.__version__, "threads": args.threads or "default",
           "cpu": platform.processor() or os.uname().machine, "logical_cpus": os.cpu_count(),
           "ms": {"mean": float(t.mean()), "median": float(np.median(t)), "min": float(t.min()),
                  "max": float(t.max()), "all": [round(v, 2) for v in times]},
           "gmac_per_frame": macs / 1e9, "gmac_per_s_mean": macs / 1e9 / (t.mean() / 1000.0)}
    out = args.onnx.parent / f"host_bench_{args.size}.json"
    out.write_text(json.dumps(rec, indent=2))
    print(f"host CPU ({rec['logical_cpus']} logical cpus, ORT {ort.__version__}): "
          f"mean {t.mean():.1f} ms  median {np.median(t):.1f}  min {t.min():.1f}  max {t.max():.1f}"
          f"  ({args.runs} runs after {args.warmup} warmup)  {rec['gmac_per_frame']:.1f} GMAC/frame"
          f"  {rec['gmac_per_s_mean']:.1f} GMAC/s\n-> {out}")


if __name__ == "__main__":
    main()
