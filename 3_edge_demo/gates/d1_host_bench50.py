#!/usr/bin/env python3
"""Gate D1: the demo's host engine on the 50 held-out ImageNet frames reproduces the doc 18
host FP32 top-1 (33/50). Control: scripts/eval_outputs.py with no --variant on the same files.

    python 3_edge_demo/gates/d1_host_bench50.py [--bench ~/rwkv-work/frames/real_bench] \
        [--ckpt ~/rwkv-work/ckpt/vrwkv_t_in1k_224.pth] [--out ~/rwkv-work/demo_assets/gate_d1.json]
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "3_edge_demo" / "engines"))
from eval_outputs import classify, load_head  # noqa: E402
from host_engine import HostEngine  # noqa: E402

EXPECT = 33


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", type=Path, default=Path("~/rwkv-work/frames/real_bench").expanduser())
    ap.add_argument("--ckpt", type=Path, default=Path("~/rwkv-work/ckpt/vrwkv_t_in1k_224.pth").expanduser())
    ap.add_argument("--out", type=Path, default=Path("~/rwkv-work/demo_assets/gate_d1.json").expanduser())
    args = ap.parse_args()
    man = json.loads((args.bench / "manifest.json").read_text())
    labels = np.array([f["label"] for f in man["frames"]])
    n = len(labels)
    eng = HostEngine(models=("vrwkv",))
    feats, ms = [], []
    for i in range(n):
        x = np.load(args.bench / f"frame_{i:03d}.npy")
        y, t = eng.run("vrwkv", x, repeats=1, warmup=0)
        feats.append(y[0]); ms.append(t[0])
    feats = np.stack(feats)
    w, b = load_head(args.ckpt)
    pred = classify(feats, w, b)
    correct = int((pred == labels).sum())
    np.save(args.out.with_suffix(".host_feats.npy"), feats)

    ctl = subprocess.run([sys.executable, str(REPO / "scripts" / "eval_outputs.py"), "--bench",
                          str(args.bench), "--onnx", str(eng.paths["vrwkv"]), "--ckpt", str(args.ckpt)],
                         capture_output=True, text=True)
    ctl_line = next((ln for ln in ctl.stdout.splitlines() if ln.startswith("host_fp32")), ctl.stdout[-300:])
    rec = {"frames": n, "top1_correct": correct, "top1": correct / n, "expected": EXPECT,
           "ms_mean_single_run": float(np.mean(ms)), "ms_first": ms[0],
           "control_eval_outputs_line": ctl_line.strip(), "engine": eng.info(), "PASS": correct == EXPECT}
    args.out.write_text(json.dumps(rec, indent=2))
    print(f"[D1] host engine top-1 {correct}/{n}  (expected {EXPECT}/50)  mean {np.mean(ms):.1f} ms/frame (single runs)")
    print(f"[D1] control eval_outputs.py: {ctl_line.strip()}")
    print(f"[D1] {'PASS' if rec['PASS'] else 'FAIL'} -> {args.out}")
    return 0 if rec["PASS"] else 1


if __name__ == "__main__":
    sys.exit(main())
