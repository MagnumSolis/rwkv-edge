#!/usr/bin/env python3
"""Phone sanity for VRWKV (P5): 5 held-out bench frames on the 15R vs host FP32 and doc 18.

Runs frames 000-004 of ~/rwkv-work/frames/real_bench through the phone engine (route qnn,
R=5 differential timing each), compares every phone output with the host FP32 features
(gate D1 cache, or recomputed with the host engine) and with the ImageNet label.
Expected (docs/18 run B, 50 frames): cosine >= 0.999980 on every frame, NetRun about 26.7 ms.
PASS iff every cosine >= 0.99998. Output: ~/rwkv-work/demo_out/bench5_<ts>/result.json (+ phone/ pulls).

    python 3_edge_demo/gates/p5_vrwkv_bench5.py [--dry-run] [--host-os auto|wsl|native] [--adb PATH]
"""
import argparse
import datetime
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "3_edge_demo" / "engines"))
sys.path.insert(0, str(REPO / "scripts"))
from eval_outputs import classify, load_head  # noqa: E402
from phone_engine import PhoneEngine, PhoneError, detect_host_os  # noqa: E402

COS_MIN = 0.99998  # docs/18: min 0.999980 over 50 frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", type=Path, default=Path("~/rwkv-work/frames/real_bench").expanduser())
    ap.add_argument("--ckpt", type=Path, default=Path("~/rwkv-work/ckpt/vrwkv_t_in1k_224.pth").expanduser())
    ap.add_argument("--host_feats", type=Path, default=Path("~/rwkv-work/demo_assets/gate_d1.host_feats.npy").expanduser())
    ap.add_argument("--frames", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--route", default="qnn")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--host-os", choices=["auto", "wsl", "native"], default="auto")
    ap.add_argument("--adb", default=None)
    args = ap.parse_args()
    host_os = detect_host_os() if args.host_os == "auto" else args.host_os
    out = Path("~/rwkv-work/demo_out").expanduser() / f"bench5_{datetime.datetime.now():%Y%m%d_%H%M%S}"
    out.mkdir(parents=True, exist_ok=True)

    labels = [f["label"] for f in json.loads((args.bench / "manifest.json").read_text())["frames"]]
    xs = [np.load(args.bench / f"frame_{i:03d}.npy") for i in range(args.frames)]
    if args.host_feats.exists():
        ref = np.load(args.host_feats)[: args.frames]
        ref_src = str(args.host_feats)
    else:
        from host_engine import HostEngine
        eng_h = HostEngine(models=("vrwkv",))
        ref = np.stack([eng_h.run("vrwkv", x, repeats=1, warmup=0)[0][0] for x in xs])
        ref_src = "host engine (recomputed)"
    w, b = load_head(args.ckpt)
    ref_pred = classify(ref, w, b)

    eng = PhoneEngine(adb=args.adb, dry_run=args.dry_run, host_os=host_os, stage_dir=out / "phone")
    rec = {"host_os": host_os, "route": args.route, "repeats": args.repeats, "reference": ref_src,
           "expected": "docs/18 run B: cosine mean 0.999995, min 0.999980; fp16 QNN NetRun 26.66 ms mean",
           "frames": []}
    try:
        rec["doctor"] = eng.doctor()
        for i, x in enumerate(xs):
            r = eng.run_model("vrwkv", x, route=args.route, repeats=args.repeats, verify_sha=(i == 0))
            row = {"frame": i, "label": labels[i], "per_frame_ms": r["per_frame_ms"], "round_trip_ms": r["round_trip_ms"],
                   "timing_mode": r["timing_mode"]}
            if r["outputs"] is not None:
                a = r["outputs"][0].ravel().astype(np.float64)
                h = ref[i].ravel().astype(np.float64)
                row["cosine"] = float(a @ h / (np.linalg.norm(a) * np.linalg.norm(h)))
                row["phone_top1"] = int(classify(r["outputs"][:1], w, b)[0])
                row["host_top1"] = int(ref_pred[i])
                print(f"[bench5] frame {i}: cosine {row['cosine']:.6f}  phone top-1 {row['phone_top1']} host {row['host_top1']} "
                      f"label {labels[i]}  {r['per_frame_ms']:.2f} ms/frame (differential R={args.repeats})", flush=True)
            rec["frames"].append(row)
    except PhoneError as e:
        rec["error"] = str(e)
        print(f"[bench5] STOP: {e}")
    cos = [f["cosine"] for f in rec["frames"] if "cosine" in f]
    rec["PASS"] = bool(cos) and len(cos) == args.frames and min(cos) >= COS_MIN and "error" not in rec
    (out / "result.json").write_text(json.dumps(rec, indent=2, default=str))
    if args.dry_run:
        print(f"[bench5] dry run OK ({len(rec['frames'])} frames planned) -> {out / 'result.json'}")
        return 0 if "error" not in rec else 1
    print(f"[bench5] min cosine {min(cos) if cos else 'n/a'} (limit {COS_MIN}); "
          f"{'PASS' if rec['PASS'] else 'FAIL'} -> {out / 'result.json'}")
    return 0 if rec["PASS"] else 1


if __name__ == "__main__":
    sys.exit(main())
