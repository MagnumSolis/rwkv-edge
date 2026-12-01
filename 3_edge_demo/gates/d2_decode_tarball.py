#!/usr/bin/env python3
"""Gate D2: the phone engine's decode + score path, fed the REAL OnePlus 15R outputs from the
release tarball (device_eval_runs_2026-11-14.tar.gz, variant fp16_qnn), reproduces doc 18:
cosine vs host FP32 mean 0.999995 / min 0.999980, top-1 33/50. Tarball contents are read only.
Control: scripts/eval_outputs.py::load_variant must give bit-identical arrays.

    python 3_edge_demo/gates/d2_decode_tarball.py [--runs ~/rwkv-work/demo_assets/release/eval_runs]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "3_edge_demo" / "engines"))
from eval_outputs import classify, cosine_rows, load_head, load_variant  # noqa: E402
from phone_engine import decode_outputs, load_manifest  # noqa: E402

EXPECT = {"cosine_mean": 0.999995, "cosine_min": 0.999980, "top1": 33}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=Path("~/rwkv-work/demo_assets/release/eval_runs").expanduser())
    ap.add_argument("--run", default="eval_run_20261114_015513", help="doc 18 run B")
    ap.add_argument("--bench", type=Path, default=Path("~/rwkv-work/frames/real_bench").expanduser())
    ap.add_argument("--ckpt", type=Path, default=Path("~/rwkv-work/ckpt/vrwkv_t_in1k_224.pth").expanduser())
    ap.add_argument("--host_feats", type=Path, default=Path("~/rwkv-work/demo_assets/gate_d1.host_feats.npy").expanduser())
    ap.add_argument("--out", type=Path, default=Path("~/rwkv-work/demo_assets/gate_d2.json").expanduser())
    args = ap.parse_args()
    man = load_manifest()
    labels = np.array([f["label"] for f in json.loads((args.bench / "manifest.json").read_text())["frames"]])
    ref = np.load(args.host_feats)
    w, b = load_head(args.ckpt)
    ref_pred = classify(ref, w, b)
    tar_eval = {r["variant"]: r for r in json.loads((args.runs / args.run / "eval.json").read_text())}
    rec, ok = {"run": args.run, "variants": {}}, True
    for variant, key in (("fp16_qnn", "vrwkv_qnn"), ("fp32_snpe", "vrwkv_snpe")):
        d = args.runs / args.run / variant
        if not d.exists():
            continue
        feats, files = decode_outputs(d, man["assets"][key])
        ctl = load_variant(d, len(feats))
        same = bool(np.array_equal(feats, ctl))
        cos = cosine_rows(feats, ref)
        pred = classify(feats, w, b)
        row = {"asset": key, "frames": len(feats), "output_file": Path(files[0]).name,
               "cosine_mean": float(cos.mean()), "cosine_min": float(cos.min()),
               "top1_correct": int((pred == labels).sum()), "agree_with_host": int((pred == ref_pred).sum()),
               "control_load_variant_identical": same,
               "tarball_eval_json": {k: tar_eval[variant][k] for k in ("cosine_mean", "cosine_min", "top1_correct")}}
        row["PASS"] = (same and abs(row["cosine_mean"] - EXPECT["cosine_mean"]) < 1e-6
                       and abs(row["cosine_min"] - EXPECT["cosine_min"]) < 1e-6
                       and row["top1_correct"] == EXPECT["top1"])
        ok &= row["PASS"]
        rec["variants"][variant] = row
        print(f"[D2] {variant:9s} ({key}): {len(feats)} frames, file {row['output_file']}, cosine mean {row['cosine_mean']:.6f} "
              f"min {row['cosine_min']:.6f}, top-1 {row['top1_correct']}/50, agree {row['agree_with_host']}/50, "
              f"control identical {same} -> {'PASS' if row['PASS'] else 'FAIL'}")
    # runtime files present in the tarball (what the engine pulls)
    rec["runtime_files_seen"] = sorted({p.name for p in (args.runs / args.run).rglob("*")
                                        if p.is_file() and ("profiling" in p.name or "SNPEDiag" in p.name
                                                            or p.name == "execution_metadata.yaml")})
    rec["PASS"] = ok and "fp16_qnn" in rec["variants"]
    args.out.write_text(json.dumps(rec, indent=2))
    print(f"[D2] runtime files in tarball: {rec['runtime_files_seen']}")
    print(f"[D2] {'PASS' if rec['PASS'] else 'FAIL'} (expected cos {EXPECT['cosine_mean']}/{EXPECT['cosine_min']}, top-1 {EXPECT['top1']}/50) -> {args.out}")
    return 0 if rec["PASS"] else 1


if __name__ == "__main__":
    sys.exit(main())
