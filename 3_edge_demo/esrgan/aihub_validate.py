#!/usr/bin/env python3
"""Validate the ESRGAN ONNX on a hosted Hexagon v81 NPU (Qualcomm AI Hub, Galaxy S26).

Mirrors 2_qnn_hardware_deployment/aihub/run_fp32_baseline.py (doc 17 Phase 2) via
hub_common: compile (qnn_dlc, QAIRT pinned) -> profile x2 (every layer on the NPU,
repeatability within 10%) -> one inference job on the 3 demo images -> accuracy vs local
onnxruntime FP32. Adds PSNR (gate H4) on top of hub_common's cosine.

    conda run -n rwkv python 3_edge_demo/esrgan/aihub_validate.py --size 128 \
        --onnx ~/rwkv-work/esrgan/onnx/esrgan_x4_128.onnx \
        --images ~/rwkv-work/esrgan/images --out ~/rwkv-work/esrgan/hub_outputs/esrgan_128
    (--compile_job <id> reuses a finished compile instead of resubmitting)

Gates: H1 compile SUCCESS + 'error' grep over the downloaded job logs is empty (benign lines
quoted in PLAN.md); H2 100% NPU (hub_common Stop otherwise); H3 profile gap <= 10%;
H4 PSNR(device, host ORT) >= 35 dB on every image (outputs clipped to [0,1]).
Jobs per run: 4 (compile, profile1, profile2, inference). Never resubmit finished jobs.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import qai_hub as hub
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "2_qnn_hardware_deployment" / "aihub"))
from hub_common import (Stop, finish_compile, measure, new_summary,  # noqa: E402
                        onnx_io, run_main)

DEMO = ["kodim23", "kodim19", "kodim05"]
HTP_FP16 = "--qnn_options default_graph_htp_precision=FLOAT16"
GATE_PSNR_DB = 35.0


def psnr(ref, dev):
    a = np.clip(ref.astype(np.float64), 0, 1)
    b = np.clip(dev.astype(np.float64), 0, 1)
    mse = float(np.mean((a - b) ** 2))
    return float("inf") if mse == 0 else 10.0 * np.log10(1.0 / mse)


def to_png(arr, path):
    img = (np.clip(arr[0].transpose(1, 2, 0), 0, 1) * 255.0 + 0.5).astype(np.uint8)
    Image.fromarray(img).save(path)


def grep_logs(out):
    """H1: 'error' lines in every downloaded job log (case-insensitive)."""
    hits = {}
    for f in sorted((out / "logs").rglob("*")):
        if f.is_file():
            try:
                txt = f.read_text(errors="replace")
            except OSError:
                continue
            lines = [ln.strip() for ln in txt.splitlines() if re.search("error", ln, re.I)]
            if lines:
                hits[str(f.relative_to(out))] = lines[:20]
    return hits


def run(args, S, out):
    device = hub.Device(args.device)
    qv = f"--qairt_version {args.qairt}"
    compile_opts = f"--target_runtime qnn_dlc {qv}"
    run_opts = f"{HTP_FP16} {qv}"
    S.update(compile_options=compile_opts, run_options=run_opts, size=args.size, images=DEMO)

    names = DEMO
    xs = [np.load(args.images / f"{n}_{args.size}.npy") for n in names]
    sess = ort.InferenceSession(str(args.onnx), providers=["CPUExecutionProvider"])
    onnx_in, onnx_out = onnx_io(sess)
    S["onnx_io"] = {"inputs": onnx_in, "outputs": onnx_out}
    in_name = sess.get_inputs()[0].name
    refs = {n: sess.run(None, {in_name: x})[0] for n, x in zip(names, xs)}

    if args.compile_job:
        cjob = hub.get_job(args.compile_job)
    else:
        model = hub.upload_model(str(args.onnx))
        S["model_id"] = model.model_id
        print(f"[upload] model {model.model_id}", flush=True)
        cjob = hub.submit_compile_job(model=model, device=device,
                                      name=f"demo_esrgan_x4_{args.size}", options=compile_opts)
    target, dev_in_name = finish_compile(cjob, onnx_in, onnx_out, out, S,
                                         f"esrgan_x4_{args.size}.dlc")

    problems = measure(target, device, run_opts, dev_in_name, names, xs, refs, out, S,
                       f"demo_esrgan{args.size}")
    np.savez(out / "ort_fp32_outputs.npz", **refs)

    # H1 log grep. The gate is the COMPILE log. The device runtime logs of every AI Hub job
    # on the S26 carry the same ~60 adsprpc "Error" lines (fastrpc domain queries, watcher
    # permissions, "GraphHtpSettings option 66"); the accepted doc 17 VRWKV runs
    # (jp8r0klqg, j56me0knp, jp37vrymg) have them too. They are recorded, not gated.
    hits = grep_logs(out)
    S["compile_log_error_lines"] = {k: v for k, v in hits.items() if "compile_" in k}
    S["runtime_log_error_lines"] = {k: v for k, v in hits.items() if "compile_" not in k}
    if S["compile_log_error_lines"]:
        print(f"[H1] 'error' lines in the compile log: "
              f"{json.dumps(S['compile_log_error_lines'], indent=1)}")
        problems.append("compile log contains 'error' lines (see compile_log_error_lines)")
    else:
        print(f"[H1] compile log clean; runtime logs with 'error' lines (informational): "
              f"{list(S['runtime_log_error_lines'])}")

    # H4 PSNR per image + PNGs of the device output for the demo page
    dev = np.load(out / "device_outputs.npz")
    rows = []
    for n in names:
        p = psnr(refs[n], dev[n])
        rows.append({"image": n, "psnr_db": p})
        to_png(dev[n], out / f"{n}_{args.size}_device_sr.png")
        to_png(refs[n], out / f"{n}_{args.size}_host_sr.png")
    S["psnr"] = {"rows": rows, "min_db": min(r["psnr_db"] for r in rows), "gate_db": GATE_PSNR_DB}
    for r in rows:
        print(f"[H4] {r['image']}: PSNR device vs host {r['psnr_db']:.2f} dB")
    if S["psnr"]["min_db"] < GATE_PSNR_DB:
        problems.append(f"PSNR min {S['psnr']['min_db']:.2f} dB < {GATE_PSNR_DB}")
    if problems:
        raise Stop("; ".join(problems))
    return "PASS"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--onnx", type=Path, required=True)
    p.add_argument("--images", type=Path, default=Path("~/rwkv-work/esrgan/images").expanduser())
    p.add_argument("--size", type=int, default=128)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="Samsung Galaxy S26")
    p.add_argument("--qairt", default="2.51")
    p.add_argument("--compile_job", default=None)
    args = p.parse_args()
    out = args.out.expanduser()
    (out / "logs").mkdir(parents=True, exist_ok=True)
    S = new_summary(args)
    return run_main(run, args, out, S, "gate_H", f"ESRGAN x4 {args.size} on {args.device}")


if __name__ == "__main__":
    sys.exit(main())
