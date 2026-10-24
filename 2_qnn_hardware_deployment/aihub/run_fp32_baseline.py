#!/usr/bin/env python3
"""Phase 2: FP32 baseline on a Qualcomm AI Hub device (doc 17).

upload ONNX -> compile (qnn_dlc) -> compiled-I/O layout check -> profile #1
(NPU-only check) -> profile #2 + inference on the held-out real frames ->
repeatability + device-vs-ORT accuracy. Stops at the first failed doc 17 STOP
check and always writes summary.json with every job ID/URL collected so far.
The shared steps live in hub_common.py (also used by run_quantized.py).

FP32 on HTP runs in fp16: profile/inference jobs pass
--qnn_options default_graph_htp_precision=FLOAT16 (AI Hub docs: unset means
the HTP backend assumes a quantized network; FP32 model only -- quantized
runs must not pass it). QAIRT is pinned with --qairt_version (decision L6).
Profiling uses submit_inference_job(profile=True); submit_profile_job is
deprecated in qai-hub 0.56.

Each profile also gets a per-layer latency breakdown (by op, top-15 layers)
for the Phase 5 dispatch-bound analysis.

Usage (env rwkv):
    python 2_qnn_hardware_deployment/aihub/run_fp32_baseline.py \
        --onnx ~/rwkv-work/onnx/vrwkv_tiny_cumsum.onnx \
        --frames ~/rwkv-work/frames/real_bench \
        --out ~/rwkv-work/hub_outputs/phase2 \
        [--device "Samsung Galaxy S26"] [--qairt 2.51] [--compile_job JOBID]
    python 2_qnn_hardware_deployment/aihub/run_fp32_baseline.py --reanalyze \
        --out ~/rwkv-work/hub_outputs/phase2     # recompute breakdowns from saved
                                                 # profile_*.json; no AI Hub jobs
Exit code: 0 = Gate G2 PASS, 1 = a STOP check fired (see summary.json).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import qai_hub as hub

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hub_common import (Stop, finish_compile, load_frames, measure, new_summary,  # noqa: E402
                        onnx_io, ort_refs, reanalyze, run_main)

GATE_MEAN_COS = 0.99
HTP_FP16 = "--qnn_options default_graph_htp_precision=FLOAT16"


def run(args, S, out):
    device = hub.Device(args.device)
    qv = f"--qairt_version {args.qairt}"
    compile_opts = f"--target_runtime qnn_dlc {qv}"
    run_opts = f"{HTP_FP16} {qv}"
    S.update(compile_options=compile_opts, run_options=run_opts)

    names, xs = load_frames(args.frames)
    sess = ort.InferenceSession(str(args.onnx), providers=["CPUExecutionProvider"])
    onnx_in, onnx_out = onnx_io(sess)
    S["onnx_io"] = {"inputs": onnx_in, "outputs": onnx_out}

    # 1. upload once + compile, 2. compiled I/O vs ONNX
    if args.compile_job:
        cjob = hub.get_job(args.compile_job)
    else:
        model = hub.upload_model(str(args.onnx))
        S["model_id"] = model.model_id
        print(f"[upload] model {model.model_id}", flush=True)
        cjob = hub.submit_compile_job(model=model, device=device,
                                      name="p2_fp32_cumsum", options=compile_opts)
    target, in_name = finish_compile(cjob, onnx_in, onnx_out, out, S,
                                     "vrwkv_tiny_cumsum_fp32.dlc")

    # 3-5. profiles + inference vs local ORT FP32
    refs = ort_refs(sess, names, xs)
    problems = measure(target, device, run_opts, in_name, names, xs, refs, out, S, "p2_fp32")
    np.savez(out / "ort_fp32_outputs.npz", **refs)
    if S["accuracy"]["mean_cos"] < GATE_MEAN_COS:
        problems.append(f"device mean cosine {S['accuracy']['mean_cos']:.6f} < {GATE_MEAN_COS}")
    if problems:
        raise Stop("; ".join(problems))
    return "PASS"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--onnx", type=lambda s: Path(s).expanduser())
    p.add_argument("--frames", type=lambda s: Path(s).expanduser())
    p.add_argument("--out", required=True, type=lambda s: Path(s).expanduser())
    p.add_argument("--device", default="Samsung Galaxy S26")
    p.add_argument("--qairt", default="2.51")
    p.add_argument("--compile_job", help="reuse a finished compile job instead of uploading")
    p.add_argument("--reanalyze", action="store_true",
                   help="only recompute breakdowns from saved profiles (no jobs)")
    args = p.parse_args()
    if args.reanalyze:
        return reanalyze(args.out)
    if args.onnx is None or args.frames is None:
        p.error("--onnx and --frames are required unless --reanalyze")
    args.out.mkdir(parents=True, exist_ok=True)
    return run_main(run, args, args.out, new_summary(args), "gate_G2", "G2")


if __name__ == "__main__":
    sys.exit(main())
