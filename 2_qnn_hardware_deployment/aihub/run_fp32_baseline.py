#!/usr/bin/env python3
"""Phase 2: FP32 baseline on a Qualcomm AI Hub device (doc 17).

upload ONNX -> compile (qnn_dlc) -> compiled-I/O layout check -> profile #1
(NPU-only check) -> profile #2 + inference on the held-out real frames ->
repeatability + device-vs-ORT accuracy. Stops at the first failed doc 17 STOP
check and always writes summary.json with every job ID/URL collected so far.

FP32 on HTP runs in fp16: profile/inference jobs pass
--qnn_options default_graph_htp_precision=FLOAT16 (AI Hub docs: unset means
the HTP backend assumes a quantized network; FP32 model only -- quantized
runs must not pass it). QAIRT is pinned with --qairt_version (decision L6).
Profiling uses submit_inference_job(profile=True); submit_profile_job is
deprecated in qai-hub 0.56.

Each profile also gets a per-layer latency breakdown (by layer type, top-15
slowest layers) for the Phase 5 dispatch-bound analysis.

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
import datetime
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import onnxruntime as ort
import qai_hub as hub

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "1_mlee_quantization" / "gates"))
from ten_input_gate import cosine, file_sha256  # noqa: E402

GATE_MEAN_COS = 0.99
REPEAT_TOL = 0.10  # max relative gap between the two profile runs
HTP_FP16 = "--qnn_options default_graph_htp_precision=FLOAT16"


class Stop(Exception):
    """A doc 17 STOP point: summary.json is written, then exit 1."""


def job_record(job):
    st = job.get_status()
    return {"id": job.job_id, "url": job.url, "status": st.code, "message": st.message}


def wait_ok(job, what, out, S):
    """Record the job in S first, wait, save its logs, STOP verbatim on failure."""
    print(f"[{what}] {job.job_id}  {job.url}  (waiting)", flush=True)
    S[what] = {"job": {"id": job.job_id, "url": job.url}}
    st = job.wait()
    job.download_job_logs(str(out / "logs" / f"{what}_{job.job_id}"))
    S[what]["job"] = job_record(job)
    if not st.success:
        raise Stop(f"{what} job {job.job_id} failed: {st.message}")


def load_frames(frames_dir):
    """frame_XXX.npy in manifest order, md5-checked against the manifest."""
    man = json.loads((frames_dir / "manifest.json").read_text())
    names, xs = [], []
    for f in man["frames"]:
        idx = f["file"][len("input_"):-len(".bin")]
        x = np.load(frames_dir / f"frame_{idx}.npy")
        if hashlib.md5(x.tobytes()).hexdigest() != f["md5"]:
            raise Stop(f"frame_{idx}.npy does not match its manifest md5")
        names.append(f"frame_{idx}")
        xs.append(np.ascontiguousarray(x, dtype=np.float32))
    return names, xs


def io_list(spec):
    """IOSpec {graph: [TensorSpec]} -> [(name, shape, dtype)] in order."""
    return [(t.name, list(t.shape or []), str(t.dtype)) for ts in spec.values() for t in ts]


def is_float32(dtype):
    s = str(dtype).lower()
    return "float32" in s or s in ("fp32", "f4", "<f4")


def layer_op(layer):
    """Op name for grouping. AI Hub's 'type' is often generic ('node', '', 'n0'),
    so fall back to the layer name with index suffixes and 'node_' removed
    (node_sigmoid_18 -> sigmoid, node_MatMul_3 -> matmul)."""
    if layer["type"] not in ("node", "", "n0"):
        return layer["type"].lower()
    base = re.sub(r"_\d+", "", layer["name"])
    return (base[len("node_"):] if base.startswith("node_") else base).lower()


def latency_breakdown(detail, total_ms):
    """Per-layer cost by op + top-15 layers. Uses execution_time (assumed µs, like
    the job-level times) when the profile has non-zero values, else
    execution_cycles (AI Hub 0.56 on QNN DLC reports execution_time = 0 for every
    layer); cycles give shares, not ms. Records the fields if there is neither."""
    fields = sorted({k for layer in detail for k in layer})
    metric = next((m for m in ("execution_time", "execution_cycles")
                   if any(layer.get(m, 0) > 0 for layer in detail)), None)
    if metric is None:
        return {"per_layer_metric": None, "layers": len(detail), "fields_present": fields}
    scale = 1000.0 if metric == "execution_time" else 1.0  # µs -> ms; cycles as-is
    groups = defaultdict(lambda: [0, 0.0])
    for layer in detail:
        g = groups[layer_op(layer)]
        g[0] += 1
        g[1] += layer.get(metric, 0) / scale
    total = sum(v for _, v in groups.values())
    top = sorted(detail, key=lambda layer: -layer.get(metric, 0))[:15]
    unit = "ms" if metric == "execution_time" else "cycles"
    return {
        "per_layer_metric": metric,
        "unit": unit,
        "layers": len(detail),
        "layers_nonzero": sum(1 for layer in detail if layer.get(metric, 0) > 0),
        "sum_layers": total,
        "total_inference_ms": total_ms,
        "sum_over_total": total / total_ms if unit == "ms" and total_ms else None,
        "by_op": [{"op": op, "count": n, unit: v, "share": v / total if total else None}
                  for op, (n, v) in sorted(groups.items(), key=lambda kv: -kv[1][1])],
        "top15": [{"name": layer["name"], "op": layer_op(layer),
                   unit: layer.get(metric, 0) / scale} for layer in top],
        "fields_present": fields,
    }


def profile_summary(job, out, tag):
    prof = job.download_profile()
    (out / f"profile_{tag}.json").write_text(json.dumps(prof, indent=1, default=str))
    es = prof["execution_summary"]
    detail = prof["execution_detail"]
    t_ms = np.asarray(es.get("all_inference_times") or [], dtype=float) / 1000.0
    units = Counter(layer["compute_unit"] for layer in detail)
    est_ms = es["estimated_inference_time"] / 1000.0
    return {
        "estimated_inference_time_ms": est_ms,
        "iterations": int(t_ms.size),
        "mean_ms": float(t_ms.mean()) if t_ms.size else None,
        "min_ms": float(t_ms.min()) if t_ms.size else None,
        "median_ms": float(np.median(t_ms)) if t_ms.size else None,
        "p90_ms": float(np.percentile(t_ms, 90)) if t_ms.size else None,
        "max_ms": float(t_ms.max()) if t_ms.size else None,
        "inference_memory_peak_range_bytes": es.get("inference_memory_peak_range"),
        "estimated_inference_peak_memory_bytes": es.get("estimated_inference_peak_memory"),
        "first_load_time_ms": (es.get("first_load_time") or 0) / 1000.0,
        "compute_units": dict(units),
        "layers": int(sum(units.values())),
        "non_npu_layers": [{"name": layer["name"], "type": layer["type"],
                            "compute_unit": layer["compute_unit"]}
                           for layer in detail if layer["compute_unit"] != "NPU"],
        "breakdown": latency_breakdown(detail, est_ms),
    }


def npu_problem(p, tag):
    """None if every layer ran on the NPU; else a message (non-NPU list printed)."""
    if p["layers"] > 0 and not p["non_npu_layers"]:
        return None
    print(f"[{tag}] non-NPU layers ({len(p['non_npu_layers'])}):")
    for layer in p["non_npu_layers"]:
        print(f"    {layer['compute_unit']:4s} {layer['type']:28s} {layer['name']}")
    return f"{tag} not 100% NPU: {p['compute_units']} (list in summary.json)"


def print_profile(tag, p):
    keys = ("estimated_inference_time_ms", "mean_ms", "min_ms", "median_ms", "p90_ms",
            "max_ms", "iterations", "inference_memory_peak_range_bytes", "compute_units")
    print(f"[{tag}] " + "  ".join(f"{k}={p[k]}" for k in keys), flush=True)


def run(args, S, out):
    device = hub.Device(args.device)
    qv = f"--qairt_version {args.qairt}"
    compile_opts = f"--target_runtime qnn_dlc {qv}"
    run_opts = f"{HTP_FP16} {qv}"
    S.update(compile_options=compile_opts, run_options=run_opts)

    names, xs = load_frames(args.frames)
    sess = ort.InferenceSession(str(args.onnx), providers=["CPUExecutionProvider"])
    onnx_in = [(i.name, list(i.shape)) for i in sess.get_inputs()]
    onnx_out = [(o.name, list(o.shape)) for o in sess.get_outputs()]
    S["onnx_io"] = {"inputs": onnx_in, "outputs": onnx_out}

    # 1. upload once + compile
    if args.compile_job:
        cjob = hub.get_job(args.compile_job)
    else:
        model = hub.upload_model(str(args.onnx))
        S["model_id"] = model.model_id
        print(f"[upload] model {model.model_id}", flush=True)
        cjob = hub.submit_compile_job(model=model, device=device,
                                      name="p2_fp32_cumsum", options=compile_opts)
    wait_ok(cjob, "compile", out, S)
    target = cjob.get_target_model()
    cjob.download_target_model(str(out / "vrwkv_tiny_cumsum_fp32.dlc"))
    S["target_model_id"] = target.model_id
    S["target_metadata"] = {k.name: v for k, v in target.metadata.items()}
    S["qairt_sdk_version"] = S["target_metadata"].get("QAIRT_SDK_VERSION")
    print(f"[compile] target {target.model_id}  metadata {S['target_metadata']}", flush=True)

    # 2. compiled I/O vs ONNX (doc 16 bug 4: silent transposes)
    dev_in, dev_out = io_list(target.input_spec), io_list(target.output_spec)
    S["compiled_io"] = {"inputs": dev_in, "outputs": dev_out}
    print(f"[layout] onnx in {onnx_in} out {onnx_out}")
    print(f"[layout] dlc  in {dev_in} out {dev_out}", flush=True)
    if ([s for _, s, _ in dev_in] != [s for _, s in onnx_in]
            or [s for _, s, _ in dev_out] != [s for _, s in onnx_out]):
        raise Stop(f"layout mismatch: onnx {onnx_in}->{onnx_out} vs dlc {dev_in}->{dev_out}")
    if not all(is_float32(d) for _, _, d in dev_in + dev_out):
        raise Stop(f"compiled I/O is not float32: {dev_in} {dev_out}")
    in_name = dev_in[0][0]

    # 3. profile #1 (real frame 0): every layer must be on the NPU
    p1 = hub.submit_inference_job(target, device, inputs={in_name: [xs[0]]},
                                  name="p2_fp32_profile1", options=run_opts, profile=True)
    wait_ok(p1, "profile1", out, S)
    S["profile1"].update(profile_summary(p1, out, "1"))
    print_profile("profile1", S["profile1"])
    msg = npu_problem(S["profile1"], "profile1")
    if msg:
        raise Stop(msg)

    # 4. profile #2 and the 50-frame inference, submitted together
    p2 = hub.submit_inference_job(target, device, inputs={in_name: [xs[0]]},
                                  name="p2_fp32_profile2", options=run_opts, profile=True)
    inf = hub.submit_inference_job(target, device, inputs={in_name: xs},
                                   name="p2_fp32_bench50", options=run_opts, profile=False)
    S["inference"] = {"job": {"id": inf.job_id, "url": inf.url}}  # recorded even if p2 fails
    problems = []
    wait_ok(p2, "profile2", out, S)
    S["profile2"].update(profile_summary(p2, out, "2"))
    print_profile("profile2", S["profile2"])
    msg = npu_problem(S["profile2"], "profile2")
    if msg:
        problems.append(msg)
    a = S["profile1"]["estimated_inference_time_ms"]
    b = S["profile2"]["estimated_inference_time_ms"]
    gap = abs(a - b) / min(a, b)
    S["repeatability_gap"] = gap
    print(f"[repeat] {a:.3f} vs {b:.3f} ms  gap {gap:.1%}", flush=True)
    if gap > REPEAT_TOL:
        problems.append(f"profile runs differ by {gap:.1%} ({a:.2f} vs {b:.2f} ms)")

    # 5. device outputs vs local ORT FP32, frame by frame
    wait_ok(inf, "inference", out, S)
    dev = inf.download_output_data()
    if len(dev) != 1:
        raise Stop(f"expected 1 output, got {list(dev)}")
    S["device_output_name"] = next(iter(dev))
    arrs = next(iter(dev.values()))
    if len(arrs) != len(xs):
        raise Stop(f"expected {len(xs)} outputs, got {len(arrs)}")
    rows, refs = [], {}
    for n, x, d in zip(names, xs, arrs):
        ref = sess.run(None, {onnx_in[0][0]: x})[0]
        refs[n] = ref
        if d.shape != ref.shape:
            raise Stop(f"{n}: device output shape {d.shape} != ORT {ref.shape}")
        rows.append({"frame": n, "cosine": cosine(ref, d),
                     "max_abs_diff": float(np.abs(ref.astype(np.float64) - d).max()),
                     "finite": bool(np.isfinite(d).all())})
    np.savez(out / "device_outputs.npz", **dict(zip(names, arrs)))
    np.savez(out / "ort_fp32_outputs.npz", **refs)
    cos = np.array([r["cosine"] for r in rows])
    S["accuracy"] = {"frames": len(rows), "mean_cos": float(cos.mean()),
                     "min_cos": float(cos.min()), "max_cos": float(cos.max()),
                     "max_abs_diff": max(r["max_abs_diff"] for r in rows),
                     "all_finite": all(r["finite"] for r in rows), "per_frame": rows}
    acc = S["accuracy"]
    print(f"[accuracy] mean {acc['mean_cos']:.6f}  min {acc['min_cos']:.6f}  "
          f"max abs diff {acc['max_abs_diff']:.3e}  all finite {acc['all_finite']}", flush=True)
    if not acc["all_finite"]:
        problems.append("NaN/inf in device outputs (fp16 overflow? doc 16 bug 10)")
    if acc["mean_cos"] < GATE_MEAN_COS:
        problems.append(f"device mean cosine {acc['mean_cos']:.6f} < {GATE_MEAN_COS}")
    if problems:
        raise Stop("; ".join(problems))


def reanalyze(out):
    """Recompute each profile's breakdown from the saved profile_*.json into summary.json."""
    S = json.loads((out / "summary.json").read_text())
    for tag in ("1", "2"):
        prof = json.loads((out / f"profile_{tag}.json").read_text())
        p = S[f"profile{tag}"]
        p["breakdown"] = latency_breakdown(prof["execution_detail"],
                                           p["estimated_inference_time_ms"])
        b = p["breakdown"]
        print(f"[profile{tag}] metric {b['per_layer_metric']}  sum {b.get('sum_layers')}")
    S["breakdown_reanalyzed"] = datetime.datetime.now().isoformat(timespec="seconds")
    (out / "summary.json").write_text(json.dumps(S, indent=2, default=str))
    return 0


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

    S = {"started": datetime.datetime.now().isoformat(timespec="seconds"),
         "qai_hub": hub.__version__, "device": args.device, "qairt_requested": args.qairt,
         "onnx": str(args.onnx), "onnx_sha256": file_sha256(args.onnx)}
    try:
        run(args, S, args.out)
        S["gate_G2"] = "PASS"
    except Stop as e:
        S["gate_G2"] = f"STOP: {e}"
    finally:
        S["finished"] = datetime.datetime.now().isoformat(timespec="seconds")
        S.setdefault("gate_G2", "ERROR (exception; see traceback)")
        (args.out / "summary.json").write_text(json.dumps(S, indent=2, default=str))
    print(f"[gate] G2 {S['gate_G2']}  -> {args.out / 'summary.json'}")
    return 0 if S["gate_G2"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
