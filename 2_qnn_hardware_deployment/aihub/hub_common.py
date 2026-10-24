#!/usr/bin/env python3
"""Shared Qualcomm AI Hub helpers for the doc 17 runners.

Used by run_fp32_baseline.py (Phase 2) and run_quantized.py (Phase 3): frame
loading (manifest md5-checked), compile + compiled-I/O layout check, profile x2
(NPU-only check, repeatability, per-op breakdown), N-frame inference + accuracy
vs local ORT FP32, summary.json writing, and the offline --reanalyze of saved
profiles. Every failed doc 17 check raises Stop.
"""
import datetime
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import qai_hub as hub

REPO = Path(__file__).resolve().parents[2]
GATES = REPO / "1_mlee_quantization" / "gates"
sys.path.insert(0, str(GATES))
from ten_input_gate import cosine, file_sha256  # noqa: E402,F401

REPEAT_TOL = 0.10  # max relative gap between the two profile runs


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


def onnx_io(sess):
    return ([(i.name, list(i.shape)) for i in sess.get_inputs()],
            [(o.name, list(o.shape)) for o in sess.get_outputs()])


def ort_refs(sess, names, xs):
    """Local ORT outputs per frame (the accuracy reference)."""
    in_name = sess.get_inputs()[0].name
    return {n: sess.run(None, {in_name: x})[0] for n, x in zip(names, xs)}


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


def finish_compile(cjob, onnx_in, onnx_out, out, S, dlc_name):
    """Wait for a qnn_dlc compile, save the DLC + metadata, check the compiled
    I/O against the ONNX (doc 16 bug 4). Returns (target model, input name)."""
    wait_ok(cjob, "compile", out, S)
    target = cjob.get_target_model()
    dlc = cjob.download_target_model(str(out / dlc_name))
    S["dlc_bytes"] = Path(dlc).stat().st_size
    S["target_model_id"] = target.model_id
    S["target_metadata"] = {k.name: v for k, v in target.metadata.items()}
    S["qairt_sdk_version"] = S["target_metadata"].get("QAIRT_SDK_VERSION")
    print(f"[compile] target {target.model_id}  metadata {S['target_metadata']}", flush=True)

    dev_in, dev_out = io_list(target.input_spec), io_list(target.output_spec)
    S["compiled_io"] = {"inputs": dev_in, "outputs": dev_out}
    print(f"[layout] onnx in {onnx_in} out {onnx_out}")
    print(f"[layout] dlc  in {dev_in} out {dev_out}", flush=True)
    if ([s for _, s, _ in dev_in] != [s for _, s in onnx_in]
            or [s for _, s, _ in dev_out] != [s for _, s in onnx_out]):
        raise Stop(f"layout mismatch: onnx {onnx_in}->{onnx_out} vs dlc {dev_in}->{dev_out}")
    if not all(is_float32(d) for _, _, d in dev_in + dev_out):
        raise Stop(f"compiled I/O is not float32: {dev_in} {dev_out}")
    return target, dev_in[0][0]


def measure(target, device, run_opts, in_name, names, xs, refs, out, S, prefix):
    """profile #1 (must be 100% NPU) -> profile #2 + inference on all frames ->
    repeatability + per-frame accuracy vs refs (into S["accuracy"]).
    Raises Stop on fatal checks; returns the non-fatal problems found."""
    p1 = hub.submit_inference_job(target, device, inputs={in_name: [xs[0]]},
                                  name=f"{prefix}_profile1", options=run_opts, profile=True)
    wait_ok(p1, "profile1", out, S)
    S["profile1"].update(profile_summary(p1, out, "1"))
    print_profile("profile1", S["profile1"])
    msg = npu_problem(S["profile1"], "profile1")
    if msg:
        raise Stop(msg)

    p2 = hub.submit_inference_job(target, device, inputs={in_name: [xs[0]]},
                                  name=f"{prefix}_profile2", options=run_opts, profile=True)
    inf = hub.submit_inference_job(target, device, inputs={in_name: xs},
                                   name=f"{prefix}_bench{len(xs)}", options=run_opts,
                                   profile=False)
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

    wait_ok(inf, "inference", out, S)
    dev = inf.download_output_data()
    if len(dev) != 1:
        raise Stop(f"expected 1 output, got {list(dev)}")
    S["device_output_name"] = next(iter(dev))
    arrs = next(iter(dev.values()))
    if len(arrs) != len(xs):
        raise Stop(f"expected {len(xs)} outputs, got {len(arrs)}")
    rows = []
    for n, d in zip(names, arrs):
        ref = refs[n]
        if d.shape != ref.shape:
            raise Stop(f"{n}: device output shape {d.shape} != ORT {ref.shape}")
        rows.append({"frame": n, "cosine": cosine(ref, d),
                     "max_abs_diff": float(np.abs(ref.astype(np.float64) - d).max()),
                     "finite": bool(np.isfinite(d).all())})
    np.savez(out / "device_outputs.npz", **dict(zip(names, arrs)))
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
    return problems


def new_summary(args):
    return {"started": datetime.datetime.now().isoformat(timespec="seconds"),
            "qai_hub": hub.__version__, "device": args.device, "qairt_requested": args.qairt,
            "onnx": str(args.onnx), "onnx_sha256": file_sha256(args.onnx)}


def run_main(run, args, out, S, gate_key, label):
    """S[gate_key] = run(args, S, out), or 'STOP: ...'; always writes summary.json.
    Exit 0 unless the verdict is a STOP/ERROR."""
    try:
        S[gate_key] = run(args, S, out)
    except Stop as e:
        S[gate_key] = f"STOP: {e}"
    finally:
        S["finished"] = datetime.datetime.now().isoformat(timespec="seconds")
        S.setdefault(gate_key, "ERROR (exception; see traceback)")
        (out / "summary.json").write_text(json.dumps(S, indent=2, default=str))
    print(f"[gate] {label} {S[gate_key]}  -> {out / 'summary.json'}")
    return 1 if S[gate_key].startswith(("STOP", "ERROR")) else 0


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
