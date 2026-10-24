#!/usr/bin/env python3
"""Phase 3: AI Hub quantization run, w8a8 (Q-a) or w8a16 (Q-b) (doc 17).

  1. compile ONNX -> ONNX (--target_runtime onnx --output_names features; AI Hub
     docs: "allows the compiler to run optimization passes prior to
     quantization"), download as one file, GATE it locally vs the source ONNX
     (ten_input_gate.py, min cos >= 0.99999) + census. FAIL -> STOP, no quantize.
  2. submit_quantize_job on that model: real calibration frames (manifest order,
     md5-checked), weights INT8, activations INT8|INT16,
     --range_scheme mse_minimizer (= today's 'auto', pinned).
  3. download the QDQ ONNX; census Q/DQ nodes + the dtypes actually used; host
     ORT run on the benchmark frames = "host simulation, NOT accuracy evidence"
     (doc 16 bug 9).
  4. compile QDQ -> qnn_dlc with --qairt_version (decision L6), float I/O (no
     --quantize_io), NO default_graph_htp_precision=FLOAT16 (unset = quantized).
  5. profile x2 + inference on the benchmark frames vs the SAME local ORT FP32
     reference as Phase 2 (recomputed and checked bit-identical to its npz).
     Any bit-width evidence in the compile/profile logs, target metadata and
     profile fields is recorded (never gated).
Verdict: int16 -> Gate G3, device mean cos >= 0.98. int8 -> expected collapse
(mean cos < 0.90); not collapsing is a STOP to report before interpreting.

Usage (env rwkv):
    python 2_qnn_hardware_deployment/aihub/run_quantized.py --act int8 \
        --onnx ~/rwkv-work/onnx/vrwkv_tiny_cumsum.onnx \
        --calib ~/rwkv-work/frames/real_calib --frames ~/rwkv-work/frames/real_bench \
        --phase2 ~/rwkv-work/hub_outputs/phase2 [--out DIR] \
        [--opt_compile_job JOBID] [--device "Samsung Galaxy S26"] [--qairt 2.51]
    python 2_qnn_hardware_deployment/aihub/run_quantized.py --reanalyze --out DIR
Exit code: 0 = expected verdict (G3 PASS / Q-a collapsed), 1 = STOP.
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import qai_hub as hub

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hub_common import (GATES, Stop, cosine, file_sha256, finish_compile,  # noqa: E402
                        load_frames, measure, new_summary, onnx_io, ort_refs,
                        reanalyze, run_main, wait_ok)

GATE_INT16_MEAN_COS = 0.98
COLLAPSE_BELOW = 0.90
ACT = {"int8": hub.QuantizeDtype.INT8, "int16": hub.QuantizeDtype.INT16}
TAG = {"int8": "qa_w8a8", "int16": "qb_w8a16"}
HOST_LABEL = "host simulation, NOT accuracy evidence (doc 16 bug 9)"
BITWIDTH_RE = re.compile(r"(u?s?fixed_point_\d+|float_?16|float_?32|fp16|fp32|u?int16|u?int8"
                         r"|bitwidth\W*\d+|\bbw\W*\d+|w8a16|w8a8)", re.I)


def single_file_onnx(downloaded, dest):
    """AI Hub returns an .onnx, an .onnx.zip, or a dir (.onnx [+ .data]); write
    one self-contained .onnx at dest (decision L5)."""
    src = Path(downloaded)
    if src.suffix == ".zip":
        unz = dest.parent / f"{dest.stem}_unzipped"
        shutil.rmtree(unz, ignore_errors=True)
        unz.mkdir(parents=True)
        with zipfile.ZipFile(src) as z:
            for m in z.namelist():
                if Path(m).is_absolute() or ".." in Path(m).parts:
                    raise Stop(f"{src}: unsafe zip member {m!r}")
            z.extractall(unz)
        src = unz
    if src.is_dir():
        found = sorted(src.rglob("*.onnx"))
        if len(found) != 1:
            raise Stop(f"{downloaded}: expected one .onnx, found {found}")
        src = found[0]
    onnx.save(onnx.load(str(src)), str(dest), save_as_external_data=False)
    return dest


def gate_onnx(ref, cand, out, tag):
    """Phase 1's ten_input_gate.py as a subprocess (same code, same output)."""
    js, log = out / f"gate_{tag}.json", out / f"gate_{tag}.log"
    r = subprocess.run([sys.executable, str(GATES / "ten_input_gate.py"), str(ref),
                        str(cand), "--threshold", "0.99999", "--json", str(js)],
                       capture_output=True, text=True)
    log.write_text(r.stdout + r.stderr)
    print(r.stdout + r.stderr, flush=True)
    if r.returncode != 0 or not js.exists():
        tail = (r.stdout + r.stderr).strip().splitlines()[-1:]
        raise Stop(f"gate on {cand.name} did not pass (exit {r.returncode}): {tail}; see {log}")
    res = json.loads(js.read_text())
    return {"verdict": res["verdict"],
            "min_cos": min(x["cosine"] for x in res["rows"]),
            "max_abs_diff": max(x["max_abs_diff"] for x in res["rows"]),
            "census": res["census"]["cand"]}


def qdq_census(path):
    """Q/DQ node counts and the zero-point dtypes actually used, split into
    weight (constant input) and activation quantizers."""
    m = onnx.load(str(path))
    g = m.graph
    inits = {t.name: t for t in g.initializer}
    consts = {n.output[0]: n.attribute[0].t for n in g.node
              if n.op_type == "Constant" and n.attribute and n.attribute[0].name == "value"}

    def zp_dtype(node):
        zp = node.input[2] if len(node.input) > 2 else ""
        t = inits.get(zp) or consts.get(zp)
        return onnx.TensorProto.DataType.Name(t.data_type).lower() if t else "default(uint8)"

    ql = [n for n in g.node if n.op_type == "QuantizeLinear"]
    is_const = lambda name: name in inits or name in consts  # noqa: E731
    return {"sha256": file_sha256(path), "ir_version": m.ir_version,
            "opsets": {o.domain or "ai.onnx": o.version for o in m.opset_import},
            "nodes": len(g.node),
            "QuantizeLinear": len(ql),
            "DequantizeLinear": sum(n.op_type == "DequantizeLinear" for n in g.node),
            "weight_q_dtypes": dict(Counter(zp_dtype(n) for n in ql if is_const(n.input[0]))),
            "activation_q_dtypes": dict(Counter(zp_dtype(n) for n in ql
                                                if not is_const(n.input[0]))),
            "ops": dict(Counter(n.op_type for n in g.node).most_common())}


def host_sim(qdq, names, xs, refs):
    """Diagnostic only: the QDQ ONNX in host ORT vs the FP32 reference."""
    try:
        sess = ort.InferenceSession(str(qdq), providers=["CPUExecutionProvider"])
    except Exception as e:  # noqa: BLE001 -- diagnostic, never a STOP
        return {"label": HOST_LABEL, "error": str(e)[:500]}
    in_name = sess.get_inputs()[0].name
    outs = {n: sess.run(None, {in_name: x})[0] for n, x in zip(names, xs)}
    cos = np.array([cosine(refs[n], outs[n]) for n in names])
    return {"label": HOST_LABEL, "frames": len(names), "mean_cos": float(cos.mean()),
            "min_cos": float(cos.min()),
            "all_finite": all(bool(np.isfinite(o).all()) for o in outs.values())}


def breakdown_vs(p2, S):
    """Profile #1 cost per op group: Phase 2 FP32 vs this variant."""
    b2, bq = p2["profile1"]["breakdown"], S["profile1"]["breakdown"]
    unit = bq.get("unit")
    f = {r["op"]: r for r in b2.get("by_op", [])}
    q = {r["op"]: r for r in bq.get("by_op", [])}
    rows = [{"op": op,
             "fp32_count": f.get(op, {}).get("count", 0), "fp32_share": f.get(op, {}).get("share"),
             "q_count": q.get(op, {}).get("count", 0), "q_share": q.get(op, {}).get("share"),
             f"fp32_{unit}": f.get(op, {}).get(unit, 0), f"q_{unit}": q.get(op, {}).get(unit, 0)}
            for op in sorted(set(f) | set(q), key=lambda o: -q.get(o, {}).get(unit, 0))]
    return {"unit": unit, "fp32_unit": b2.get("unit"),
            "fp32_sum": b2.get("sum_layers"), "q_sum": bq.get("sum_layers"), "rows": rows}


def bitwidth_evidence(out, S):
    """Record only: what the compile/profile logs, the target metadata and the
    profile fields say about the bit-widths actually used. Never raises."""
    try:
        by_op = S.get("profile1", {}).get("breakdown", {}).get("by_op", [])
        ev = {"target_metadata": S.get("target_metadata"),
              "profile_layer_fields": S.get("profile1", {}).get("breakdown", {})
                                       .get("fields_present"),
              "conversion_like_ops": [r for r in by_op if any(
                  k in r["op"] for k in ("convert", "quant", "cast"))],
              "logs": {}}
        for what in ("compile", "profile1"):
            d = out / "logs" / f"{what}_{S.get(what, {}).get('job', {}).get('id')}"
            tokens, samples = Counter(), []
            for f in sorted(d.glob("*")) if d.is_dir() else []:
                for line in f.read_text(errors="replace").splitlines():
                    hits = BITWIDTH_RE.findall(line)
                    if hits:
                        tokens.update(h.lower() for h in hits)
                        if len(samples) < 12:
                            samples.append(line.strip()[:240])
            ev["logs"][what] = {"dir": str(d), "token_counts": dict(tokens.most_common(20)),
                                "sample_lines": samples}
        ev["found_in_logs"] = any(v["token_counts"] for v in ev["logs"].values())
        return ev
    except Exception as e:  # noqa: BLE001 -- record-only
        return {"error": repr(e)}


def run(args, S, out):
    device = hub.Device(args.device)
    qv = f"--qairt_version {args.qairt}"
    tag = TAG[args.act]
    S.update(act=args.act, weights="int8",
             opt_compile_options="--target_runtime onnx --output_names features",
             quantize_options="--range_scheme mse_minimizer",
             compile_options=f"--target_runtime qnn_dlc {qv}", run_options=qv)

    names, xs = load_frames(args.frames)
    _, cxs = load_frames(args.calib)
    S.update(bench_frames=len(xs), calib_frames=len(cxs))
    sess = ort.InferenceSession(str(args.onnx), providers=["CPUExecutionProvider"])
    onnx_in, onnx_out = onnx_io(sess)
    S["onnx_io"] = {"inputs": onnx_in, "outputs": onnx_out}
    refs = ort_refs(sess, names, xs)
    p2_refs = np.load(args.phase2 / "ort_fp32_outputs.npz")
    if sorted(p2_refs.files) != sorted(names) or any(
            not np.array_equal(p2_refs[n], refs[n]) for n in names):
        raise Stop("local ORT FP32 reference differs from phase2/ort_fp32_outputs.npz")
    S["reference"] = "local ORT FP32, bit-identical to phase2/ort_fp32_outputs.npz"

    # 1. ONNX -> ONNX optimization pass, then gate it locally (a graph we did not author)
    if args.opt_compile_job:
        ojob = hub.get_job(args.opt_compile_job)
    else:
        model = hub.upload_model(str(args.onnx))
        S["model_id"] = model.model_id
        ojob = hub.submit_compile_job(model=model, device=device, name=f"p3_{tag}_opt_onnx",
                                      options=S["opt_compile_options"])
    wait_ok(ojob, "opt_compile", out, S)
    opt_model = ojob.get_target_model()
    S["opt_model_id"] = opt_model.model_id
    S["opt_metadata"] = {k.name: v for k, v in opt_model.metadata.items()}
    opt = single_file_onnx(ojob.download_target_model(str(out / "opt_download")),
                           out / "vrwkv_tiny_cumsum_opt.onnx")
    S["opt_gate"] = gate_onnx(args.onnx, opt, out, "opt")
    opt_in, _ = onnx_io(ort.InferenceSession(str(opt), providers=["CPUExecutionProvider"]))

    # 2. quantize on AI Hub with the real calibration frames
    qjob = hub.submit_quantize_job(model=opt_model, calibration_data={opt_in[0][0]: cxs},
                                   weights_dtype=hub.QuantizeDtype.INT8,
                                   activations_dtype=ACT[args.act],
                                   name=f"p3_{tag}_quantize", options=S["quantize_options"])
    wait_ok(qjob, "quantize", out, S)
    qdq_model = qjob.get_target_model()
    S["qdq_model_id"] = qdq_model.model_id
    qdq = single_file_onnx(qjob.download_target_model(str(out / "qdq_download")),
                           out / f"vrwkv_tiny_cumsum_{tag}_qdq.onnx")
    S["qdq_census"] = qdq_census(qdq)
    c = S["qdq_census"]
    print(f"[qdq] ir={c['ir_version']} opsets={c['opsets']} nodes={c['nodes']} "
          f"Q={c['QuantizeLinear']} DQ={c['DequantizeLinear']} "
          f"weights={c['weight_q_dtypes']} activations={c['activation_q_dtypes']}", flush=True)

    # 3. host diagnostic (never a gate)
    S["host_sim"] = host_sim(qdq, names, xs, refs)
    print(f"[host_sim] {S['host_sim']}", flush=True)

    # 4. QDQ -> qnn_dlc: float I/O, no FLOAT16 flag
    cjob = hub.submit_compile_job(model=qdq_model, device=device, name=f"p3_{tag}_qnn_dlc",
                                  options=S["compile_options"])
    target, in_name = finish_compile(cjob, onnx_in, onnx_out, out, S,
                                     f"vrwkv_tiny_cumsum_{tag}.dlc")
    S["fp32_dlc_bytes"] = (args.phase2 / "vrwkv_tiny_cumsum_fp32.dlc").stat().st_size
    S["dlc_ratio_vs_fp32"] = S["dlc_bytes"] / S["fp32_dlc_bytes"]

    # 5. device measurements + verdict
    problems = measure(target, device, S["run_options"], in_name, names, xs, refs, out, S,
                       f"p3_{tag}")
    S["breakdown_vs_phase2"] = breakdown_vs(
        json.loads((args.phase2 / "summary.json").read_text()), S)
    S["bitwidth_evidence"] = bitwidth_evidence(out, S)
    if problems:
        raise Stop("; ".join(problems))
    mean = S["accuracy"]["mean_cos"]
    if args.act == "int16":
        if mean < GATE_INT16_MEAN_COS:
            raise Stop(f"G3 FAIL: device mean cos {mean:.6f} < {GATE_INT16_MEAN_COS}")
        return "PASS"
    if mean >= COLLAPSE_BELOW:
        raise Stop(f"Q-a did NOT collapse: device mean cos {mean:.6f} >= {COLLAPSE_BELOW}; "
                   "report before interpreting")
    return f"COLLAPSED as expected (device mean cos {mean:.4f} < {COLLAPSE_BELOW})"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--act", choices=sorted(ACT))
    p.add_argument("--onnx", type=lambda s: Path(s).expanduser())
    p.add_argument("--calib", type=lambda s: Path(s).expanduser())
    p.add_argument("--frames", type=lambda s: Path(s).expanduser())
    p.add_argument("--phase2", type=lambda s: Path(s).expanduser(),
                   default=Path("~/rwkv-work/hub_outputs/phase2").expanduser())
    p.add_argument("--out", type=lambda s: Path(s).expanduser())
    p.add_argument("--device", default="Samsung Galaxy S26")
    p.add_argument("--qairt", default="2.51")
    p.add_argument("--opt_compile_job", help="reuse a finished ONNX->ONNX compile job")
    p.add_argument("--reanalyze", action="store_true",
                   help="only recompute breakdowns from saved profiles (needs --out)")
    args = p.parse_args()
    if args.reanalyze:
        if args.out is None:
            p.error("--reanalyze needs --out")
        return reanalyze(args.out)
    if None in (args.act, args.onnx, args.calib, args.frames):
        p.error("--act, --onnx, --calib and --frames are required")
    args.out = args.out or Path(f"~/rwkv-work/hub_outputs/phase3/{TAG[args.act]}").expanduser()
    args.out.mkdir(parents=True, exist_ok=True)
    gate_key, label = (("gate_G3", "G3") if args.act == "int16"
                       else ("control_Qa", "Q-a control"))
    return run_main(run, args, args.out, new_summary(args), gate_key, label)


if __name__ == "__main__":
    sys.exit(main())
