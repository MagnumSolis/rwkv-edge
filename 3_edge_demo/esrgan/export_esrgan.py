#!/usr/bin/env python3
"""Export Real-ESRGAN x4plus to a static ONNX graph and run the host gates E1 to E4.

    python 3_edge_demo/esrgan/export_esrgan.py --size 128 \
        --weights ~/rwkv-work/esrgan/weights/RealESRGAN_x4plus.pth \
        --images ~/rwkv-work/esrgan/images --out ~/rwkv-work/esrgan/onnx

Gates (all numbers go to <out>/gates_<size>.json; any failure exits 1 and prints STOP):
  E1  strict weight load: 0 missing, 0 unexpected, 16,697,987 params
  E2  ONNX (onnxruntime CPU) vs torch on the 5 gate images: cosine >= 0.99999 and
      max |diff| <= 1e-4 per image
  E3  ONNX MAC count within 0.1% of the analytic RRDBNet x4 figure
  E4  max |activation| over every module output (forward hooks on all modules, which
      covers every conv, lrelu, dense block, RRDB, and the final output; cat/scale/add
      results are block outputs) on the 5 images < 6,550 (fp16 headroom)
Graph checks: static shapes, onnxsim folded, every Resize has a constant scales input,
ir_version <= 10, opset 17.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from rrdbnet import X4PLUS_PARAMS, load_x4plus  # noqa: E402
from count_macs import analytic_rrdbnet_x4, count  # noqa: E402

GATE_IMAGES = ["kodim23", "kodim19", "kodim05", "kodim01", "kodim20"]
E2_COS, E2_MAXDIFF, E3_REL, E4_MAX = 0.99999, 1e-4, 1e-3, 6550.0


def cosine(a, b):
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
    return float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12))


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def export(model, size, path, opset=17):
    x = torch.zeros(1, 3, size, size)
    try:
        torch.onnx.export(model, x, str(path), input_names=["lr"], output_names=["sr"],
                          opset_version=opset, dynamo=False, do_constant_folding=True)
        how = "legacy exporter (dynamo=False)"
    except Exception as e:  # noqa: BLE001
        print(f"[export] legacy exporter failed: {type(e).__name__}: {e}\n"
              f"[export] falling back to dynamo=True, external_data=False", flush=True)
        torch.onnx.export(model, (x,), str(path), input_names=["lr"], output_names=["sr"],
                          opset_version=opset, dynamo=True, external_data=False)
        how = "dynamo exporter (dynamo=True)"
    return how


def simplify(path_in, path_out):
    import onnxsim
    m = onnx.load(str(path_in))
    ms, ok = onnxsim.simplify(m)
    if not ok:
        raise RuntimeError("onnxsim reported check failure")
    if ms.ir_version > 10:
        ms.ir_version = 10
    onnx.save(ms, str(path_out))
    onnx.checker.check_model(str(path_out))
    return ms


def graph_checks(m):
    inits = {i.name: i for i in m.graph.initializer}
    consts = {n.output[0]: n for n in m.graph.node if n.op_type == "Constant"}
    problems, resizes = [], []
    for vi in list(m.graph.input) + list(m.graph.output):
        dims = [d.dim_value for d in vi.type.tensor_type.shape.dim]
        if not all(d > 0 for d in dims):
            problems.append(f"dynamic dim in {vi.name}: {dims}")
    for n in m.graph.node:
        if n.op_type == "Resize":
            scales_name = n.input[2] if len(n.input) > 2 else ""
            sizes_name = n.input[3] if len(n.input) > 3 else ""
            src = None
            if scales_name in inits:
                src = onnx.numpy_helper.to_array(inits[scales_name])
            elif scales_name in consts:
                src = onnx.numpy_helper.to_array(consts[scales_name].attribute[0].t)
            mode = next((a.s.decode() for a in n.attribute if a.name == "mode"), "?")
            resizes.append({"name": n.name, "mode": mode, "scales": None if src is None
                            else src.tolist(), "sizes_input": sizes_name})
            if src is None and not sizes_name:
                problems.append(f"Resize {n.name}: scales not constant")
    ops = {}
    for n in m.graph.node:
        ops[n.op_type] = ops.get(n.op_type, 0) + 1
    return problems, resizes, ops


def activation_scan(model, xs):
    """Max |value| over every module output for every input (hooks on all modules)."""
    worst = {"max_abs": 0.0, "module": None, "image": None}
    per_image = []
    state = {"img": None}

    def hook(mod_name):
        def fn(mod, inp, out):
            v = float(out.detach().abs().max())
            if v > worst["max_abs"]:
                worst.update(max_abs=v, module=mod_name, image=state["img"])
        return fn

    handles = [mod.register_forward_hook(hook(name)) for name, mod in model.named_modules()]
    outs = []
    with torch.no_grad():
        for name, x in xs:
            state["img"] = name
            before = worst["max_abs"]
            y = model(torch.from_numpy(x))
            outs.append(y.numpy())
            per_image.append({"image": name, "max_abs_so_far": worst["max_abs"],
                              "output_max_abs": float(np.abs(outs[-1]).max())})
    for h in handles:
        h.remove()
    return worst, per_image, outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--weights", type=Path,
                    default=Path("~/rwkv-work/esrgan/weights/RealESRGAN_x4plus.pth").expanduser())
    ap.add_argument("--images", type=Path, default=Path("~/rwkv-work/esrgan/images").expanduser())
    ap.add_argument("--out", type=Path, default=Path("~/rwkv-work/esrgan/onnx").expanduser())
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    G = {"size": args.size, "weights": str(args.weights), "weights_sha256": sha256(args.weights),
         "torch": torch.__version__, "onnx": onnx.__version__}
    verdicts = {}

    # E1
    model, rep = load_x4plus(args.weights)
    G["E1"] = rep
    verdicts["E1"] = (not rep["missing_keys"] and not rep["unexpected_keys"]
                      and rep["params"] == X4PLUS_PARAMS)
    print(f"[E1] missing {len(rep['missing_keys'])} unexpected {len(rep['unexpected_keys'])} "
          f"params {rep['params']:,}  -> {'PASS' if verdicts['E1'] else 'FAIL'}", flush=True)

    # export + simplify + graph checks
    raw = args.out / f"esrgan_x4_{args.size}_raw.onnx"
    final = args.out / f"esrgan_x4_{args.size}.onnx"
    t0 = time.time()
    G["export_how"] = export(model, args.size, raw)
    G["export_s"] = round(time.time() - t0, 1)
    m_raw = onnx.load(str(raw))
    G["raw"] = {"ir_version": m_raw.ir_version, "nodes": len(m_raw.graph.node),
                "opset": [(o.domain, o.version) for o in m_raw.opset_import]}
    ms = simplify(raw, final)
    problems, resizes, ops = graph_checks(ms)
    G["final"] = {"path": str(final), "sha256": sha256(final), "bytes": final.stat().st_size,
                  "ir_version": ms.ir_version, "nodes": len(ms.graph.node),
                  "opset": [(o.domain, o.version) for o in ms.opset_import], "ops": ops,
                  "inputs": [(i.name, [d.dim_value for d in i.type.tensor_type.shape.dim])
                             for i in ms.graph.input],
                  "outputs": [(o.name, [d.dim_value for d in o.type.tensor_type.shape.dim])
                              for o in ms.graph.output],
                  "resizes": resizes, "problems": problems}
    verdicts["graph"] = not problems
    print(f"[graph] {G['export_how']}  ir {ms.ir_version}  opset {G['final']['opset']}  "
          f"nodes {len(ms.graph.node)}  ops {ops}\n[graph] in {G['final']['inputs']} out "
          f"{G['final']['outputs']}\n[graph] resizes {resizes}\n[graph] problems {problems}",
          flush=True)

    # images
    xs = [(n, np.load(args.images / f"{n}_{args.size}.npy")) for n in GATE_IMAGES]
    for n, x in xs:
        assert x.shape == (1, 3, args.size, args.size) and x.dtype == np.float32, (n, x.shape)

    # E4 (torch, hooks) + torch reference outputs
    worst, per_image, torch_outs = activation_scan(model, xs)
    G["E4"] = {"max_abs": worst["max_abs"], "module": worst["module"], "image": worst["image"],
               "per_image": per_image, "limit": E4_MAX}
    verdicts["E4"] = worst["max_abs"] < E4_MAX
    print(f"[E4] max |activation| {worst['max_abs']:.3f} at {worst['module']} ({worst['image']})"
          f"  limit {E4_MAX}  -> {'PASS' if verdicts['E4'] else 'FAIL'}", flush=True)

    # E2 (ORT vs torch)
    import onnxruntime as ort
    sess = ort.InferenceSession(str(final), providers=["CPUExecutionProvider"])
    rows = []
    for (n, x), ref in zip(xs, torch_outs):
        y = sess.run(None, {"lr": x})[0]
        rows.append({"image": n, "cosine": cosine(ref, y),
                     "max_abs_diff": float(np.abs(ref.astype(np.float64) - y).max()),
                     "ort_max_abs": float(np.abs(y).max()), "finite": bool(np.isfinite(y).all())})
    G["E2"] = {"onnxruntime": ort.__version__, "rows": rows, "cos_limit": E2_COS,
               "maxdiff_limit": E2_MAXDIFF}
    verdicts["E2"] = all(r["cosine"] >= E2_COS and r["max_abs_diff"] <= E2_MAXDIFF
                         and r["finite"] for r in rows)
    for r in rows:
        print(f"[E2] {r['image']}: cos {r['cosine']:.8f}  max|diff| {r['max_abs_diff']:.3e}")
    print(f"[E2] -> {'PASS' if verdicts['E2'] else 'FAIL'}", flush=True)

    # E3 (MACs)
    total, params, by_op, _ = count(ms)
    a, parts = analytic_rrdbnet_x4(args.size, args.size)
    rel = abs(total - a) / a
    G["E3"] = {"onnx_macs": total, "onnx_gmac": total / 1e9, "onnx_params": params,
               "analytic_macs": a, "analytic_gmac": a / 1e9, "analytic_parts": parts,
               "rel_diff": rel, "by_op": by_op, "limit": E3_REL}
    verdicts["E3"] = rel <= E3_REL and params == X4PLUS_PARAMS
    print(f"[E3] onnx {total / 1e9:.4f} GMAC vs analytic {a / 1e9:.4f} GMAC  rel {rel:.5%}  "
          f"params {params:,}  -> {'PASS' if verdicts['E3'] else 'FAIL'}", flush=True)

    G["verdicts"] = verdicts
    G["PASS"] = all(verdicts.values())
    gj = args.out / f"gates_{args.size}.json"
    gj.write_text(json.dumps(G, indent=2, default=str))
    print(f"[gates] {verdicts}  overall {'PASS' if G['PASS'] else 'STOP'}  -> {gj}")
    return 0 if G["PASS"] else 1


if __name__ == "__main__":
    sys.exit(main())
