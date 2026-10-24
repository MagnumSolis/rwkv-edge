#!/usr/bin/env python3
"""10-input equivalence gate (doc 17 working rule 1).

Compares a reference against an ONNX candidate on ten fixed, diverse
1x3x224x224 float32 inputs and prints per-input cosine + max abs diff.
PASS iff every output is finite and min cosine >= --threshold (0.99999).
REF is an .onnx (run in onnxruntime CPU) or a torch-reference .npz written
by make_torch_reference.py (decision L5); CAND is always an .onnx.

Re-created from the spec in doc 10 §Step 5 (Aditya's ~/qnn/gate/*.py were
never committed): gaussian, uniform, wide gaussian, narrow gaussian,
half-normal, U[0,1], constant, structured half-plane, gradient ramp,
mixture; numpy rng seed 123. The original's distribution parameters were
not recorded, so the ones in make_inputs() are this track's definition and
must not change once the first gate result is logged in doc 17.

Also prints a census of each ONNX model (node count, op counts, zero-extent
tensors in inputs/outputs/initializers/value_info -- doc 16 bug 2) so every
gate run records it.

Usage (env rwkv):
    python 1_mlee_quantization/gates/ten_input_gate.py REF.onnx|REF.npz CAND.onnx \
        [--threshold 0.99999] [--json result.json]
Exit code: 0 PASS, 1 FAIL.
"""
import argparse
import hashlib
import json
import sys
from collections import Counter

import numpy as np
import onnx
import onnxruntime as ort

SEED = 123
SHAPE = (1, 3, 224, 224)


def make_inputs(seed=SEED):
    """Ten named inputs, drawn in this fixed order from one rng."""
    rng = np.random.default_rng(seed)
    w = SHAPE[3]
    half_plane = np.ones(SHAPE)
    half_plane[..., w // 2:] = -1.0
    xs = {}
    xs["gaussian"] = rng.normal(0.0, 1.0, SHAPE)
    xs["uniform"] = rng.uniform(-1.0, 1.0, SHAPE)
    xs["wide_gaussian"] = rng.normal(0.0, 3.0, SHAPE)
    xs["narrow_gaussian"] = rng.normal(0.0, 0.1, SHAPE)
    xs["half_normal"] = np.abs(rng.normal(0.0, 1.0, SHAPE))
    xs["u01"] = rng.uniform(0.0, 1.0, SHAPE)
    xs["constant"] = np.full(SHAPE, 0.5)
    xs["half_plane"] = half_plane
    xs["gradient_ramp"] = np.broadcast_to(np.linspace(-2.0, 2.0, w), SHAPE)
    pick = rng.random(SHAPE) < 0.5
    xs["mixture"] = np.where(pick, rng.normal(-1.0, 0.5, SHAPE),
                             rng.normal(1.0, 0.5, SHAPE))
    return {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in xs.items()}


def input_digest(inputs):
    """sha256 per input, so a saved reference can prove it saw the same inputs."""
    return {k: hashlib.sha256(x.tobytes()).hexdigest() for k, x in inputs.items()}


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _has_zero_dim(vi):
    return any(d.HasField("dim_value") and d.dim_value == 0
               for d in vi.type.tensor_type.shape.dim)


def census(path):
    m = onnx.load(path)
    g = onnx.shape_inference.infer_shapes(m).graph
    zero = {v.name for v in list(g.input) + list(g.output) + list(g.value_info)
            if _has_zero_dim(v)}
    zero |= {t.name for t in g.initializer if 0 in t.dims}
    return {"path": path, "kind": "onnx", "sha256": file_sha256(path),
            "ir_version": m.ir_version,
            "opsets": {o.domain or "ai.onnx": o.version for o in m.opset_import},
            "nodes": len(m.graph.node),
            "ops": dict(Counter(n.op_type for n in m.graph.node).most_common()),
            "zero_extent_tensors": len(zero)}


def census_npz(path):
    z = np.load(path)
    return {"path": path, "kind": "torch-npz", "sha256": file_sha256(path),
            "torch_version": str(z["torch_version"]), "wkv": str(z["wkv"]),
            "ckpt_sha256": str(z["ckpt_sha256"])}


def run_all(path, inputs):
    """Run every input through one model; the session is freed on return."""
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    in_meta = sess.get_inputs()
    assert len(in_meta) == 1 and list(in_meta[0].shape) == list(SHAPE), \
        (path, [(i.name, i.shape) for i in in_meta])
    name = in_meta[0].name
    outs = {k: sess.run(None, {name: x}) for k, x in inputs.items()}
    return outs, [(o.name, list(o.shape)) for o in sess.get_outputs()]


def load_npz_ref(path, inputs):
    """Outputs saved by make_torch_reference.py; its inputs must be ours."""
    z = np.load(path)
    names = [str(n) for n in z["input_names"]]
    if names != list(inputs):
        sys.exit(f"[error] {path}: input names {names} != {list(inputs)}")
    saved = dict(zip(names, (str(d) for d in z["input_sha256"])))
    if saved != input_digest(inputs):
        sys.exit(f"[error] {path}: saved inputs differ from make_inputs() "
                 "(numpy version drift between envs?)")
    outs = {k: [z[f"out_{k}"]] for k in names}
    return outs, [(str(z["output_name"]), list(outs[names[0]][0].shape))]


def cosine(a, b):
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
    return float(np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-30))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ref", help=".onnx, or a .npz from make_torch_reference.py")
    p.add_argument("cand")
    p.add_argument("--threshold", type=float, default=0.99999)
    p.add_argument("--json", help="write the full result here")
    args = p.parse_args()
    ref_is_npz = args.ref.endswith(".npz")

    print(f"[info] onnx {onnx.__version__}  onnxruntime {ort.__version__}  "
          f"ort_opt_level {ort.SessionOptions().graph_optimization_level}  seed {SEED}")
    cens = {"ref": census_npz(args.ref) if ref_is_npz else census(args.ref),
            "cand": census(args.cand)}
    for role, c in cens.items():
        if c["kind"] == "torch-npz":
            print(f"[census] {role}: torch reference  torch={c['torch_version']}  "
                  f"wkv={c['wkv']}  ckpt_sha256={c['ckpt_sha256'][:16]}  "
                  f"sha256={c['sha256'][:16]}")
            continue
        print(f"[census] {role}: {c['nodes']} nodes  ir={c['ir_version']}  "
              f"opsets={c['opsets']}  zero-extent={c['zero_extent_tensors']}  "
              f"sha256={c['sha256'][:16]}")
        print(f"[census] {role} ops: {c['ops']}")

    inputs = make_inputs()
    if ref_is_npz:
        ref_out, ref_meta = load_npz_ref(args.ref, inputs)
    else:
        ref_out, ref_meta = run_all(args.ref, inputs)
    cand_out, cand_meta = run_all(args.cand, inputs)
    if ref_is_npz:
        # the torch reference names its output itself; only shapes must agree
        print(f"[info] output names: ref {[n for n, _ in ref_meta]}  "
              f"cand {[n for n, _ in cand_meta]}")
        if [s for _, s in ref_meta] != [s for _, s in cand_meta]:
            sys.exit(f"[error] output shape mismatch: {ref_meta} vs {cand_meta}")
    elif ref_meta != cand_meta:
        sys.exit(f"[error] output signature mismatch: {ref_meta} vs {cand_meta}")

    rows = []
    for k in inputs:
        for (oname, _), a, b in zip(ref_meta, ref_out[k], cand_out[k]):
            row = {"input": k, "output": oname, "cosine": cosine(a, b),
                   "max_abs_diff": float(np.abs(a.astype(np.float64) - b).max()),
                   "finite": bool(np.isfinite(a).all() and np.isfinite(b).all())}
            rows.append(row)
            print(f"[gate] {k:16s} {oname}: cosine={row['cosine']:.8f}  "
                  f"max_abs_diff={row['max_abs_diff']:.3e}  finite={row['finite']}")

    cos = [r["cosine"] for r in rows]
    passed = all(r["finite"] for r in rows) and min(cos) >= args.threshold
    verdict = "PASS" if passed else "FAIL"
    print(f"[gate] mean cosine {np.mean(cos):.8f}  min {min(cos):.8f}  "
          f"max abs diff {max(r['max_abs_diff'] for r in rows):.3e}  "
          f"threshold {args.threshold}  -> {verdict}")
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"verdict": verdict, "threshold": args.threshold, "seed": SEED,
                       "census": cens, "rows": rows}, f, indent=2)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
