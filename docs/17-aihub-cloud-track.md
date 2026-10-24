# 17. Independent Cloud Track — Re-quantizing Vision-RWKV via Qualcomm AI Hub

**Owner:** Lakshit Tanwar (with Claude Code). **Branch:** `lakshit/aihub-cloud-track`
(forked from `vibe/vrwkv-onnx-export-fe1cca` @ a6e7a11). **Started:** 2026-10-24.

**Why this track exists.** Aditya's Semester-1 work (docs 01–16) passed the accuracy and
memory gates on his OnePlus 15R. Latency is still open, and the quantized model is *slower*
than FP32 there (118 ms vs 64.5 ms). This track redoes the quantization **independently**:
a different machine, a different quantizer (AI Hub / AIMET instead of qairt-quantizer), a
different runtime (QNN with native 16-bit instead of SNPE's 8-bit-only flavor) and hosted
devices instead of a phone on USB. Two independent routes to the same result make a
stronger MLEE report, and the route difference directly tests the main open question:

> **Is the 118 ms quantized-slower-than-FP32 result a property of the model, or of the
> SNPE runtime having no 16-bit engine?** (doc 14 §5.5, doc 10 Front A)

## Status

| Phase | What | Status |
|---|---|---|
| 0 | Environment: WSL2 + Claude Code + conda env + AI Hub token | DONE: Gate E0 PASS (2026-10-24): imports OK, 5 Hexagon v81 devices; target = Samsung Galaxy S26 (L4) |
| 1 | Rebuild the model chain locally (export → simplify → cleanup → gate) + real frames | PROPOSED: plan in §Phase 1 — proposal (awaiting approval); nothing run |
| 2 | AI Hub FP32 baseline on a hosted v81 device (latency + device cosine) | TODO |
| 3 | Quantize on AI Hub: w8a8 (collapse control) and w8a16 (the decisive test) | TODO |
| 4 | Decision D1: interpret, write up the finding | TODO |
| 5 | Latency work: Q-shift fusion → re-run 2–3; then chunk-size tuning | TODO |
| 6 | One confirmation run on Aditya's OnePlus 15R | TODO |
| 7 | Stretch: HOFAR head on the feature stream | TODO |

## Comparability rules

- AI Hub has no OnePlus 15R / SM8845. Use the closest **Hexagon v81** device (expected:
  Samsung Galaxy S26 family, SM8850). Confirm the Hexagon version from `hub.get_devices()`
  attributes and record it. If no v81 device is listed, STOP and report.
- **Absolute ms are not comparable across devices.** The S26 is a faster chip. Every claim
  is relative: variant vs variant on the same device, same QAIRT version, same options.
- Record the QAIRT version each job reports. AI Hub moves versions (2.50 as of Sep 2026).
- Accuracy = **on-device inference outputs** vs local FP32 onnxruntime outputs on the same
  50 held-out real frames (cosine per frame; report mean and min). Never use host-side
  quantized-simulation numbers as accuracy evidence (doc 16 bug 9).

## Phase 0 — Environment

1. In WSL2 Ubuntu: install Claude Code (`curl -fsSL https://claude.ai/install.sh | bash`),
   `gh auth login`, clone this repo, `git checkout lakshit/aihub-cloud-track`.
2. Miniforge → `conda create -n rwkv python=3.11`; CPU torch; `onnx`, `onnxruntime`,
   `onnxsim`, `qai-hub`, `numpy`, `pillow`. **Pin and record versions here.** Doc 16 used
   onnx 1.16.1 / onnxruntime 1.19.2 / onnxsim 0.8.1. Start from those where possible,
   to reduce export drift.
3. `mkdir -p ~/rwkv-work/{ckpt,onnx,frames,hub_outputs}`; clone OpenGVLab/Vision-RWKV to
   `~/rwkv-work/Vision-RWKV`; download `vrwkv_t_in1k_224.pth` to `~/rwkv-work/ckpt/`.
4. `qai-hub configure --api_token …` (Lakshit types it; never logged).
5. Smoke: `python -c "import qai_hub as hub; print([d.name for d in hub.get_devices()])"`.
   Record the v81 candidates and their attributes.

**Gate E0:** all imports succeed; AI Hub lists at least one Hexagon v81 device.

## Phase 1 — Rebuild the model chain (no AI Hub yet)

Reproduce Aditya's cumsum model from source (doc 14 §8):

1. `export_onnx.py --wkv cumsum --vrwkv_repo ~/rwkv-work/Vision-RWKV --ckpt … --out
   ~/rwkv-work/onnx/vrwkv_tiny_cumsum_raw.onnx`. Gate: the script's own torch-vs-ORT
   check, cosine ≥ 0.9999 (Aditya got 1.000000).
2. Also export `--wkv kernel` (the original unrolled graph), as the reference for gate 4.
3. onnxsim, then `rewrite_static_qshift.py` (no-op ScatterND cleanup), following the
   exact sequence in doc 10 §Step 4/Tier-1. Record the node count (Aditya: **2,288**). A
   different count is not automatically wrong, but STOP and report it.
4. **Re-create the 10-input gate** as `1_mlee_quantization/gates/ten_input_gate.py`.
   Aditya's scripts (`~/qnn/gate/*.py`) were never committed. Spec from doc 10 §Step 5:
   inputs = gaussian, uniform, wide gaussian, narrow gaussian, half-normal, U[0,1],
   constant, structured half-plane, gradient ramp, mixture; rng seed 123; compares two
   ONNX models in onnxruntime; prints per-input cosine + max abs diff; PASS iff min cosine
   ≥ 0.99999. Gate the cumsum model vs the kernel model (Aditya: min 0.99999988).
5. Real frames: `build_real_frames.py`, 200 calibration + 50 held-out benchmark frames,
   disjoint (doc 10 §Front C has the exact offsets/stride; reuse them). Keep NCHW float32
   for AI Hub, and record the license manifest.

**Gate G1:** export cosine ≥ 0.9999; 10-input gate PASS; node census recorded; frame sets
built with manifests.

## Phase 1 — proposal (awaiting approval)

**Status: awaiting Lakshit's approval. Nothing below has been run.**

Artifacts go in `~/rwkv-work/onnx/`, logs in `~/rwkv-work/logs/` (new). Every heavy command
runs under `/usr/bin/time -v … 2>&1 | tee <log>`, so peak RAM and wall time are recorded.

### P1.1 Export (env `rwkv-export`: torch 2.14.1, onnx 1.23.2, ORT 1.30.0)

In torch 2.14, `torch.onnx.export` defaults to `dynamo=True` and `external_data=True`, so each
export writes `X.onnx` + `X.onnx.data`. The two files must always travel together.

```bash
cd ~/rwkv-edge && conda activate rwkv-export && mkdir -p ~/rwkv-work/logs
# cumsum graph (the deliverable). Gate G1a = the script's own torch-vs-ORT cosine >= 0.9999
/usr/bin/time -v python 1_mlee_quantization/export_onnx.py --wkv cumsum \
  --vrwkv_repo ~/rwkv-work/Vision-RWKV --ckpt ~/rwkv-work/ckpt/vrwkv_t_in1k_224.pth \
  --out ~/rwkv-work/onnx/vrwkv_tiny_cumsum_raw.onnx 2>&1 | tee ~/rwkv-work/logs/p1_export_cumsum.log
# kernel graph (original unrolled = reference for the Tier-1 gate). Runs alone, after the cumsum export
/usr/bin/time -v python 1_mlee_quantization/export_onnx.py --wkv kernel \
  --vrwkv_repo ~/rwkv-work/Vision-RWKV --ckpt ~/rwkv-work/ckpt/vrwkv_t_in1k_224.pth \
  --out ~/rwkv-work/onnx/vrwkv_tiny_kernel_raw.onnx 2>&1 | tee ~/rwkv-work/logs/p1_export_kernel.log
```

STOP if an export crashes or its cosine is below 0.9999. `export_onnx.py` is not patched
without approval.

### P1.2 IR-version / opset hand-off check (rwkv-export → rwkv): STOP gate

Measured limits: env `rwkv` = onnx 1.16.1 (`onnx.IR_VERSION` = **10**, max ai.onnx opset
**21**) + ORT 1.19.2 (IR ≤ 10, opset ≤ 21). Env `rwkv-export` = onnx 1.23.2 (`IR_VERSION` =
**14**). This is a real risk: AGENTS.md pitfall 2 already mentions an "ir_version 14" model.
Also, `rewrite_static_qshift.py` calls `onnx.checker.check_model`, which rejects IR > 10 under
onnx 1.16.1.

(a) Producer side (`rwkv-export`), both raw files: print `ir_version`, every `opset_import`
(domain:version), `len(model.functions)`, producer name/version, node count, and whether the
initializers are external.

(b) Consumer side (`rwkv`), both raw files:

```python
import onnx, onnxruntime as ort, numpy as np
m = onnx.load(p)                                   # pulls X.onnx.data
print(m.ir_version, [(o.domain or "ai.onnx", o.version) for o in m.opset_import])
onnx.checker.check_model(p)                        # path form (external data)
s = ort.InferenceSession(p, providers=["CPUExecutionProvider"])
y = s.run(None, {"input": np.zeros((1, 3, 224, 224), np.float32)})[0]
assert y.shape == (1, 192, 14, 14)
```

PASS requires all of: ir_version ≤ 10, ai.onnx opset ≤ 21, no custom domain without a local
function, the checker passes, and the ORT session builds and runs. **On any failure: STOP,
log the verbatim error here and report. No IR rewriting, no re-export, no env upgrade
without Lakshit's decision.**

### P1.3 Simplify + cleanup (env `rwkv`; order from doc 14 §8 + the `rewrite_static_qshift.py` docstring + doc 10 §Static-rewrite)

```bash
conda activate rwkv; cd ~/rwkv-work/onnx
onnxsim vrwkv_tiny_cumsum_raw.onnx vrwkv_tiny_cumsum_sim.onnx                 2>&1 | tee ../logs/p1_sim.log
python ~/rwkv-edge/1_mlee_quantization/rewrite_static_qshift.py \
       vrwkv_tiny_cumsum_sim.onnx vrwkv_tiny_cumsum_static_raw.onnx           2>&1 | tee ../logs/p1_rewrite.log
onnxsim vrwkv_tiny_cumsum_static_raw.onnx vrwkv_tiny_cumsum.onnx              2>&1 | tee ../logs/p1_sim2.log
```

What the rewrite does: empty (no-op) ScatterND → Identity (doc 16 bug 2), and contiguous
ScatterND → Slice+Concat. The second onnxsim pass removes the Identities and the dead
empty-slice chains. The node census is recorded at every stage (raw / sim / static_raw /
final), because the docs don't say at which stage Aditya counted 2,288. STOP if the final
count ≠ 2,288 or a rewrite assert fires. The kernel model is not simplified (only ORT runs
it), which saves RAM.

### P1.4 Gates (env `rwkv`, new `1_mlee_quantization/gates/ten_input_gate.py`)

| Gate | REF | CAND | Pass |
|---|---|---|---|
| G1b onnxsim equivalence | cumsum_raw | cumsum_sim | min cos ≥ 0.99999 |
| G1c cleanup equivalence | cumsum_sim | cumsum (final) | min cos ≥ 0.99999, ScatterND = 0, zero-extent = 0 |
| G1d Tier-1 | kernel_raw | cumsum (final) | min cos ≥ 0.99999 (Aditya: 0.99999988, max abs 7.4e-3) |

### P1.5 Real frames (env `rwkv`, network; offsets from doc 10 §Front C)

```bash
python 2_qnn_hardware_deployment/build_real_frames.py --num 200 --out ~/rwkv-work/frames/real_calib
python 2_qnn_hardware_deployment/build_real_frames.py --num 50 --base_offset 125 --stride 1000 \
       --out ~/rwkv-work/frames/real_bench
```

Then check: 200 / 50 files of 602,112 B each, offsets disjoint (calib = 0, 250, … 49,750;
bench = 125 + 1000k, never a multiple of 250), license recorded in both manifests. Frames
stay NCHW float32.

### P1.6 Log + commit

This doc gets: versions, the sha256 of every .onnx, censuses, gate tables, peak RAM and wall
times, and a plain-language note. Commit doc 17 + `gates/ten_input_gate.py` (source only);
push on Lakshit's OK. **Gate G1** = P1.1 cosine + P1.2 + P1.4 all PASS + frame sets built.

### P1.7 `1_mlee_quantization/gates/ten_input_gate.py` (for review before it is written)

```python
#!/usr/bin/env python3
"""10-input ORT equivalence gate (doc 17 working rule 1).

Compares two ONNX models in onnxruntime (CPU) on ten fixed, diverse
1x3x224x224 float32 inputs and prints per-input cosine + max abs diff.
PASS iff every output is finite and min cosine >= --threshold (0.99999).

Re-created from the spec in doc 10 §Step 5 (Aditya's ~/qnn/gate/*.py were
never committed): gaussian, uniform, wide gaussian, narrow gaussian,
half-normal, U[0,1], constant, structured half-plane, gradient ramp,
mixture; numpy rng seed 123. The original's distribution parameters were
not recorded, so the ones in make_inputs() are this track's definition and
must not change once the first gate result is logged in doc 17.

Also prints a census of both models (node count, op counts, zero-extent
tensors -- doc 16 bug 2) so every gate run records it.

Usage (env rwkv):
    python 1_mlee_quantization/gates/ten_input_gate.py REF.onnx CAND.onnx \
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


def census(path):
    m = onnx.load(path)
    inferred = onnx.shape_inference.infer_shapes(m)
    zero = [v.name for v in inferred.graph.value_info
            if any(d.HasField("dim_value") and d.dim_value == 0
                   for d in v.type.tensor_type.shape.dim)]
    with open(path, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    return {"path": path, "sha256": sha, "ir_version": m.ir_version,
            "opsets": {o.domain or "ai.onnx": o.version for o in m.opset_import},
            "nodes": len(m.graph.node),
            "ops": dict(Counter(n.op_type for n in m.graph.node).most_common()),
            "zero_extent_tensors": len(zero)}


def run_all(path, inputs):
    """Run every input through one model; the session is freed on return."""
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    in_meta = sess.get_inputs()
    assert len(in_meta) == 1 and list(in_meta[0].shape) == list(SHAPE), \
        (path, [(i.name, i.shape) for i in in_meta])
    name = in_meta[0].name
    outs = {k: sess.run(None, {name: x}) for k, x in inputs.items()}
    return outs, [(o.name, o.shape) for o in sess.get_outputs()]


def cosine(a, b):
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
    return float(np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-30))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ref")
    p.add_argument("cand")
    p.add_argument("--threshold", type=float, default=0.99999)
    p.add_argument("--json", help="write the full result here")
    args = p.parse_args()

    print(f"[info] onnx {onnx.__version__}  onnxruntime {ort.__version__}  seed {SEED}")
    cens = {"ref": census(args.ref), "cand": census(args.cand)}
    for role, c in cens.items():
        print(f"[census] {role}: {c['nodes']} nodes  ir={c['ir_version']}  "
              f"opsets={c['opsets']}  zero-extent={c['zero_extent_tensors']}  "
              f"sha256={c['sha256'][:16]}")
        print(f"[census] {role} ops: {c['ops']}")

    inputs = make_inputs()
    ref_out, ref_meta = run_all(args.ref, inputs)
    cand_out, cand_meta = run_all(args.cand, inputs)
    if ref_meta != cand_meta:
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
```

Design choices to review: (1) the distribution parameters (σ=3 wide, σ=0.1 narrow, constant
0.5, ramp ±2, mixture N(±1, 0.5)) are new definitions, since the originals were not
recorded. (2) The models run one after another, so only one ORT session is in RAM at a
time. (3) The census is part of every gate run, which covers the "op-count census" in
CLAUDE.md rule 1. (4) ORT's default graph optimizations are used.

### P1.8 Memory / time

WSL: 7.6 GiB RAM (6.7 GiB free when measured), 2 GiB swap, 20 vCPU. There is no
`.wslconfig`, so WSL gets its default of ~50% of host RAM.

| Step | Peak RAM (estimate) | Time (estimate) | Risk |
|---|---|---|---|
| cumsum export | 1–3 GB | 1–5 min | low |
| kernel export (≈25k-node unrolled loop: 196 steps × 2 directions × 12 blocks; dynamo + onnxscript optimizer) | 3–7 GB | 10–40 min | **highest out-of-memory risk** |
| hand-off checks | < 1.5 GB | < 1 min | low |
| onnxsim ×2 + rewrite | 1–2 GB | 1–4 min | low |
| gates (the kernel session is the largest) | 1–2.5 GB | 1–5 min | low |
| frames | < 0.5 GB | 5–15 min (the HF API is flaky; the script retries with backoff) | network |

These are estimates; measured peak RAM and wall times replace them in the live log.

**WSL out-of-memory fallback** (exit 137 / `Killed`, or the shell freezes): STOP, record the
verbatim output and the last RAM reading, and report. The options are Lakshit's call:
(1) close Windows-side apps and retry once. (2) Lakshit creates `C:\Users\<you>\.wslconfig`
with `[wsl2]` / `memory=12GB` / `swap=16GB`, runs `wsl --shutdown` in PowerShell, and
retries. (3) Any exporter change (`optimize=False`, or the legacy `dynamo=False` path for the
kernel reference only) modifies `export_onnx.py`, so it needs a written spec first. Nothing
runs in parallel with the kernel export.

### P1.9 STOP points

Export crash or cosine < 0.9999 · hand-off check failure · rewrite assert · final node count
≠ 2,288 · any gate FAIL · out of memory · any frame-set check failure.

## Phase 2 — AI Hub FP32 baseline

1. `submit_compile_job(model=cumsum.onnx, device=<v81 device>, options="--target_runtime
   qnn_dlc")`. Check that the compiled model's input shape/layout matches ONNX
   (doc 16 bug 4).
2. `submit_profile_job` → latency (record mean/min, the compute-unit breakdown, and
   **how many ops fell back to CPU**. Any CPU fallback makes the latency number invalid
   for an NPU claim).
3. `submit_inference_job` on the 50 held-out frames → cosine vs local ORT FP32.

**Risk (known):** QNN *float* compiles on HTP reject Where/Select, ScatterNd and
non-scalar Gather (doc 16 bug 8, "the compile onion"). Aditya avoided this by using SNPE.
If the compile fails, capture the verbatim error and STOP. Do not rewrite the graph without
a spec.

**Gate G2:** compiles fully onto the NPU; device cosine ≥ 0.99 (Aditya FP32: 0.999995).

## Phase 3 — Quantization on AI Hub (the core of this track)

Pipeline per AI Hub docs: compile → ONNX (optimization pass) → `submit_quantize_job` (200
real calibration frames) → compile QDQ ONNX → `qnn_dlc` → profile + inference.

| Run | weights | activations | Purpose | Aditya's equivalent |
|---|---|---|---|---|
| Q-a | INT8 | INT8 | collapse control (reproduce the thesis on a 2nd toolchain) | 0.063 cos, 56.8 ms |
| Q-b | INT8 | **INT16** | decisive test: accuracy AND latency vs Phase 2 FP32 | 0.9968 cos, 118 ms |

Notes:
- AI Hub quantizes uniformly (no per-layer mixed precision). Aditya's passing recipe was
  also uniform: all activations INT16 + INT8 weights. His version mixed INT16/INT8
  activations and failed (0.95) because of 3,759 inserted converters (doc 10 §INT16
  fallback). One difference: Aditya's DLC had some 16-bit *params* (16:182, 8:114,
  32:27). AI Hub w8a16 puts all weights in INT8. Note this when comparing.
- Keep I/O float (no `--quantize_io`) so the inputs match the FP32 run.
- **Known risk:** on QAIRT 2.51 the QNN context route crashed on *every* quantized graph
  (doc 16 bug 1). AI Hub uses a different QAIRT version and pipeline. If Q-a/Q-b crash,
  run the differential control: a 1-MatMul INT8 synthetic (doc 10's "matq18") on the
  same device. If it also crashes, it's a runtime issue, not the model. STOP and report
  either way.

**Gate G3:** Q-b device cosine ≥ 0.98 (MLEE target). Q-a expected to collapse; if it does
NOT collapse, that is itself a finding: STOP and report before interpreting.

## Phase 4 — Decision D1 (written here, reviewed by Lakshit)

- If **Q-b latency < FP32 latency** on the same device: the 118 ms result was an SNPE-
  runtime artifact, and native 16-bit QNN gives small + accurate + faster. That's a
  report-grade finding and becomes the recommended deployment route.
- If **Q-b ≈ or > FP32**: the dispatch-bound diagnosis (doc 15 §2) holds on this runtime
  too. Fusion comes first, as planned.
- Either way, produce the side-by-side table: Aditya (SNPE, 15R) vs this track (QNN, S26).

## Phase 5 — Latency work (only after D1)

1. **Q-shift fusion** (doc 15 §4.1; doc 10 "Explainer session", Option A = a single
   Gather with a precomputed index table; Option B = an exact weight fold
   W_folded = W_shifted + (1−μ)·W, zero runtime ops). Write the spec into §Decisions
   first, get approval, implement export-side, gate ≥ 0.99999, record the census
   (expect ~900 fewer ops), then re-run Phase 2 + Q-b.
2. **Chunk-size tuning** 16 → 49 / 98. Re-audit the fp16 range (every materialized tensor
   ≤ 65504; doc 16 bug 10) and re-gate each size.

## Phase 6 — Confirmation on the real target (Aditya, once)

Hand Aditya the final ONNX + the exact commands. Decide with him beforehand which runtime
he uses (SNPE per his docs, or QNN if his crash doesn't reproduce on the newer SDK). Record
his result here next to the AI Hub number.

## Phase 7 — Stretch: HOFAR

Per doc 15 §4.3: CPU-side trajectory physics on the 1×192×14×14 feature stream,
pipelined under the NPU frame time.

---

## Environment (fill in Phase 0)

| Item | Version / value |
|---|---|
| Windows / WSL distro | Windows 10.0.26200.9711 · WSL 2.7.11.0 · Ubuntu 24.04.4 LTS (kernel 6.18.33.2-microsoft-standard-WSL2) · 7.6 GiB RAM + 2 GiB swap, 20 vCPU |
| Conda | Miniforge 26.7.2-0 (`~/miniforge3`, installer sha256 281b0ac7…4c05, verified against the GitHub release digest) |
| Python | 3.11.17 (both envs) |
| torch / onnx / onnxruntime / onnxsim | **env `rwkv-export`** (export only): torch 2.14.1+cpu, onnxscript 0.7.2, onnx 1.23.2, onnxruntime 1.30.0, numpy 1.26.4. **env `rwkv`** (everything else): onnx 1.16.1, onnxruntime 1.19.2, onnxsim 0.8.1, numpy 1.26.4, pillow 11.3.0, ml_dtypes 0.5.1. Full `pip freeze` in `~/rwkv-work/env-<name>.lock.txt` |
| qai-hub | 0.56.0 (env `rwkv`) |
| Vision-RWKV clone | OpenGVLab/Vision-RWKV @ `0e0e38a6fd4475ae3817e14420ab85fab08d9097` (2025-02-18) |
| Checkpoint | `vrwkv_t_in1k_224.pth`, 24,697,663 B, sha256 `663f966ab9860e43809d6e9beffc53f090487ac414aaf4ef06c9624f774cf49f` (matches the HF LFS hash) |
| AI Hub device used | `Samsung Galaxy S26` (exact qai-hub device name; Android 16). Decision L4 |
| Its Hexagon version / chipset | `hexagon:v81` · `chipset:sm8850-ad` · `chipset:qualcomm-snapdragon-8-elite-gen5-for-galaxy` · `soc-model:87` · `htp-supports-fp16:true` |
| QAIRT version reported by jobs | |

## Decisions

| # | Date | Decision | Reasoning | Outcome |
|---|---|---|---|---|
| L1 | 2026-10-24 | Redo quantization independently on AI Hub cloud devices; one OnePlus confirmation at the end | No access to Aditya's laptop/phone; a second toolchain tests the SNPE-runtime hypothesis | — |
| L2 | 2026-10-24 | Two conda envs: `rwkv-export` (torch 2.14.1 + onnxscript + onnx 1.23.2) for the export only; `rwkv` (doc 16's onnx 1.16.1 / ORT 1.19.2 / onnxsim 0.8.1 + qai-hub) for everything else. Python 3.11, numpy 1.26.4 in both | torch 2.14's dynamo exporter needs onnxscript, which needs onnx ≥1.17, so it can't share an env with onnx 1.16.1. This is the same split Aditya had (`torch` + `qnn` envs). Keeping doc 16's exact versions for onnxsim gives the best chance of reproducing the 2,288-node graph. numpy <2 because onnx 1.16.1 predates numpy-2 support | Both envs import clean, `pip check` clean |
| L3 | 2026-10-24 | Add `ml_dtypes==0.5.1` to env `rwkv` | onnxsim 0.8.1 imports `ml_dtypes` (in `onnxsim/deepseek_fp8.py`) but does not declare it, so `import onnxsim` failed with `ModuleNotFoundError: No module named 'ml_dtypes'`. Packaging bug, not a model issue | Fixed |
| L4 | 2026-10-24 | Target device for all Phase 2–5 jobs = `Samsung Galaxy S26` (the exact device name) | AI Hub lists no SM8845 / 8 Gen 5 / OnePlus device. All 5 v81 devices: `Samsung Galaxy S26`, `Samsung Galaxy S26+`, `Samsung Galaxy S26 Ultra`, `Samsung Galaxy S26 (Family)`, `Snapdragon X2 Elite CRD`. **Not the X2 Elite CRD:** a Windows laptop reference design (`os:windows`, `format:compute`, `chipset:sc8480xp`, `soc-model:88`), not a phone. **Not S26 (Family):** AI Hub may run each job on a different S26 model. The SoC is the same, but different phone bodies can sustain different clocks, which adds noise to the variant-vs-variant latency comparisons this track depends on. **Not S26+ / S26 Ultra:** same SoC, so no technical advantage. The base S26 is the closest phone class to the OnePlus 15R, and pinning one exact model is what matters. **Comparability:** the S26 reports `soc-model:87` (SM8850), while Aditya's SM8845 is socModel **97** (doc 16 §1). Same Hexagon **v81** generation, different SoC, so absolute latencies are **not comparable** (§Comparability rules); only variant-vs-variant on the S26 counts. Compiled binaries do not carry over either, so Phase 6 recompiles from ONNX for SM8845. If the S26 becomes unavailable, switch devices only together with a re-run of every baseline, and log it | — |

## Live log (append-only; newest at bottom)

Format per entry: date · phase · what was run (command / job options) · AI Hub job ID +
URL · device · QAIRT · result (numbers) · verbatim error if any · plain-language meaning.

**2026-10-24 · Phase 0 · environment build (no AI Hub jobs yet)**
- Miniforge: the `releases/latest` installer (26.9.4-0, 2 days old) ships no `.sha256` file
  (`curl: (22) … 404`), so we used 26.7.2-0 instead (2026-09-08). Its installer was checked
  against the SHA-256 digest from the GitHub release API: OK.
- Created envs `rwkv` and `rwkv-export` (Decision L2). Import check:
  - `rwkv-export`: torch 2.14.1+cpu (no CUDA), onnx 1.23.2, ORT 1.30.0, onnxscript 0.7.2,
    and `torch.onnx.export` importable.
  - `rwkv`: onnx 1.16.1, ORT 1.19.2, onnxsim 0.8.1, qai-hub 0.56.0. The first
    `import onnxsim` failed: `ModuleNotFoundError: No module named 'ml_dtypes'`. Fixed by
    adding ml_dtypes 0.5.1 (Decision L3).
  - `pip check` is clean in both envs.
- Created `~/rwkv-work/{ckpt,onnx,frames,hub_outputs}`, cloned Vision-RWKV @ 0e0e38a6, and
  downloaded the checkpoint. Its sha256 matches Hugging Face's published hash.
- Plain language: we have two separate toolboxes. One holds the newer tools needed to
  *export* the model. The other holds exactly Aditya's tool versions for *processing* it,
  so any difference later comes from the model work, not from the tools.
- Gate E0: imports PASS. Device listing PENDING (Lakshit has to configure the AI Hub token).

**2026-10-24 · Phase 0 · Gate E0 device listing · `hub.get_devices()` (qai-hub 0.56.0) · no job ID (a listing, not a job)**
- Lakshit ran `qai-hub configure` himself; the token was never shown to or stored by Claude.
- 78 devices listed. Hexagon census: v65 5, v66 8, v68 9, v69 8, v73 11, v75 6, v79 4,
  **v81 5**, v85 2. Raw listing: `~/rwkv-work/hub_outputs/devices_2026-10-24.json`.
- The 5 v81 devices, attribute strings verbatim:
  - `Samsung Galaxy S26` / `Samsung Galaxy S26+` / `Samsung Galaxy S26 Ultra` /
    `Samsung Galaxy S26 (Family)` (identical lists): `os:android, framework:tflite,
    framework:onnx, abi:aarch64-android, vendor:samsung, format:phone,
    chipset:qualcomm-snapdragon-8-elite-gen5-for-galaxy, chipset:sm8850-ad, hexagon:v81,
    soc-model:87, htp-supports-fp16:true, htp-supports-weight-sharing:true, framework:qnn`
  - `Snapdragon X2 Elite CRD`: `os:windows, format:compute, framework:onnx, vendor:qualcomm,
    abi:aarch64-windows, chipset:qualcomm-snapdragon-x2-elite, chipset:sc8480xp, hexagon:v81,
    soc-model:88, htp-supports-fp16:true, htp-supports-weight-sharing:true, framework:qnn`
- SM8845 search over device names and attributes, case-insensitive, for `8845`, `8 gen 5`,
  `gen 5`, `oneplus`, `8850`, `elite gen`: **no SM8845 / Snapdragon 8 Gen 5 / OnePlus 15R**.
  The only hits were the S26 entries, the v85 `Snapdragon 8 Elite Gen 6 QRD` (`sm8950`) and
  one labeling error on AI Hub's side: `Xiaomi Redmi Note 10 5G` tagged `vendor:oneplus`
  (`sm6150-ac`, `hexagon:v66`). That one is irrelevant here.
- Target chosen: `Samsung Galaxy S26` (Decision L4).
- **Gate E0: PASS** (imports OK + at least one v81 device).
- Plain language: the cloud has no copy of Aditya's exact phone. It does have a bigger
  sibling built on the same NPU generation (v81). Think of the same engine design in a more
  powerful car: we compare our model variants against each other in that one car, never its
  lap times against Aditya's car.
