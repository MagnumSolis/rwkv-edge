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
| 1 | Rebuild the model chain locally (export → simplify → cleanup → gate) + real frames | DONE: **Gate G1 PASS** (2026-10-24): 2,288 nodes, G1b/G1c bit-exact, G1d min cos 0.99999997, frames built |
| 2 | AI Hub FP32 baseline on a hosted v81 device (latency + device cosine) | DONE: **Gate G2 PASS** (2026-10-24): 2,462/2,462 layers on NPU, 4.76 ms (two runs within 0.3%), device cos mean 0.999995 / min 0.999981 |
| 3 | Quantize on AI Hub: w8a8 (collapse control) and w8a16 (the decisive test) | **STOPPED 2026-10-24**: Q-a quantized DLC fails HTP op validation at graph compose (converter-made `node_MatMul_2`: FLOAT_32 × UFIXED_8 input mix). Q-b not run. Waiting for Lakshit |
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

**Status: APPROVED 2026-10-24 with the changes in Decision L5 (kernel ONNX export replaced by a
torch reference `.npz`; single-file models; extended stop report). Where L5 and the text
below differ, L5 wins.**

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
- Quantized runs must NOT pass default_graph_htp_precision=FLOAT16 (unset = quantized
  execution, per the AI Hub options table). That flag is for the Phase 2 FP32 model only.
- Pass `--qairt_version 2.51` on every compile/inference job (Decision L6). Exception forced by
  the API: the ONNX→ONNX optimization compile (`--target_runtime onnx`) does not take
  `--qairt_version` (the AI Hub docs list it only for `qnn_dlc` / `precompiled_qnn_onnx`
  compiles and inference jobs), so its reported metadata is recorded instead.
- Calibration: 200 real frames, kept for comparability with Aditya. AI Hub's quantize guide
  recommends 500–1000 samples; a larger calibration set is a possible follow-up if Q-b is
  borderline.
- **Candidate follow-up "Q-c" (not run now): automated precision allocation** with AI Hub's
  `--lite_mp` quantize option (beta: "assigning a higher precision to the layers most
  sensitive to quantization"; sub-options `percentage=<n>;override_qtype=int16|fp16`, default
  `percentage=10;override_qtype=int16`). It is the automated version of Aditya's "precision
  allocation, not INT8-avoidance" thesis.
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
- **D1 must now also consider the SNPE-vs-QNN runtime explanation for the S1 dispatch
  floor.** Phase 2 measured ~1.9 µs/layer (4.76 ms / 2,462 NPU layers) on QNN DLC / S26,
  vs ~21 µs/op on SNPE / 15R (64.5 ms) for the same 2,288-node graph. That's not comparable
  by rule (different SoC and runtime), but the 13.5× gap may mean the S1 floor was largely
  an SNPE property. Separating chip from runtime needs a run on the 15R.
- **Open option (not a dependency):** Aditya runs the AI Hub FP32 DLC
  (`~/rwkv-work/hub_outputs/phase2/vrwkv_tiny_cumsum_fp32.dlc`, QAIRT 2.51) with `qnn-net-run`
  on the 15R early. Same runtime + model on his chip would isolate the chip effect. Lakshit
  decides whether to ask.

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
| QAIRT version reported by jobs | **2.51.0.260929181845** (target-model metadata `QAIRT_SDK_VERSION`; compile log runs `/qairt_sdk/default/2.51.0/…`). Pinned by L6 |

## Decisions

| # | Date | Decision | Reasoning | Outcome |
|---|---|---|---|---|
| L1 | 2026-10-24 | Redo quantization independently on AI Hub cloud devices; one OnePlus confirmation at the end | No access to Aditya's laptop/phone; a second toolchain tests the SNPE-runtime hypothesis | — |
| L2 | 2026-10-24 | Two conda envs: `rwkv-export` (torch 2.14.1 + onnxscript + onnx 1.23.2) for the export only; `rwkv` (doc 16's onnx 1.16.1 / ORT 1.19.2 / onnxsim 0.8.1 + qai-hub) for everything else. Python 3.11, numpy 1.26.4 in both | torch 2.14's dynamo exporter needs onnxscript, which needs onnx ≥1.17, so it can't share an env with onnx 1.16.1. This is the same split Aditya had (`torch` + `qnn` envs). Keeping doc 16's exact versions for onnxsim gives the best chance of reproducing the 2,288-node graph. numpy <2 because onnx 1.16.1 predates numpy-2 support | Both envs import clean, `pip check` clean |
| L3 | 2026-10-24 | Add `ml_dtypes==0.5.1` to env `rwkv` | onnxsim 0.8.1 imports `ml_dtypes` (in `onnxsim/deepseek_fp8.py`) but does not declare it, so `import onnxsim` failed with `ModuleNotFoundError: No module named 'ml_dtypes'`. Packaging bug, not a model issue | Fixed |
| L4 | 2026-10-24 | Target device for all Phase 2–5 jobs = `Samsung Galaxy S26` (the exact device name) | AI Hub lists no SM8845 / 8 Gen 5 / OnePlus device. All 5 v81 devices: `Samsung Galaxy S26`, `Samsung Galaxy S26+`, `Samsung Galaxy S26 Ultra`, `Samsung Galaxy S26 (Family)`, `Snapdragon X2 Elite CRD`. **Not the X2 Elite CRD:** a Windows laptop reference design (`os:windows`, `format:compute`, `chipset:sc8480xp`, `soc-model:88`), not a phone. **Not S26 (Family):** AI Hub may run each job on a different S26 model. The SoC is the same, but different phone bodies can sustain different clocks, which adds noise to the variant-vs-variant latency comparisons this track depends on. **Not S26+ / S26 Ultra:** same SoC, so no technical advantage. The base S26 is the closest phone class to the OnePlus 15R, and pinning one exact model is what matters. **Comparability:** the S26 reports `soc-model:87` (SM8850), while Aditya's SM8845 is socModel **97** (doc 16 §1). Same Hexagon **v81** generation, different SoC, so absolute latencies are **not comparable** (§Comparability rules); only variant-vs-variant on the S26 counts. Compiled binaries do not carry over either, so Phase 6 recompiles from ONNX for SM8845. If the S26 becomes unavailable, switch devices only together with a re-run of every baseline, and log it | — |
| L5 | 2026-10-24 | Phase 1 proposal APPROVED with changes: **(1)** no kernel ONNX export. A new `gates/make_torch_reference.py` (env `rwkv-export`, same loader as `export_onnx.py`, `--wkv kernel`) runs the 10 inputs from `ten_input_gate.make_inputs()` (imported, not duplicated) in torch and saves outputs + input names + torch version + ckpt sha256 to `~/rwkv-work/onnx/torch_kernel_ref.npz`. `ten_input_gate.py` accepts REF as `.onnx` or that `.npz`. G1d = `torch_kernel_ref.npz` vs `vrwkv_tiny_cumsum.onnx`, min cos ≥ 0.99999. Code diffs shown to Lakshit before they run. **(2)** Every exported model becomes a single file right after export (env `rwkv-export`: `onnx.save(model, path, save_as_external_data=False)`, then delete `.onnx.data`). G1b–G1c cover the re-save. If anything refuses to save as a single file: STOP. The census sha256 is taken on the single `.onnx`. **(3)** Final node count ≠ 2,288 is still a STOP, reported with the full op-type histogram at every stage (raw / sim / static_raw / final) plus the torch + exporter versions. Equivalence gates decide correctness; node count matters for latency comparisons. **(4)** If the P1.2 hand-off fails: STOP, and also report (a) the export's exact IR version + opsets and (b) what IR/opset Qualcomm AI Hub accepts (from its docs or the qai-hub package's own checks; no jobs). Moving env `rwkv` to newer onnx/ORT would be decision L6, which is Lakshit's. **(5)** `ten_input_gate.py`: also count zero-extent dims in graph inputs/outputs and initializers; print ORT's graph-optimization level | Kernel ONNX export = high OOM risk for a copy of what torch already computes. Single-file models remove the `.data` pairing hazard. The old onnx/ORT pins existed only for Aditya's local QAIRT SDK, which this track doesn't use | — |
| L6 | 2026-10-24 | Pin `--qairt_version 2.51` on **all** compile and inference jobs for Phases 2–5. Phase 2 (FP32 model only) also passes `--qnn_options default_graph_htp_precision=FLOAT16` on its profile/inference jobs | `hub.get_frameworks()` on 2026-10-24 lists QAIRT 2.45, 2.50 (`default`), 2.51 (`latest`, 2.51.0.260929181845). 2.51 is the same build Aditya used locally (2.51.0.260929), which removes the SDK version as a confounder in the SNPE-vs-QNN question. Pinning also keeps Phases 2–5 on one version when AI Hub moves `default`. FLOAT16: per the AI Hub options table, if no precision is set "the QNN HTP backend assumes that the client expects to run a quantized network"; with FLOAT16 it "will convert user provided float32 inputs to float16 and execute the graph with float16 math" (same semantics as S1, doc 16 bug 10). (The env-upgrade decision earlier reserved as "L6" never became necessary) | — |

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

**2026-10-24 · Phase 1 · P1.1–P1.3 + P1.5 executed per L5; P1.4 waiting for Lakshit's review of the gate-script diffs**
- Decision L5 recorded before anything ran. New scripts written but NOT yet run:
  `1_mlee_quantization/gates/ten_input_gate.py` (approved P1.7 version + L5 changes: `.npz` REF,
  wider zero-extent count, ORT opt level printed) and `gates/make_torch_reference.py`. Only
  `py_compile` was run on them.
- **P1.1 export (env `rwkv-export`, torch 2.14.1+cpu, dynamo exporter, onnxscript 0.7.2):**
  `export_onnx.py --wkv cumsum` → exit 0. **G1a PASS:** `[verify] shape=(1, 192, 14, 14)
  cosine=1.000000 max_abs_err=3.576279e-05`. Peak RSS 625 MB, wall 31 s.
  - Expected warning, not a failure: torch emits opset 18 and then tries to down-convert to
    the requested 17. That fails with `RuntimeError: … adapter_lookup: Assertion false failed:
    No Adapter To Version $17 for Pad`, and torch says "The model was not modified", so the
    model stays at opset 18. Same behavior as the `export_onnx.py` docstring describes.
  - Producer side: `ir_version=10`, opsets `[('ai.onnx', 18)]`, functions 0,
    producer `pytorch 2.14.1+cpu`, 2,432 nodes, 359 of 386 initializers external
    (`.onnx` 3,241,076 B + `.onnx.data` 29,978,880 B).
  - Kernel ONNX export dropped (L5).
- **Single-file re-save (L5):** `onnx.save(m, p, save_as_external_data=False)` → 33,192,920 B,
  0 external initializers left (peak RSS 150 MB, 0.2 s). The `.onnx.data` file was deleted.
- **P1.2 hand-off check (env `rwkv`: onnx 1.16.1, IR_VERSION 10, max opset 21; ORT 1.19.2), run
  after the `.data` deletion: PASS.** ir_version 10 ≤ 10, opset 18 ≤ 21, no custom domains,
  `check_model` OK, the ORT session ran → (1, 192, 14, 14), finite. Peak RSS 186 MB, 0.5 s.
  The feared IR-14 problem did not happen: the dynamo exporter writes IR 10 for opset 18.
- **P1.3 simplify + cleanup (env `rwkv`):** node census per stage

  | Stage | File | Nodes | Size (B) | Peak RSS / wall |
  |---|---|---|---|---|
  | raw (single file) | `vrwkv_tiny_cumsum_raw.onnx` | 2,432 | 33,192,920 | (export) |
  | onnxsim | `vrwkv_tiny_cumsum_sim.onnx` | 2,168 | 25,034,702 | 404 MB / 1.6 s |
  | rewrite_static_qshift | `vrwkv_tiny_cumsum_static_raw.onnx` | 2,408 | 25,074,751 | 204 MB / 0.3 s |
  | onnxsim #2 = **final** | `vrwkv_tiny_cumsum.onnx` | **2,288** | 24,981,043 | 345 MB / 1.2 s |

  **Final node count = 2,288, matching Aditya exactly.** The rewrite reported `rewrote 216
  ScatterND -> Slice+Concat` (24 empty → Identity, 192 contiguous → Slice+Concat; the
  Identities disappear in onnxsim #2). Final graph: ScatterND 0, Transpose 410 (doc 10 also
  says 410). Full histograms (`~/rwkv-work/logs/p1_stage_census.log`):
  - raw: Transpose 554, Slice 372, Mul 252, Add 229, ScatterND 216, Sub 180, Reshape 86,
    MatMul 84, Concat 84, Exp 84, ReduceMax 48, CumSum 48, ReduceSum 36, LayerNormalization 26,
    Identity 24, Sigmoid 24, Pad 24, Max 24, Div 12, Relu 12, Pow 12, Conv 1
  - sim: Transpose 434, Slice 252, Mul 252, Add 229, ScatterND 216, Sub 180, Reshape 86,
    MatMul 84, Concat 84, Exp 84, ReduceMax 48, CumSum 48, ReduceSum 36, LayerNormalization 26,
    Sigmoid 24, Pad 24, Max 24, Div 12, Relu 12, Pow 12, Conv 1
  - static_raw: Slice 492, Transpose 434, Concat 276, Mul 252, Add 229, Sub 180, Reshape 86,
    MatMul 84, Exp 84, ReduceMax 48, CumSum 48, ReduceSum 36, LayerNormalization 26,
    Identity 24, Sigmoid 24, Pad 24, Max 24, Div 12, Relu 12, Pow 12, Conv 1
  - final: Slice 420, Transpose 410, Concat 276, Mul 252, Add 229, Sub 180, Reshape 86,
    MatMul 84, Exp 84, ReduceMax 48, CumSum 48, ReduceSum 36, LayerNormalization 26,
    Sigmoid 24, Pad 24, Max 24, Div 12, Relu 12, Pow 12, Conv 1
- **P1.5 real frames (env `rwkv`):** calibration 200 frames (stride 250; 181 classes; offsets
  0..49,750; peak RSS 53 MB, 246 s) and held-out benchmark 50 frames (offset 125, stride
  1000; 48 classes; offsets 125..49,125; 16 s). All files 602,112 B, NCHW float32 (1,3,224,224).
  Offset overlap = ∅, no benchmark offset is a multiple of 250, and both manifests carry
  `ImageNet Terms of Access (non-commercial research use)`. Class counts match doc 10 (181 / 48).
  Run before P1.4 because it doesn't depend on the gate scripts.
- **P1.4 (G1b / G1c / G1d) NOT RUN:** waiting for Lakshit to approve the two script diffs (L5).
- Plain language: the recipe reproduced Aditya's model graph exactly (2,288 steps, the same
  2,288 he had) on a different machine with newer tools, and both data sets are ready. What's
  left is the "same answers?" checks, which need the two new checking scripts you asked to
  see first.

**2026-10-24 · Phase 1 · P1.4 gates + P1.6 → Gate G1 PASS**
- Lakshit approved the script diffs with two fixes, both applied before anything ran:
  (1) when REF is an `.npz`, `ten_input_gate.py` compares output **shapes only** and prints
  both output names. `.onnx` vs `.onnx` keeps the full (name, shape) check.
  (2) `make_torch_reference.py` calls `model.eval()` right after `load_vrwkv()` and asserts
  that no module is in training mode. **`load_vrwkv()` already sets eval mode**
  (`export_onnx.py:181`, `model.eval()` before returning), so the new call is an explicit
  second safeguard. The assert passed.
- **Torch reference** (env `rwkv-export`, torch 2.14.1+cpu, `--wkv kernel`): all 10 outputs
  (1,192,14,14) and finite → `torch_kernel_ref.npz`. Peak RSS 317 MB, wall 3.0 s.
- **Gates** (env `rwkv`: onnx 1.16.1, ORT 1.19.2, `ORT_ENABLE_ALL`, seed 123; logs + JSON at
  `~/rwkv-work/logs/p1_gate_G1{b,c,d}.{log,json}`):

  | Gate | REF → CAND | min cos | mean cos | max abs diff | Result | Peak RSS / wall |
  |---|---|---|---|---|---|---|
  | G1b onnxsim | raw (2,432) → sim (2,168) | 1.00000000 | 1.00000000 | **0.0** (bit-exact) | PASS | 229 MB / 1.3 s |
  | G1c cleanup | sim (2,168) → final (2,288) | 1.00000000 | 1.00000000 | **0.0** (bit-exact) | PASS | 196 MB / 1.0 s |
  | G1d Tier-1 | torch kernel → final cumsum ONNX | **0.99999997** | 0.99999999 | 5.041e-3 | PASS | 187 MB / 0.6 s |

  G1d per input (two formulations, not a bit-exact rewrite; Aditya: min 0.99999988, max abs 7.4e-3):

  | Input | cosine | max abs diff |
  |---|---|---|
  | gaussian | 0.99999999 | 3.052e-03 |
  | uniform | 0.99999997 | 4.355e-03 |
  | wide_gaussian | 1.00000000 | 1.153e-03 |
  | narrow_gaussian | 0.99999999 | 2.600e-03 |
  | half_normal | 0.99999998 | 5.041e-03 |
  | u01 | 0.99999998 | 2.759e-03 |
  | constant | 0.99999999 | 9.246e-04 |
  | half_plane | 0.99999999 | 1.562e-03 |
  | gradient_ramp | 0.99999999 | 1.839e-03 |
  | mixture | 0.99999998 | 2.577e-03 |

- **Zero-extent census:** raw and sim have 49, final has **0**. The 49 = 24 Slice outputs
  `[1,0,14,14]` + 24 Transpose outputs `[0,1,14,14]` (the 48 empty Q-shift rolls behind doc
  16 bug 2, the same count as doc 10) + 1 empty initializer `val_353` `[0,1]` (the shared
  empty ScatterND index, visible now that L5 widened the census to initializers). The DLC
  reader bug's trigger is gone from the final model.
- **Artifacts (sha256, all single-file):** `vrwkv_tiny_cumsum_raw.onnx` d9bf47cf77ca7fca… ·
  `vrwkv_tiny_cumsum_sim.onnx` 9e128362f7871ba5… · `vrwkv_tiny_cumsum_static_raw.onnx`
  6c23d31b608d955b… · **`vrwkv_tiny_cumsum.onnx` be5a640479e46b155c5617aeca803b30674933ae02a94cc80e6a46e22603dc26**
  (24,981,043 B; the Phase 2 input) · `torch_kernel_ref.npz` 5e1d6c2db2ee85c5… · frame manifests:
  calib e6d8ae0f45c06336…, bench 6cec4e74dca65b22….
- **Gate G1: PASS** (G1a export cosine 1.000000 · hand-off OK · G1b/G1c bit-exact · G1d ≥ 0.99999
  on all 10 inputs · 2,288 nodes · frame sets built with manifests).
- Plain language: three checks, three answers. Simplifying and cleaning the graph changed
  nothing at all, down to the last bit, like re-typing a recipe without changing a
  measurement. The fast "prefix-sum" version agrees with the original slow step-by-step
  version to 7–8 decimal places on every test picture; it's the same dish cooked a quicker
  way. Next is Phase 2: run this exact file on the cloud S26.

**2026-10-24 · Phase 2 · AI Hub FP32 baseline → Gate G2 PASS**
- Script: `2_qnn_hardware_deployment/aihub/run_fp32_baseline.py` (approved with L6 + Lakshit's
  fixes 3–5: latency breakdown, non-NPU layer list, tolerant float32 check). Run in env
  `rwkv` (qai-hub 0.56.0). Total wall 9 min 54 s. Outputs in `~/rwkv-work/hub_outputs/phase2/`
  (`summary.json`, `profile_{1,2}.json`, `device_outputs.npz`, `ort_fp32_outputs.npz`, the
  compiled `.dlc`, and per-job logs).
- Device `Samsung Galaxy S26`. The runtime log confirms: `Detected Qualcomm SOC=SM8850. SOC
  Model=87, Hexagon arch=81, supports QNN=true, unsigned PDs=true, fp16=true`.
  QAIRT **2.51.0.260929181845**.
  Model `vrwkv_tiny_cumsum.onnx` sha256 be5a6404…dc26 → AI Hub model `mnjxpe0dx`.
- Options: compile `--target_runtime qnn_dlc --qairt_version 2.51`; profile/inference
  `--qnn_options default_graph_htp_precision=FLOAT16 --qairt_version 2.51`. FP16 execution is
  confirmed by HTP fp16 kernels in the prepare log (`q::fp16AddConcatReplace`,
  `q::layernorm_fp16_normvals_placeholder`).

  | Step | AI Hub job | Result |
  |---|---|---|
  | Compile | [jp2d0zq65](https://workbench.aihub.qualcomm.com/jobs/jp2d0zq65/) | SUCCESS → target model `mq24jwy90` (DLC 28.2 MB, graph `graph_exu4cf2c`) |
  | Profile #1 (real frame 0, 100 iterations) | [jp8r0klqg](https://workbench.aihub.qualcomm.com/jobs/jp8r0klqg/) | SUCCESS |
  | Profile #2 (same) | [j56me0knp](https://workbench.aihub.qualcomm.com/jobs/j56me0knp/) | SUCCESS |
  | Inference, 50 held-out frames | [jp37vrymg](https://workbench.aihub.qualcomm.com/jobs/jp37vrymg/) | SUCCESS |

- **Layout check (doc 16 bug 4): PASS.** ONNX `input [1,3,224,224]` → `features [1,192,14,14]`;
  DLC `input [1,3,224,224] float32` → `output_0 [1,192,14,14] float32`. Same shapes, order and
  dtypes, no transpose. AI Hub renamed the output to `output_0`, which is expected.
- **Latency (ms; AI Hub `estimated_inference_time` + our stats over `all_inference_times`):**

  | Run | estimated | mean | min | median | p90 | max | iterations | inference peak memory | first load |
  |---|---|---|---|---|---|---|---|---|---|
  | #1 | **4.763** | 4.796 | 4.763 | 4.784 | 4.805 | 5.581 | 100 | 16 KB – 234 MB (range); estimated 198 MB | 4,369 ms |
  | #2 | **4.751** | 4.795 | 4.751 | 4.780 | 4.816 | 5.624 | 100 | 12 KB – 234 MB (range) | — |

  Repeatability gap 0.3% (limit 10%): PASS.
- **Compute units: NPU 2,462 / 2,462 in both runs; GPU 0, CPU 0; no non-NPU layers.**
- **Accuracy (50 held-out real frames, device vs local ORT 1.19.2 FP32): mean cos 0.999995,
  min 0.999981 (frame_023), max 0.999998; all outputs finite.** Max abs diff 0.145 (frame_000,
  where max|y| = 12.5, i.e. ~1.2% of peak); mean |diff| 4.7e-3. That is normal fp16 rounding.
  For reference, Aditya's FP32 on SNPE: 0.999995 / min 0.99998.
- **Gate G2: PASS** (compiles · 100% NPU · mean cos ≥ 0.99 · all finite).
- **Latency breakdown (for Phase 5).** AI Hub reports `execution_time = 0` for every layer of
  this QNN DLC profile; only `execution_cycles` is filled (1,587 of 2,462 layers non-zero,
  ~5.94e7 cycles in total). The layer `type` field is generic (`node` for 2,263 layers), so the
  op is parsed from the layer name. My first `latency_breakdown()` grouped by time and `type`
  and so came out empty. It was fixed (cycles fallback + op from name) and re-run offline with
  `--reanalyze` on the saved profiles, with no new jobs (pre-fix summary kept as
  `summary.orig.json`). **Cycle shares are indicative only**: 5.94e7 cycles in 4.76 ms cannot
  be one serial clock, so cycles overlap across HW threads and don't add up to wall time.
  Profile #1, share of cycles by op:
  mul 25.3% (264) · **sigmoid 20.4% (24 layers, ~0.5 M cycles each; the top 15 slowest
  layers are all sigmoids)** · matmul 10.5% (24) · sub 10.0% (168) · add 7.2% (217) ·
  exp 6.7% (84) · transpose 5.1% (312) · scatternd_concat 2.5% (192) · layer_norm 2.0% (26) ·
  slice 2.0% (180) · div 2.0% (12) · linear 1.6% (84). Profile #2 matches within 0.1 pt.
  The Q-shift data movement (transpose + scatternd_concat + slice) is ~9.6% of cycles.
- **Surprising, flagged for Lakshit (no interpretation yet):** 4.76 ms for 2,462 NPU layers is
  ~1.9 µs per layer on average. S1 measured ~21 µs/op on the OnePlus 15R via SNPE (64.5 ms for
  the same 2,288-node graph). Per the comparability rules these absolute numbers are **not
  comparable**: different SoC (SM8850 vs SM8845) and different runtime (QNN DLC vs SNPE).
  But a 13.5× gap is far larger than the SoC difference alone would suggest. It raises the
  possibility that S1's "dispatch floor" was largely an SNPE-runtime property. Only the Phase
  6 run on the 15R can separate device from runtime. This matters for Phase 4 (D1) and Phase 5
  (fusion priorities): on this runtime the Q-shift chains are a small share of cycles, while
  the 24 sigmoids are the single biggest item.
- Other notes: the runtime logs carry repeated `fastrpc … Error: 0x14: … domains request failed`
  lines, but every job succeeded and the outputs are correct. These look like domain-discovery
  messages logged at debug/info level; not investigated. First load is 4.4 s (on-device HTP
  graph preparation of the DLC); a context binary would avoid that for deployment.
- Plain language: the cloud phone runs the full-precision model entirely on its AI chip in
  under 5 ms per frame, gives the same answers as the laptop to 5–6 decimal places on all 50
  real pictures, and gave the same time twice. That's our yardstick for Phase 3. The
  surprise is the speed. Imagine a kitchen where each order took 21 µs of paperwork; here it
  takes ~2 µs. We can't yet tell whether that's the kitchen (the phone) or the paperwork
  system (SNPE vs QNN), and that is exactly the question this track was set up to answer.

**2026-10-24 · Phase 3 · refactor proof + Q-a (w8a8) → STOP at the first device job**
- **Refactor** (approved): shared Phase 2 logic moved into
  `2_qnn_hardware_deployment/aihub/hub_common.py`; `run_fp32_baseline.py` slimmed; new
  `run_quantized.py`. Proof: all 12 moved definitions are AST-identical to commit 51b1f27, and
  `run_fp32_baseline.py --reanalyze` on Phase 2 gives a `summary.json` identical in every key
  except the `breakdown_reanalyzed` timestamp. **Refactor proof PASS.**
- **Q-a run** (`run_quantized.py --act int8`, env `rwkv`, qai-hub 0.56.0; wall 62 min;
  outputs `~/rwkv-work/hub_outputs/phase3/qa_w8a8/`):

  | Step | AI Hub job | Options | Result |
  |---|---|---|---|
  | ONNX→ONNX optimization | [j57n019vp](https://workbench.aihub.qualcomm.com/jobs/j57n019vp/) | `--target_runtime onnx --output_names features` | SUCCESS (no QAIRT in its metadata) |
  | Quantize (200 real calib frames) | [j5mkq18dp](https://workbench.aihub.qualcomm.com/jobs/j5mkq18dp/) | weights INT8, activations INT8, `--range_scheme mse_minimizer` | SUCCESS |
  | QDQ → qnn_dlc | [jp2d0qer5](https://workbench.aihub.qualcomm.com/jobs/jp2d0qer5/) | `--target_runtime qnn_dlc --qairt_version 2.51` | SUCCESS: target `mmx7pl56r`, QAIRT 2.51.0.260929181845, DLC 10,356,264 B (35.0% of FP32's 29,555,352 B) |
  | Profile #1 | [jp2d0qoq5](https://workbench.aihub.qualcomm.com/jobs/jp2d0qoq5/) | `--qairt_version 2.51` (no FLOAT16) | **FAILED** |

- **Optimized-ONNX gate: PASS.** 2,216 nodes (vs 2,288), IR 10, opset 21; min cos 1.00000000,
  max abs diff 2.44e-5 on the 10 inputs (`gate_opt.log`). AI Hub's pass removed 96 Transposes
  and 48 Slices and added 72 Reshapes (plus Split).
- **QDQ census:** IR 10 / opset 21, 7,549 nodes, QuantizeLinear 2,653, DequantizeLinear 2,680.
  Activation quantizers: uint8 2,241 (all 8-bit, as requested). Weight quantizers: **uint8 327,
  int8 85**. AI Hub's "INT8 weights" uses mostly *unsigned* 8-bit zero points. Recorded only.
- **Host simulation: not available.** ORT 1.19.2 has no kernel for opset-21 QLinearMatMul:
  `NOT_IMPLEMENTED : Failed to find kernel for QLinearMatMul(21) (node:'node_linear' …)`.
  Diagnostic only (doc 16 bug 9); running it would need a newer onnxruntime (Lakshit's call).
- **The failure, verbatim** (job message: `Failed to profile the model: Failed to call
  QnnModel_composeGraphsFromDlc: MODEL_GRAPH_ERROR.`). From the device runtime log
  (`logs/profile1_jp2d0qoq5/jp2d0qoq5_runtime.log`, lines 140–268):
  ```
  QnnDsp <E> Unsupported input/output datatypes requested for the HTP Op 'MatMul' in the node 'node_MatMul_2'. There is a mismatch for the combination of inputs and outputs.
  QnnDsp <E> Requested I/O datatype set:
     in[0]:QNN_DATATYPE_FLOAT_32
     in[1]:QNN_DATATYPE_UFIXED_POINT_8
     in[2]: (optional)
     out[0]:QNN_DATATYPE_UFIXED_POINT_8
  QnnDsp <E> Supported I/O datatype sets for the configuration: BF16 | FP16 | INT16 | INT8 (e.g. in[0..1]:UFIXED_POINT_8 -> out:UFIXED_POINT_8)
  QnnDsp <E> QnnBackend_validateOpConfig failed 3110
  QnnDsp <E> Failed to validate op node_MatMul_2 with error 0xc26
  Exception encountered: Validate OpConfig failed: QNN_OP_PACKAGE_ERROR_VALIDATION_FAILURE: Op configuration failed validation
  Failed to successfully compose graph
  Graph composer failed, no graphs were created
  ```
  (`QnnDsp <E> unexpected GraphHtpSettings option 66` also appears, but it is in Phase 2's
  successful logs too, so it is benign.)
- **What is known (facts, not yet a conclusion):**
  - This is **not** S1's bug 1 (a runtime cDSP crash on every quantized graph, even a 1-op
    MatMul). Here the HTP **op validator** rejects one specific node at graph compose, before
    anything executes, because one input is FLOAT_32 while the other input and the output are
    UFIXED_POINT_8.
  - `node_MatMul_2` **does not exist in the QDQ ONNX**. All 84 ONNX MatMuls are `node_linear_*`,
    and every one of their inputs comes from a DequantizeLinear (0 float inputs). So the QNN
    converter (qnn_dlc compile) **created** this MatMul.
  - Phase 2's FP32 DLC shows the same thing: the 48 ONNX CumSums appear as **24 `node_cumsum_*` +
    24 `node_MatMul_*` layers**, so the converter lowers half of the CumSums to MatMul.
    `node_MatMul_2` sits at `node_exp → node_cat_1 → node_mul_9 → node_MatMul_2 → node_sub_4 →
    node_sum_1`, i.e. inside the first block's chunked-cumsum WKV.
  - **Hypothesis (unproven):** for half of the CumSums the converter emits a MatMul against a
    constant (e.g. a triangular mask) that it creates itself. That constant never passed
    through AI Hub's quantizer, so it stays FLOAT_32 in an otherwise 8-bit graph, and HTP has no
    mixed float×int8 MatMul. Q-b (int16) would likely fail the same way (FLOAT_32 × UFIXED_16).
- **Bit-width evidence:** not collected, because the run stopped before `bitwidth_evidence()`.
  The compile log and the target metadata (`QNN_SDK_VARIANT`, `QAIRT_SDK_VERSION`,
  `QNN_MODEL_GRAPH_NAMES`) report no bit-widths. The runtime log above is the only evidence:
  this node's activation was UFIXED_POINT_8.
- **STOP** per rule 2. Q-b was not run. No differential control was run (needs Lakshit's OK).
- Plain language: the cloud happily converted and shrank the model to 35% of its size, but
  the phone's AI chip refused to load it. At one step, the converter wired an 8-bit number
  into a multiplication alongside a full-precision one it made up itself, and the chip only
  multiplies numbers of matching kinds. Think of a recipe where one ingredient is listed in
  grams and the other in cups. The model itself is fine (it passed every check); the problem
  is a mismatch the converter introduced when translating it.
