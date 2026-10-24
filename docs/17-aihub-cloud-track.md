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
| 0 | Environment: WSL2 + Claude Code + conda env + AI Hub token | TODO |
| 1 | Rebuild the model chain locally (export → simplify → cleanup → gate) + real frames | TODO |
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
| Windows / WSL distro | |
| Python | |
| torch / onnx / onnxruntime / onnxsim | |
| qai-hub | |
| AI Hub device used | |
| Its Hexagon version / chipset | |
| QAIRT version reported by jobs | |

## Decisions

| # | Date | Decision | Reasoning | Outcome |
|---|---|---|---|---|
| L1 | 2026-10-24 | Redo quantization independently on AI Hub cloud devices; one OnePlus confirmation at the end | No access to Aditya's laptop/phone; a second toolchain tests the SNPE-runtime hypothesis | — |

## Live log (append-only; newest at bottom)

Format per entry: date · phase · what was run (command / job options) · AI Hub job ID +
URL · device · QAIRT · result (numbers) · verbatim error if any · plain-language meaning.
