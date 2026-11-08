# 16. Teammate Handoff \u2014 Full Context for a New Agent (Claude Code or otherwise)

**Audience:** a developer + AI-coding-agent pair joining this project with
ZERO prior context. This doc is self-contained; everything referenced is
in this repo. Read it fully before touching anything.

**Status at handoff (2026-10-23):** Semester-1 engineering COMPLETE and
measured on real hardware. No blocking bugs remain from S1; the open work
is the Semester-2 roadmap (\u00a76). If you are looking for "bugs to fix," the
closest things are the known toolchain issues in \u00a75 \u2014 all have documented
workarounds; none block progress.

---

## 1. What this project is (the one-paragraph version)

Real-time AI-video/deepfake detection running entirely on a smartphone
NPU \u2014 no cloud. Three heads: (1) **Vision-RWKV** sensor backbone
(linear-complexity O(N) vision model, the part that's DONE), (2) **HOFAR**
kinematic-anomaly head (physics of motion; Semester 2), (3) **rPPG**
pulse-physiology head (heartbeat signal in face skin; Semester 2).
Ensemble verdict from all three. Team: Aditya Pradhan & Lakshit Tanwar,
supervisor Prof. Ritesh Vyas (BITS Pilani), MLEE course.

**Hardware target:** OnePlus 15R, Snapdragon 8 Gen 5, SoC SM8845,
Hexagon NPU architecture **v81**, QNN socModel 97, 8 MB VTCM.

**Semester-1 deliverable targets and measured outcomes:**

| Gate | Target | Measured result | Status |
|---|---|---|---|
| Quantized accuracy | cosine \u2265 0.98 on-device | **0.9968** (min 0.9865) | **PASS** |
| Memory | ~75% reduction | **\u221285%** (7.78 MB vs 52.4 MB) | **EXCEEDED** |
| Latency | 16\u201325 ms/frame | **64.5 ms** FP32 (8.1\u00d7 improved) | **OPEN \u2014 S2 work** |
| Runs on NPU | real silicon, headless adb | all variants, 50-frame runs | **ACHIEVED** |

---

## 2. The repo

- GitHub: `MagnumSolis/rwkv-edge`, branch **`vibe/vrwkv-onnx-export-fe1cca`**
  (PR #3). **Private** \u2014 provisional patents planned winter 2026\u201327. Do not
  make public, do not post recipe claims externally.
- **AGENTS.md** (root) \u2014 the operating manual: project facts, the golden
  toolchain commands, the pitfall catalog. Read it before any build.
- **Never commit:** `qairt/`, `*.zip`, `*.dlc`, `*_htp.bin*`, `*.raw`,
  `*.onnx` (with weights). Gitignored by policy. Docs + source only.
- Layout: `1_mlee_quantization/` (export + PTQ code), `2_qnn_hardware_
  deployment/` (raw tensors, compile/deploy, real-frame builder),
  `3_sop_physics_engine/` (HOFAR \u2014 to be built), `hello/` (the proven
  sandbox), `docs/` (the knowledge base \u2014 see \u00a73).

---

## 3. The docs (read in this order)

| Doc | What |
|---|---|
| 12 | Project explainer from scratch \u2014 read FIRST if new to the project |
| 14 | Semester-1 final results report \u2014 the measured numbers + findings |
| 10 | Live results log \u2014 every command, verbatim error, and decision, ~1,800 lines |
| 13 | Decision index \u2014 all 7 review decisions incl. the retraction; the governance record |
| 11 | Original execution brief (phases Q1\u2013Q7; superseded but historical) |
| 15 | S2 roadmap & session handoff \u2014 the plan going forward |
| 1\u20139 | Theory: RWKV math (2,3), export (4), PTQ theory (5), QNN toolchain (6), benchmarking (7), ORT collapse (8), laptop runbook (9, has corrigendum) |

**Rule that made this project work:** the docs are the single source of
truth. Every result appends to doc 10; every review decision records in
doc 13; nothing lives only in a chat session.

---

## 4. Environment & where things physically live

Two machines matter:

1. **The laptop "wheel-of-fortune"** (Ubuntu 24.04, Aditya's) \u2014 the ONLY
   machine with the heavy toolchain:
   - QAIRT SDK v2.51 at `~/qnn/qairt/2.51.0.260929`
     (`QAIRT_SDK_ROOT=SNPE_ROOT=QNN_SDK_ROOT`)
   - conda env `qnn` (onnx 1.16.1, onnxruntime 1.19.2, onnxsim 0.8.1)
   - OnePlus 15R via adb, USB debugging, deploy dir
     `/data/local/tmp/qnn`
   - **Model artifacts in `~/qnn/`** (gitignored, so they exist only
     here): `vrwkv_tiny_cumsum.onnx` lineage (export \u2192 onnxsim \u2192 ScatterND
     cleanup chain), the DLCs (FP32 / naive-INT8 / mixed-INT16), the
     real-frame sets (`~/qnn/real_calib_nhwc/`, `~/qnn/real_bench_nhwc/`
     \u2014 NHWC byte order required by the cumsum DLC!), gate scripts
     (`~/qnn/gate/`), diag logs.
2. **Any other machine** \u2014 can plan/review/write docs/code, but CANNOT
   run SDK tools or the device. If you're the new teammate without
   laptop access: do code/doc work in the repo; ask Aditya to execute
   device runs (or set up your own SDK install \u2014 SDK comes from
   Qualcomm's developer portal; the on-device runtime stack is pushed
   from `$QAIRT_SDK_ROOT/lib/aarch64-android/`).

**Environment gotchas (all bitten us):**
- SDK tools need `PYTHONPATH=$QAIRT_SDK_ROOT/lib/python:$PYTHONPATH` and
  the SDK bin dir on PATH, in EVERY shell.
- VSCode's terminal can shadow adb with a broken libstdc++ \u2014 fix:
  `LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu adb ...`
- `snpe-net-run` host runs need
  `LD_LIBRARY_PATH=$SNPE_ROOT/lib/x86_64-linux-clang:$SNPE_ROOT/lib/x86_64-linux-clang/dsp/lib`

---

## 5. Known toolchain bugs & findings (QAIRT 2.51 / HTP v81) \u2014 your "bug list"

All of these were root-caused during S1. Each has a proven workaround.
**Do not re-debug these from scratch \u2014 read doc 10 first.**

1. **The QNN context-binary runtime crashes on ANY quantized graph**
   (even a 1-MatMul synthetic: cDSP qurt_exit crash). The SNPE DSP
   runtime (`snpe-net-run --use_dsp` on-device) executes the same DLCs
   correctly. **Workaround = always use the SNPE route for device runs.**
   The minimal repro pair ("matq18") is assembled for Qualcomm support;
   unposted, pending team review.
2. **Zero-extent tensors break the DLC deserializer** (every SDK reader
   fails on a converter-produced DLC). Fixed by removing no-op
   ScatterNDs (bit-exact). If a new graph emits zero-dim tensors,
   expect this.
3. **HTP fp16 `exp(\u2212inf)` returns e\u207b\u00b9, not 0.** Never feed \u22121e38
   sentinels into exp on this target. Use a finite pad (\u221230) whose exp
   underflows to 0. Already fixed in the cumsum kernel.
4. **The converter silently transposes CumSum-graph I/O** \u2014 check DLC
   input dims against ONNX after every new conversion; the cumsum DLC
   takes raw **NHWC** input files (unlike the older CHW models).
5. **FP16 quantization is unbuildable in this SDK** (5 documented
   finalizer failure modes); **no 16-bit SNPE-HTP runtime flavor exists**
   (`--use_dsp` = `dsp_fixed8_tf`, the only one). Mixed precision =
   INT16 activations/INT8 weights via converter-embedded overrides
   JSON \u2192 qairt-quantizer. 16-bit runtime support = check a newer QAIRT
   (S2 item).
6. **Broken tools in 2.51:** `snpe-dlc-info` crashes (works again on
   valid DLCs), the `snpe-dlc-quantize` bash wrapper is broken \u2014 use
   `qairt-quantizer` / `snpe-dlc-quant` directly.
7. **"Cache binary copied" lines print even after FAILED compiles** \u2014
   always grep for ERROR lines; verify the output file exists.
8. **The compile onion (FP32 route):** float-mode HTP supports no
   Where/Select, no ScatterNd, and Gather with scalar indices only.
   Moot on the SNPE route (FP32 runs fine there) \u2014 but relevant if you
   ever go back to QNN-context FP32 compiles.
9. **Host-CPU runs of quantized DLCs execute DEQUANTIZED FLOATS** \u2014
   they cannot validate quantized accuracy. The device is the only
   truth. (This produced a false 0.994 early in the project.)
10. **HTP executes float32 graphs with fp16 math** \u2014 any new graph must
    keep every materialized tensor within fp16 range (\u00b164K) or it
    NaNs on device (fine on host). The cumsum kernel is
    fp16-safe-by-construction (chunk-16 renormalization); preserve
    that property in any kernel change.

---

## 6. What to do next (the Semester-2 plan, priority order)

Full detail in doc 15 \u00a74; summary:

**Phase 1 \u2014 real-time loop:**
1. **Q-shift fusion into the cumsum scan** \u2014 the shift is a static
   permutation; gather-before-sum removes ~900 Slice/Transpose ops.
   Expected 2\u20133\u00d7 \u2192 ~25\u201330 ms. Export-side Python, bit-exact gate
   (the 10-input cosine script in `~/qnn/gate/`, \u22650.99999 vs current
   model), all-readers check, device cosine + latency.
2. **Chunk-size tuning** (16 \u2192 49/98). Re-gate each.
3. **HOFAR head** (also the SOP deliverable): trajectory physics on the
   NPU feature stream (1\u00d7192\u00d714\u00d714/frame), CPU-side, pipelined under
   the NPU frame time.
4. **rPPG head**: UBFC-rPPG pulse (MAE vs oximeter), inter-patch
   coherence features \u2192 SVM/logistic, GroupKFold. Ensemble-only.
5. **Fusion classifier** + (recommended) **cascade front-door** (tiny conv
   screener ~1\u20133 ms gating which frames get deep analysis).

**Phase 2 \u2014 make it a detector (the product's critical path):**
6. Deepfake corpora (FaceForensics++, Celeb-DF, DFDC) \u2192 train/eval the
   heads. Until this exists there is no detector, only a fast feature
   extractor. Cross-dataset generalization is the metric.
7. **Backbone bake-off**: same detection head on VRWKV vs conv features
   \u2014 converts the architecture debate (doc 15 \u00a75) into data.

**Phase 3 \u2014 SDK packaging:** Android lib wrapping the SNPE runtime +
model bundle + camera API. Tier-3 fused-WKV custom HTP op only if
Phase-1 fusion isn't enough.

**Latency philosophy (measured, do not relearn the hard way):** the
graph is dispatch-bound (op count \u00d7 ~21\u201328 \u00b5s floor). Precision
buys \u226412%; op-count/fusion buys multiples. After fusion makes the graph
compute-bound, quantization's speed payoff activates (4\u00d7 compute,
half the memory traffic). Fusion FIRST, then quantization pays.

---

## 7. The working protocol (how this project stays sane)

1. **Gates before progress.** Every graph change: bit-exact cosine
   (\u22650.99999, 10-input script, onnxruntime) + all DLC readers +
   op-count census recorded in doc 10. This caught two of our own bugs.
2. **STOP-and-report at failures.** The executing agent captures the
   verbatim error and stops for review; no autonomous exploring past a
   20-minute block; no silent model modification. Every graph surgery
   is spec'd + approved + gated first (see doc 13 for the 7 precedents).
3. **Differential controls** (same graph, different dtype) before any
   "op X is unsupported" claim \u2014 this discipline caught our one big
   wrong conclusion (the ScatterNd retraction, doc 13).
4. **Device is the only truth** for quantized accuracy.
5. **Doc as you go:** results \u2192 doc 10; decisions \u2192 doc 13; status \u2192
   docs/README.md. Commit docs+source only; push to the PR branch.
6. **Cost discipline:** run the cheap decisive experiment first
   (1-op synthetics, flavor enumerations) before expensive rewrites.

---

## 8. Quick-start task for a new agent (first session)

1. Read AGENTS.md, this doc, docs 14, 10 (\u00a7Seventh decision + final
   tables), 13, 15.
2. Reproduce the environment sanity (doc 11 \u00a7Environment / doc 9):
   SDK present, conda env, `adb devices` shows the phone.
3. Smoke-test the current state: convert is unnecessary \u2014 the existing
   `~/qnn` DLCs; run hello + the FP32 cumsum DLC on-device (SNPE route,
   NHWC inputs, high-performance profile) and confirm ~64.5 ms +
   cosine ~0.9999. This validates the whole handoff.
4. Then start Phase-1 item 1 (Q-shift fusion spec) per doc 15.

---

*Compiled 2026-10-23 by the S1 review session. Questions on any number:
doc 10 has the verbatim evidence; doc 13 has the reasoning chain.*
