# The AI Video Detection System for Edge Devices — Engineering Documentation

This folder is the self-contained knowledge base for the project: every
concept, equation, and engineering decision, written so the whole system can
be understood and rebuilt from scratch. Read in order.

| # | Doc | What you will understand |
|---|-----|--------------------------|
| 1 | [System Overview](01-system-overview.md) | The product vision, the two-model architecture (Vision-RWKV sensor + HOFAR physics engine), and how the semester roadmap maps to the repo |
| 2 | [Vision-RWKV Theory](02-vision-rwkv-theory.md) | Why attention is O(N²), how the WKV recurrence makes it O(N), Bi-WKV for images, Q-Shift, and the full block math |
| 3 | [The Bi-WKV Kernel, Decoded](03-biwkv-kernel-decoded.md) | Line-by-line semantics of the CUDA chunked parallel scan and its exact pure-torch transcription (`bi_wkv_torch.py`) |
| 4 | [ONNX Export](04-onnx-export.md) | Why we export, what the toolchain does, the shim strategy for the legacy mmcv/mmcls code, verification gates |
| 5 | [Quantization & PTQ](05-quantization-ptq.md) | INT8 math, symmetric/asymmetric scales, calibration, why recurrent states collapse, SQNR, the mixed-precision strategy |
| 6 | [QNN / Hexagon Deployment](06-qnn-hexagon-deployment.md) | The Qualcomm toolchain (ONNX→DLC→HTP context binary), the SM8845/Hexagon v81 target, the golden pipeline, the pitfall catalog |
| 7 | [Benchmarking & Reporting](07-benchmarking.md) | The 16–25 ms latency budget, raw-tensor ADB methodology, metrics for Prof. Vyas |
| 8 | [PTQ Results Log](08-ptq-results-log.md) | Every measured number: export gate, the INT8 collapse (0.26/0.32/0.34), graph forensics, and the diagnosis that ORT's QDQ activation round-trips — not MatMul choice — drive the collapse |
| 9 | [Laptop Runbook](09-laptop-runbook.md) | Exact commands for the QAIRT phase on your Ubuntu host: DLC conversion, per-node mixed-precision quantization (INT8 GEMMs + FP16 WKV), HTP compile (v81/sm8845), device benchmark |
| 10 | [QNN Toolchain Results Log](10-device-results.md) | Live results from the laptop phase: measured numbers, toolchain discoveries (QAIRT 2.51 breaks + workarounds), gates |
| 11 | [Execution Brief](11-execution-brief.md) | Self-contained phase-by-phase brief (Q1–Q7) for an agent executing the deployment on the laptop |
| 12 | [Project Explainer](12-project-explainer.md) | Everything about the project from scratch: vision, RWKV math, toolchain, quantization thesis, all results and the current blocker — for a newcomer reading top-to-bottom |
| 13 | [Decision Index](13-decision-index.md) | Every review decision, approval, waiver, and retraction with reasoning — the project's governance record |
| 14 | [Final Results & Findings](14-final-results.md) | THE compiled Semester-1 report: full results table, thesis arc, latency finding, toolchain findings, gate scorecard, S2 roadmap |
| 15 | [S2 Roadmap & Handoff](15-semester2-roadmap-and-handoff.md) | Semester-2 technical roadmap, architecture strategy (RWKV-core + conv cascade), product/SK plan, publication/patent posture, talk tracks, and session handoff rules |
| 16 | [Teammate Handoff](16-teammate-handoff.md) | START HERE if you are a new teammate/agent: full zero-context handoff — environment, artifact locations, known toolchain bugs + workarounds, S2 plan, working protocol, first-session checklist |
| 18 | [HOFAR Hypothesis Test](18-hofar-hypothesis-test.md) | Pre-registered falsification test of the core HOFAR claim on synthetic Moving-MNIST: next-frame predictor trained on real motion vs 4 fake types and 3 hard negatives; criteria, protocol, live log, verdict |

## Status log (most recent first)

- **TEAMMATE HANDOFF DOC (Oct 23, doc 16):** zero-context handoff for a
  new developer+agent pair: project summary, repo/env/artifact map,
  the 10 known toolchain bugs WITH workarounds (do not re-debug), the
  S2 plan with priorities, the gating/STOP protocol, and a first-session
  checklist (smoke-test the 64.5 ms baseline, then start Q-shift
  fusion). **New agents: read doc 16 first.**

- **SEMESTER-1 CLOSED — HANDOFF DOC (Oct 23, doc 15):** compiled the full
  S2 roadmap (Q-shift fusion → ~25 ms; HOFAR + rPPG + fusion classifier;
  cascade front-end; deepfake-corpus training = the product's critical
  path; backbone bake-off), the architecture position (RWKV stays the core
  — temporal evidence is the product; conv-class only as cascade
  front-door), the quantization-latency talk track (measured why quantized
  is currently slower; fusion-first ordering), publication/patent posture,
  and the standing session rules. **A new session starts here: read 14 →
  10 → 13 → 15.**

- **SEMESTER-1 ENGINEERING COMPLETE (Oct 23, doc 14):** combined program
  executed end-to-end. Accuracy gate PASSED on silicon — **0.9968**
  (mixed INT16/INT8, real ImageNet-val calibration); memory **−85%**
  (7.78 MB); latency **64.5 ms** FP32 (8.1×; 16–25 ms gate open —
  dispatch-bound, fusion = Semester 2). Thesis fully validated on the NPU:
  naive INT8 collapses (0.283/0.063), mixed precision holds (0.9968).
  Two novel toolchain findings (HTP fp16 exp(−inf)=e⁻¹; converter
  CumSum transpose). Deployment: FP32 speed-optimal, INT16 memory-optimal.
  **The deliverable report is docs/14-final-results.md.** Remaining:
  Pareto plot + deck sync (writing only).

- **Oct 23 EXECUTED (doc 10 §Combined program run): the seventh decision's
  program ran end-to-end and PASSED the accuracy gate on silicon.**
  - Front A: no 16-bit SNPE-HTP flavor exists in QAIRT 2.51 (only
    dsp_fixed8_tf; HTP opdef has UFIXED_POINT_16 but SNPE exposes no flavor)
    — SDK-blocked; mixed precision had to ride on calibration, and it did.
  - Front C: real ImageNet-1k-val calibration (200 frames, 181 classes) +
    held-out 50-frame benchmark built and licensed (ImageNet Terms of
    Access; provenance manifests).
  - Tier-1 cumsum rewrite EXECUTED (`bi_wkv_cumsum.py`): exact gap-decay
    math extracted from the kernel (A(p,g) = e^{k_g - w(|p-g|-1)}), chunk-16
    with boundary renormalization + fp16-safe anchors, num/den op-fused;
    23,007 ops -> 2,288. Two device-critical toolchain bugs found and fixed
    (converter silently transposes CumSum I/O; **HTP fp16 exp(-inf) returns
    e^-1, not 0** — finite -30 pad instead of the -1e38 sentinel).
  - Device (OnePlus 15R, real frames, high_performance): FP32 cumsum
    **0.999995 @ 64.5 ms** (8.1x faster than the old graph's 521 ms);
    naive INT8 collapses (0.063); **mixed INT16/INT8 with real-frame
    calibration: 0.9968 (min 0.9865) — the >= 0.98 quantized gate PASSES;
    7.78 MB DLC (-85% vs old FP32)**. Latency gate (16-25 ms) still misses
    (dispatch-floor-bound at 2.5k ops; fusion = Semester 2).
  - The project thesis is now fully silicon-proven in both directions:
    INT8 PTQ collapses the WKV (0.283 / 0.063); INT16 activations +
    honest calibration + range-disciplined graph structure hold (0.9968).

- **Seventh decision (Oct 23, doc 10 §Seventh decision): the combined
  program** to product-acceptable numbers (≤ 50 ms stretch 16–25, cosine
  ≥ 0.98, −60%): Front A (16-bit flavor enumeration FIRST — accuracy
  baseline) → Front C (NEW: real-frame calibration + held-out benchmark,
  replacing noise-calibration) → Tier-1 cumsum synthetic check → cumsum
  rewrite → FP32 device run (high-performance profile) → real-frame-
  calibrated quantization on the best flavor → SQNR widening if needed
  → final table. Levers compose; none trades accuracy vs latency.

- **Sixth decision (Oct 23, doc 10 §Sixth decision): Tier-1 WKV graph
  reformulation approved** — rewrite the exported scan as a chunked-cumsum
  (exponentially-weighted prefix sum) formulation: ~100× fewer ops
  (23k → hundreds), attacking the proven per-op-overhead latency cause
  without custom-op work. Gates: CumSum synthetic toolchain check FIRST;
  torch cosine ≥ 0.999; device FP32 latency success < 50 ms
  (stretch 16–25); quantized ≥ 0.98 with a 16-bit flavor. Stability via
  chunked re-normalization (w^(-196) range risk). Tier-3 custom op
  remains Semester-2 scope.

- **BREAKTHROUGH + deliverable state (Oct 23, doc 10 §Track 2c / §Fifth
  review decision):** SNPE-HTP runs what the QNN route crashes — the QNN
  context route was the runtime bug (matq18 pair = repro). On-silicon
  results: FP32 real model 0.999993 (full graph NPU-validated, Where
  rewrite moot); naive INT8 0.283 — **the RWKV INT8 collapse is REAL on
  the NPU** (host 0.994 was a dequantized-float artifact; thesis
  confirmed); mixed INT16 0.316 INVALID (8-bit runtime flavor squashed
  INT16 — mitigation still untested); latency 477–527 ms, proven
  per-op-overhead-bound (23,007 ops × 21 µs) — fusion, not precision,
  is the latency lever. Next: enumerate 16-bit HTP flavors (Front A,
  primary) + document fusion plan (Front B, budget-boxed).

- **BREAKTHROUGH — SNPE on-device HTP route works (Oct 22 night, doc 10
  §Track 2c): real-model NPU execution achieved for FP32 AND
  quantized.** snpe-net-run + libSNPE + libSnpeHtpV81 stub/skel +
  libsnpehtpv81.cat deployed to /data/local/tmp/qnn/snpe/; matq18-INT8
  (the 1-MatMul repro that crashed the cDSP via qnn-net-run) RUNS
  correctly via SNPE --use_dsp (cosine 0.99998) → the QNN
  context-binary route was the broken piece. On the NPU, 50 seed-7
  frames: naive INT8 executes but **collapses (cosine 0.283 vs host
  FP32) — the project's core thesis CONFIRMED ON SILICON** (matches the
  ORT 0.26 class; host-CPU 0.994 numbers proven to be dequantized-float
  artifacts; mul18-INT8 control = 0.99998 rules out a runtime bug).
  Mixed INT16+clip also collapses (0.316) but under the 8-bit
  dsp_fixed8_tf flavor → INCONCLUSIVE for INT16, needs a 16-bit
  flavor. FP32 real model on NPU: cosine 0.999993 — the whole graph
  (Wheres/Gathers/Slice+Concat) runs at float, making the Where
  rewrite (Track 1b) MOOT. Latency (SNPE AVG_TOTAL_INFERENCE_TIME,
  50 frames): naive 476.9 / mixed 526.9 / FP32 521.0 ms per frame —
  16–25 ms gate MISSED ~20×; per-layer diag shows NO layer above 0.1%
  (23,007 ops × ~21 µs) — the unrolled graph is per-op
  overhead-bound; fusion is the path, not precision. Review requested
  on: INT16-capable runtime flavor (accuracy) and op fusion (latency).

- **Track 1/2 endpoints reached (Oct 23, doc 10 §Track-1/Track-2 endpoints):**
  GatherElements→Gather rewrite (two families: one-hot MatMul / Slice+Where)
  bit-exact + all readers, but the FP32 compile now fails on q::Select.exe
  (float-mode HTP supports no Where) — review-gated Where→arithmetic rewrite
  now APPROVED as Track 1b (secondary). Track 2: graph-prepare hypothesis
  DISPROVEN — matq18 (1 INT8 MatMul) crashes the cDSP with/without prepare
  on an md5-verified 2.51 stack. **Decision: Track 2c = test SNPE's
  on-device HTP runtime** (same DLCs, different runtime) — matq18 first,
  then the real quantized DLC if it runs. matq18 pair = minimal Qualcomm
  repro either way. FP32 comparison row also reachable via SNPE-HTP,
  independent of the Where blocker.

- **TWO-TRACK RUN (Oct 22 night, doc 10 §Two-track run): both tracks
  STOPPED at decision-tree endpoints.** Track 1: GatherElements→rewrite
  (formulation 2: family A Slice+Where, family B one-hot MatMul
  row-selection) is BIT-EXACT (max abs diff 0.0, min cosine 0.99999988)
  and all readers pass — but the FP32 HTP compile now fails on
  **q::Select.exe (Where)**, a third blocker: float-mode HTP supports
  only scalar-index Gather (probed: 4-element 1-D indices fail) and no
  Select at all, and the model has 3,324 ORIGINAL Wheres — the FP32
  device row is unreachable without the review-gated Where rewrite
  (all model Wheres have static bool conds → mechanical exact
  mask*X+(1-mask)*Y formulation recorded for that review). Track 2:
  graph-prepare hypothesis DISPROVEN — snpe-dlc-graph-prepare succeeds
  (SM8845 offline cache embedded) but **matq18 (ONE INT8 MatMul) still
  fails on device** with/without prepare (cDSP qurt_exit crash +
  skelExecute err 1003); release-notes check found no quantized-HTP-v81
  runtime requirement; deploy-stack provenance md5-verified. Quantized
  execution is broken at the most basic level on the verified 2.51
  stack. Candidates for review: Where→arithmetic rewrite (FP32 row),
  lib-safe skel variant / extensions-config / newer QAIRT (quantized
  path), and the matq18 pair as a minimal Qualcomm support repro.

- **OVERTURNING RESULT — the device blocker is quantization, not ops (Oct
  23, doc 10 §On-device synthetic isolation / §Third review decision):**
  the mul18 differential control runs as FP32 and fails as INT8. Every
  model ever executed on the device is FP32; every quantized binary has
  failed regardless of op content (including a pure Mul chain). Q6's
  "ScatterNd does not execute" conclusion RETRACTED as dtype-confounded.
  Plan: Track 1 — execute the pre-approved GatherElements→Gather rewrite
  to unblock the FP32 compile, then FP32 device run of the real model
  (full-graph NPU validation + latency comparison row). Track 2 — leading
  hypothesis: the bypassed broken wrapper's `snpe-dlc-graph-prepare` HTP
  offline-prepare step was never run on our quantized DLCs; test with a
  1-MatMul INT8 synthetic before redoing real compiles.

- **ISOLATION RESULT (Oct 22 night, doc 10 §On-device synthetic
  isolation): op-class conclusions OVERTURNED — the discriminator is
  QUANTIZATION.** The mandated synthetic matrix ran through the full
  pipeline to the device: ge18 (1-op GatherElements, model shapes,
  INT8) FAILS silent err 1003; wh18/wh18b (100-op Where chains, INT8)
  FAIL with cDSP crash; BUT the mul18 control (100 chained Muls +
  MatMul) RUNS as FP32 and FAILS as INT8. Every model that has ever
  executed on-device is FP32 (hello, ctrl18, mul18-FP32 — elementwise
  chains included); every INT8/INT16-quantized model fails regardless
  of op content. The Q6 "ScatterNd does not execute" conclusion
  (scat18-INT8 vs ctrl18-FP32) was dtype-confounded and is now
  UNSUPPORTED; the GatherElements/Where implications are equally
  confounded. Quantized context binaries compile clean (v81/sm8845,
  zero requant errors) but fail at RUNTIME on this stack. No rewrite
  performed (GatherElements→Gather's premise is disproven as an
  op-class claim). STOPPED for review; candidate directions in doc 10
  (deploy-stack audit for the quantized path, quantized-MatMul-only
  isolation, FP32 real-model route via the pre-approved
  GatherElements→Gather rewrite).

- **Post-rewrite Q6 FAILED again, silent class (Oct 23, doc 10 §Post-rewrite
  completion run):** re-quantize + accuracy ladder + compiles all PASS on
  the static graph (host cosines 0.9943 / 0.9951; v85/sm8845 gate lines;
  clip binary compiles with zero requant errors), but the device run fails
  at first execute (skelExecute err 1003, no cDSP crash, no Result_0) on
  the ScatterNd-FREE graph. GatherElements implicated by elimination only.
  **Decision: on-device synthetic isolation FIRST** (1-op GatherElements,
  Where-chain, and Slice/Concat controls) before any second rewrite —
  then rewrite only the proven offender (GatherElements→Gather
  pre-approved if implicated; Where needs a new review). Doc 10 §Second
  rewrite review decision.

- **Post-rewrite completion run DONE, Q6 device run FAILED (Oct 22 PM,
  doc 10 §Post-rewrite completion run):** re-quantize from the static
  dump PASS (clip re-verified: 22,823 INT16 activations, zero extreme
  scales); host accuracy ladder PASS (naive INT8 0.994256, mixed INT16
  +clip 0.995138, both ≥ 0.98); quantized HTP compiles PASS with
  v81/sm8845 gate lines (naive 22.7 MB binary, 4,080 intrinsic requant
  errors; clip 56.6 MB binary, ZERO requant errors). Device run
  (OnePlus 15R, hello smoke PASS first) then FAILED on the
  ScatterNd-free graph: `skelExecute call failed with err 1003`,
  Error 0x27, no cDSP crash — the SAME silent signature as the old
  ScatterNd-era clip binary, at frame 0, no outputs. Runtime implicates
  (by elimination — no op-level diagnostics) GatherElements; Where/
  `q::Select.exe` is a secondary suspect. Latency gate unmeasurable,
  device cosines unobtainable. **STOPPED for the second rewrite review**
  (GatherElements→Gather candidate; Where ops scope decision).

- **Static Q-shift rewrite DONE (Oct 23, doc 10 §Static-rewrite run):**
  192 ScatterND → Slice+Concat, gate (a)–(c) PASSED (bit-exact, all
  readers); FP32 compile's ScatterNd.tcm error GONE. New FP32-path-only
  failure on pre-existing GatherElements (312 ops) — WAIVED for the FP32
  comparison (quantized HTP path compiles them fine); caveat: if the Q6
  device run implicates GatherElements at runtime, second rewrite review
  (GatherElements→Gather, same gate class). Resume: re-quantize →
  accuracy ladder → quantized HTP compiles → Q6 device benchmark → Q7.

- **DECISION (Oct 22 night, repo review): option (a) APPROVED** — rewrite
  the 192 Q-shift rolls as **static Gather (or Slice+Concat) with constant
  indices**, behind the same bit-exact + all-readers + clean-FP32-compile
  gate as the approved ScatterND fix. Reasoning: the Q-shift roll is a
  static permutation; Gather is a proven-working HTP op in this graph
  (2,436 already compile clean), so replacing ScatterNd removes the only
  proven-unexecutable op class. Spec + rewrite gate + post-rewrite
  execution plan (re-quantize → accuracy ladder → FP32/INT8/mixed HTP
  compiles → device benchmark → Q7 report): doc 10 §Review decision.
  (b) newer-QAIRT ScatterNd support check runs in parallel, non-blocking;
  (c) QairtGpu rejected (latency contract).

- **Laptop phase through Q5; Q6 BLOCKED on ScatterNd-on-HTP (2026-10-22 PM
  resume run):** the approved graph fix PASSED its gate (clean vs sim ONNX
  bit-exact on 10 diverse inputs; clean DLC readable by qairt-quantizer,
  snpe-net-run, and snpe-dlc-info; op counts/sizes recorded in doc 10 step
  5). Q2 naive INT8: host cosine **0.994256** — the ORT 0.26 collapse does
  NOT reproduce in the QNN toolchain (per-tensor encodings, no QDQ
  round-trips; caveat: host CPU runs dequantized weights, device is
  authoritative). Q4: FP16-WKV is **unbuildable in QAIRT 2.51** (five
  verbatim failure modes, doc 10 §Q4); the pre-approved INT16 fallback
  scored 0.9508 (int16↔int8 convert-op corruption, SQNR-diagnosed), and
  widening to all-INT16 activations PASSED: **0.995137** (gate ≥ 0.98).
  Q5: HTP compiles for sm8845 with the v81/sm8845 log gate PASS; the −1e38
  mask constants caused 4,080+ requant-scale errors (fixed by encoding
  clips — clean compile); the FP32 comparison compile FAILS on
  `ScatterNd.tcm`. Q6: **every vrwkv binary fails on device with "Graph
  Execution failure"** — isolated by synthetic controls to the 192 Q-shift
  **ScatterNd ops, which do not execute on the HTP v81 skel** (hello and a
  ScatterNd-free control run; a 1-op ScatterNd synthetic fails identically).
  Latency gate unmeasurable; STOPPED per doc 11's ScatterND branch, no
  graph modification. Remediation options for review in doc 10 §Q6.
  Full log: doc 10 (resume run section).
- **Laptop phase BLOCKED at Q2 — QNN deserializer bug (2026-10-22):** the
  FP32 DLC (both the original and a fresh re-convert) is rejected by every
  SDK reader (`qairt-quantizer`, `snpe-net-run` error 331,
  `qnn-context-binary-generator` "Failed to retrieve IR graph"). Root
  cause proven by bisect: 48 zero-extent tensors (the Q-shift's empty
  rolls) feeding 24 no-op ScatterNDs make the SDK's serializer emit a DLC
  its own readers can't repopulate. Validated remediation ready (rewrite
  the 24 no-op ScatterNDs to Identity — ORT-verified bit-exact, max abs
  diff 0.0; resulting DLC deserializes OK) but held for review per doc 11's
  ScatterND STOP clause. Full details: doc 10 step 4.
- **PTQ experiments COMPLETE (sandbox):** naive INT8 cosine **0.26**; mixed
  (72 WKV-adjacent MatMuls excluded) **0.32**; nothing-quantized diagnostic
  **0.34** — proving onnxruntime's QDQ quantizer round-trips activations
  through INT8 graph-wide, which alone collapses the WKV recurrence.
  **Decision:** quantization moves to the QNN/SNPE toolchain with per-node
  dtype overrides (INT8 GEMMs + FP16 WKV; INT16 fallback). Full analysis:
  doc 8; execution: doc 9.
- **Phase 2 complete (export):** VRWKV-Tiny → ONNX, CPU-only via the pure-torch
  Bi-WKV transcription. ORT vs torch cosine = **1.000000**, max abs err
  2.96e-05 (gate ≥ 0.9999 — passed). Emitted opset 18 (dynamo exporter cannot
  downgrade `Pad` to 17; benign per the session log).
- **Laptop phase IN PROGRESS (docs 10, 11):** device attached (serial
  3C167P001DX00000); onnxsim done (134.8 → 44.0 MiB, MACs unchanged — math
  identical); FP32 DLC converted OK (28 MB, 143.8M MACs, 5.9M params).
  QAIRT 2.51 toolchain discoveries: `snpe-dlc-info` crashes, the
  `snpe-dlc-quantize` wrapper is broken, `snpe-dlc-quant` has no overrides
  flag — use `qairt-quantizer` (details in doc 10).
- **Q2 BLOCKER ROOT-CAUSED + FIX APPROVED (Oct 22 PM):** every SDK tool
  fails to deserialize the FP32 DLC. Proven by graph bisect: 24 no-op
  ScatterND branches from the Q-shift's empty rolls emit zero-extent
  tensors the SDK serializer/reader cannot round-trip (one cut even
  SIGFPE'd the converter). A minimal repair (24 ScatterND→Identity
  rewires + onnxsim, `vrwkv_tiny_sim_clean.onnx`) is ORT-verified
  bit-exact vs the original (cosine 1.0000001). Fix APPROVED with a
  mandatory equivalence + all-readers gate (doc 10 §Decision).
- **Next (review needed):** decide the ScatterNd remediation (Q-shift →
  static Gather/Slice+Concat rewrite behind the same bit-exact +
  all-readers gate as the approved ScatterND fix, newer QAIRT check, or a
  non-NPU comparison route) → then device benchmark (16–25 ms/frame gate)
  and the Prof. Vyas report.
