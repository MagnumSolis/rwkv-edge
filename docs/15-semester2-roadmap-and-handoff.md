# 15. Semester-2 Roadmap & Session Handoff (compiled 2026-10-23)

This doc is the handoff from the Semester-1 completion session. It compiles
the final state, the strategic analysis (architecture choice, the
quantization-latency question), the product roadmap, and the talk-track
answers. A new session should read docs/14 (final report), 10 (live log),
13 (decision record), then this doc \u2014 in that order.

## 1. Semester-1 final state (measured on silicon, OnePlus 15R Hexagon v81)

| Gate | Result |
|---|---|
| Quantized accuracy \u2265 0.98 | **PASS \u2014 0.9968** (mixed INT16/INT8, real ImageNet-val calib) |
| Memory ~75% | **EXCEEDED \u2014 \u221285%** (7.78 MB vs 52.4 MB) |
| Latency 16\u201325 ms | **OPEN \u2014 64.5 ms FP32** (8.1\u00d7; dispatch-bound, cause proven) |
| NPU execution | **ACHIEVED** \u2014 all variants, 50-frame runs, real frames |

Deployment reality on this SDK: **FP32 = speed-optimal (64.5 ms)**,
**mixed INT16/INT8 = memory-optimal (7.78 MB, 0.9968)**. The quantized
model is currently 1.8\u00d7 SLOWER than FP32 on this runtime \u2014 see \u00a73.

## 2. Why latency is open (the systems finding)

Measured: the cumsum graph's 2,288 ops run at a ~21\u201328 \u00b5s per-op dispatch
floor \u2014 90% of runtime is dispatch, not math. Consequences:
- Precision changes buy \u226412% (no compute time to save).
- Graph formulation bought 8.1\u00d7 (23,007 \u2192 2,288 ops).
- **Fusion is the latency lever, not precision.** After fusion makes the
  graph compute-bound, quantization's 4\u00d7 compute / halved-memory-traffic
  payoff ACTIVATES. Order matters: fusion first, then quantization pays.

Residual op census: Q-shift Slice/Transpose chains (~900 of the 2,288).

## 3. The quantization-latency question (the honest answer, verbatim-ready)

"On this SDK the quantized model runs slower than FP32 (118 vs 64.5 ms).
Measured why: (a) this runtime has no 16-bit-optimized execution path
(Front A: verified exhaustively \u2014 only dsp_fixed8_tf exists); (b) our
graph is dispatch-bound, so there is little compute time for quantization
to save. Quantization delivered what it was for: \u221285% memory with 0.3%
accuracy loss, gate passed on-device. The Semester-2 plan is kernel fusion
first (target ~25 ms), at which point quantization's speed benefit activates
on the fused graph."

This is a systems finding, not a failure: we characterized WHEN quantization
pays on NPU hardware. Most teams never measure it.

## 4. Semester-2 technical roadmap (priority order)

### Phase 1 \u2014 close the real-time loop
1. **Q-shift fusion into the scan** (highest latency lever): the shift is a
   static permutation \u2014 gather-before-sum instead of shift-then-scan;
   removes ~900 ops. Expected 2\u20133\u00d7 \u2192 ~25\u201330 ms. Export-side Python,
   same bit-exact gate.
2. **Chunk size tuning** (16 \u2192 49/98): fewer boundaries. 1.3\u20132\u00d7 on top.
3. **HOFAR head**: trajectory extraction + physics-consistency analysis on
   the NPU feature stream (1\u00d7192\u00d714\u00d714/frame). Classical code on CPU,
   pipelined UNDER the NPU frame time (frame-level pipelining: system
   latency \u2248 max(NPU, CPU-head), not the sum).
4. **rPPG head**: pulse-coherence features (UBFC-rPPG first, MAE vs
   oximeter; inter-patch coherence \u2192 SVM/logistic, GroupKFold). Ensemble
   head only, never standalone.
5. **Fusion classifier**: ensemble sensor + kinematics + physiology.
6. **Cascade front-end (recommended)**: tiny conv screener
   (MobileNetV4-Conv-class, ~1\u20133 ms) gates every frame; only flagged
   clips invoke the deep analysis. This is how real-time detection
   products actually ship.

### Phase 2 \u2014 make it a DETECTOR (the product's critical path)
7. **Training data**: deepfake corpora (FaceForensics++, Celeb-DF, DFDC)
   \u2014 the make-or-break resource. Until heads are trained/evaluated on real
   fake videos there is no detector, only a fast feature extractor.
8. **Detection-accuracy eval**: cross-dataset generalization protocols.
9. **Backbone bake-off (one experiment)**: same detection head on VRWKV
   features vs a conv baseline \u2014 settles the architecture question with
   data instead of vibes.

### Phase 3 \u2014 SDK packaging
10. Android library wrapping the SNPE runtime + model bundle; camera API;
    per-frame verdicts. Straightforward once 1\u20139 exist.
11. Tier-3 fused WKV custom HTP op (QNN op package) only if more speed
    is needed after Phase 1.

## 5. Architecture strategy (RWKV vs conv backbones \u2014 the settled position)

- **RWKV stays the core.** The product's evidence is fundamentally
  TEMPORAL (motion physics, pulse rhythm, frame consistency); RWKV's
  recurrence is a sequence model; conv backbones are per-image extractors
  with no notion of time. The multi-head ensemble thesis (doc 1) needs it.
- **Conv-class (MobileNetV4) enters only as the cascade front-door**, not a
  replacement. A 1\u20133 ms screener makes the product "always-on" while RWKV
  does the deep work it is uniquely good at.
- Literature supports the hybrid: RWKV-SAM's conv+RWKV mixed backbone
  beats both pure conv and pure RWKV for quality+efficiency at high
  resolution; RWKV runs faster than Mamba in the same setting
  (arXiv:2406.19369). Conv backbones own raw NPU latency (RapidNet 0.9 ms
  on an iPhone NPU) \u2014 which is exactly why they're the front-door, not the
  brain.
- The bake-off (\u00a74 step 9) converts this position into measured evidence.

## 6. Talk track (for pitch/elevation reviewers)

> "We're building real-time deepfake detection that runs entirely on the
> phone \u2014 no cloud. Semester 1 is done and measured on a production
> Snapdragon NPU: we quantized Vision-RWKV (a linear-cost backbone) to run
> bare-metal on the Hexagon \u2014 85% smaller with 0.3% accuracy loss. We
> also proved something publishable: naive 8-bit quantization collapses
> this class of recurrent models, and we characterized exactly why and how
> to fix it \u2014 confirmed on real silicon. Semester 2 is the detection
> itself: HOFAR, our physics head that flags motion violating real-world
> trajectory physics, plus a pulse-coherence head \u2014 real faces have
> heartbeat signals in the skin; generated ones often don't. The three
> signals ensemble into a verdict. Today the sensor runs at ~65 ms/frame
> on a defined path to real-time via kernel fusion."

Honest caveat to volunteer proactively: "the feature pipeline is validated
on silicon; detection accuracy against real deepfake corpora is the
Semester-2 work in progress." Never present the host 0.995 (dequantized-
float artifact) or the naive-INT8 collapse as product accuracy.

## 7. Publication/patent posture

- **Report-grade now:** the RWKV INT8 collapse measured on a production
  NPU (0.283/0.063) + mixed-precision recovery (0.9968) + the
  graph-formulation dependence + the dispatch-bound latency
  characterization + two toolchain findings (HTP fp16 exp(\u2212inf)=e\u207b\u00b9;
  converter CumSum transpose). Workshop-paper ready.
- **Conference-grade after S2:** the fused-kernel result (quantization
  paying off post-fusion) completes the systems story.
- **Patents:** provisional filings planned winter 2026\u201327 (mixed-precision
  recipe + fused-kernel approach). Repo stays private; no public posting of
  recipe claims before the filing decision. Measurements may be reported.
- Qualcomm support: the matq18 repro package (1-INT8-MatMul DLC that
  crashes the QNN route but runs SNPE) is assembled and ready to post
  after team review.

## 8. Standing rules for the next session (unchanged)

- AGENTS.md governs; docs 10\u201313 are the source of truth; every result
  appends to doc 10; every review decision records in doc 13.
- Bit-exact gates on all graph surgery; no silent model modification;
  STOP-and-report at gate failures; device is the only truth for
  quantized accuracy; differential controls before op-support claims.
- Never commit binaries (gitignored: *.dlc, *.onnx, *_htp.bin*, *.raw,
  *.zip, qairt/).
- Hardware runs on the laptop ("wheel-of-fortune", conda `qnn`, QAIRT
  2.51); the sandbox plans/reviews.

## 9. Quick-start for the next chat session

Read order: docs/14 (final report) \u2192 docs/10 \u00a7Seventh decision + final
tables (evidence) \u2192 docs/13 (decisions) \u2192 this doc (roadmap + strategy).
Model artifacts on the laptop at ~/qnn/ (vrwkv_tiny_cumsum.onnx lineage,
DLCs, frame sets with license manifests, gate scripts at ~/qnn/gate/).
First S2 milestone candidates: Q-shift fusion spec + HOFAR data sourcing.
