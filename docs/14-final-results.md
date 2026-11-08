# 14. Final Results & Findings — Semester 1 Compiled Report

The single compiled source for every measured result, finding, and
conclusion of the MLEE Semester-1 phase (Oct 2026). Everything here is
traceable to docs/10 (live log) and docs/13 (decision record). This is
the document to hand Prof. Ritesh Vyas alongside the Pareto plot.

## 1. Executive summary

Vision-RWKV-Tiny was exported, graph-reformulated, quantized, and
benchmarked bare-metal on the Hexagon v81 NPU of a OnePlus 15R
(SM8845, Snapdragon 8 Gen 5), via headless ADB raw-tensor methodology.

- **Accuracy gate (cosine \u2265 0.98): PASSED** \u2014 0.9968 (min 0.9865),
  mixed INT16/INT8, real ImageNet-val calibration, measured on-device.
- **Memory gate (~75% reduction): EXCEEDED** \u2014 \u221285% vs the original FP32
  DLC (7.78 MB vs 52.4 MB).
- **Latency gate (16\u201325 ms): MISSED, cause proven** \u2014 best 64.5 ms/frame
  (8.1\u00d7 improvement over the initial 521 ms); the residual is per-op
  dispatch overhead, not compute. Fusion is the Semester-2 lever.
- **Thesis validated on silicon:** naive INT8 collapses (0.283 / 0.063),
  mixed precision holds (0.9968) \u2014 precision allocation, not
  quantization per se, is what the RWKV recurrence requires.

## 2. The full results table (all six rows, measured on-device)

OnePlus 15R Hexagon v81, SNPE-HTP runtime, real ImageNet-1k-val frames
(benjamin-paine/imagenet-1k-256x256 val split, ImageNet Terms of
Access; provenance manifests in the frame sets), high-performance
power profile, 50-frame runs.

| Variant | Graph | Calib/inputs | Graph ops | Cosine vs FP32 | Latency mean/p50/p99 (ms) | DLC size |
|---|---|---|---|---|---|---|
| FP32 | unrolled | seed-7 noise | 23,007 | 0.999993 | 521.0 / 519.5 / 539.2 | 52.4 MB |
| naive INT8 | unrolled | noise | 23,007 | **0.283 \u2014 COLLAPSED** | 476.9 / 477.1 / 494.9 | 20.9 MB |
| mixed INT16+clip | unrolled | noise | 23,007 | 0.316 (invalid \u2014 8-bit flavor) | 526.9 / 527.0 / 533.9 | 25.7 MB |
| FP32 | **cumsum** | **real frames** | 2,288 | **0.999995** (min 0.99998) | **64.5 / 65.4 / 88.3** | 26.0 MB |
| naive INT8 | cumsum | real frames | 2,288 | **0.063 \u2014 COLLAPSED** | 56.8 / 59.9 / 81.4 | 7.57 MB |
| **mixed INT16/INT8** | **cumsum** | **real frames** | 2,288 | **0.9968 (min 0.9865) \u2014 GATE PASS** | 118.2 / 118.4 / 150.5 | **7.78 MB** |

Deployment guidance (this runtime): **FP32 = speed-optimal** (64.5 ms,
26 MB); **mixed INT16/INT8 = memory-optimal** (7.78 MB, 0.9968). Both
deployable today.

## 3. The quantization thesis \u2014 the complete arc

1. **Lab (ORT):** naive INT8 cosine 0.26; even a nothing-quantized
   diagnostic scored 0.34 \u2192 ORT's QDQ activation round-trips alone
   collapse the recurrence (doc 8). Decision: move to the QNN toolchain.
2. **Host (QNN):** naive INT8 scored 0.994 \u2014 later PROVEN to be a
   dequantized-float execution artifact; host CPU cannot validate
   quantized accuracy (doc 10 \u00a7Track 2c).
3. **Silicon:** naive INT8 = 0.283 (unrolled graph) / 0.063 (cumsum
   graph) \u2014 the collapse is real, precision-driven, and
   **graph-formulation-dependent** (prefix sums amplify 8-bit step size,
   but the chunked renormalization makes the graph MORE 16-bit-robust).
4. **Mitigation:** mixed INT16 activations / INT8 weights with
   real-frame calibration = **0.9968 on the NPU, gate \u2265 0.98 passed.**

**Finding (report-grade):** RWKV's recurrence requires precision
*allocation* (INT16 dataflow), not INT8-avoidance; and the severity of
naive-INT8 collapse depends on how the scan is expressed as a graph.

## 4. The latency finding \u2014 dispatch-bound, not compute-bound

- Initial unrolled graph: 23,007 ops \u2192 521 ms/frame at ALL precisions
  (quantization buys only 9\u201312%). Per-layer profiling: no layer
  exceeds 0.1% of runtime; the cost is ~21 \u00b5s/op dispatch floor.
- Chunked-cumsum reformulation (Tier-1): 2,288 ops \u2192 64.5 ms (8.1\u00d7).
  The Bi-WKV scan is an exponentially-weighted prefix sum; the entire
  196-step scan per block collapses to ~85 vectorized ops via chunk-16
  cumsums with boundary re-normalization.
- Residual: still dispatch-bound (Q-shift Slice/Transpose chains).
  Path to 16\u201325 ms: fold the Q-shift into the scan (Tier-2) or a fused
  WKV custom op (Tier-3, Semester 2). After fusion makes the graph
  compute-bound, quantization's speed payoff activates (4\u00d7 compute,
  half the memory traffic; the model is memory-hungry at 1.3 FLOP/byte).

**Finding (report-grade):** for unrolled/elementwise-dense recurrent
graphs on HTP-class NPUs, latency is op-dispatch-bound; precision
changes buy \u226412%. Graph formulation (10\u00d7 fewer ops) buys 8\u00d7. Fusion
is the bottleneck, not precision.

## 5. Toolchain findings (portable lessons, QAIRT 2.51 / HTP v81)

1. **DLC deserializer bug:** zero-extent tensors (the Q-shift's empty
   rolls) produce a DLC no SDK reader can parse; the converter even
   SIGFPEs on some cuts. Fixed by removing the 24 no-op ScatterNDs
   (bit-exact).
2. **QNN quantized-route runtime bug:** every quantized binary crashes
   the cDSP via the QNN context-binary route \u2014 including a 1-MatMul
   synthetic \u2014 while SNPE's DSP runtime executes the same DLCs
   correctly. The matq18 pair is a ready minimal repro.
3. **HTP fp16 `exp(\u2212inf)` = e\u207b\u00b9, not 0:** any \u22121e38 mask sentinel
   fed to exp poisons every downstream sum (systematic ~8% shrink).
   Fix: finite \u221230 pad (underflows to exact 0 in fp16).
4. **The DLC converter silently transposes CumSum-graph I/O** (layout
   changes with no warning; outputs must be re-mapped).
5. **FP16 mixed precision is unbuildable** in this SDK (five documented
   finalizer failure modes); `snpe-dlc-quantize` wrapper and
   `snpe-dlc-info` are broken in 2.51; no 16-bit SNPE-HTP runtime
   flavor exists (16a executes via the inefficient 8-bit-flavor path
   \u2014 the 1.8\u00d7 quantized-latency penalty).
6. **"Cache binary copied" lines print even after failed compiles** \u2014
   always grep for ERROR lines.
7. HTP float-mode: no Where/Select op; Gather accepts scalar indices
   only; ScatterNd unsupported. (All moot on the SNPE route for FP32.)

## 6. Methodology lessons (doc 12 \u00a76.6, summarized)

1. A dtype/precision differential control (same graph, FP32 vs INT8)
   is mandatory before any "op X is unsupported" conclusion \u2014 it
   overturned our ScatterNd conclusion (doc 13, retraction record).
2. Compile-success \u2260 runtime-success.
3. Host-CPU runs of quantized DLCs execute dequantized floats \u2014 the
   device is the only truth for quantized accuracy.
4. Bit-exact gates on every graph surgery caught two of our own bugs
   before they shipped.
5. Controlled 1-op synthetic isolations are the cheapest decisive
   experiments in toolchain debugging.

## 7. Gate scorecard & Semester-2 roadmap

| Gate | Target | Result |
|---|---|---|
| NPU execution (headless adb) | real silicon | **ACHIEVED** |
| Cosine \u2265 0.98 (quantized, on-device) | \u2265 0.98 | **PASS \u2014 0.9968** |
| Memory reduction | ~75% | **EXCEEDED \u2014 \u221285%** |
| Latency | 16\u201325 ms | **MISS \u2014 64.5 ms** (cause proven; fusion = S2) |

Semester-2, in order: (1) fold Q-shift into the scan / Tier-2
semi-fusion \u2192 target <25 ms; (2) fused WKV custom HTP op (Tier-3) if
needed; (3) revisit 16-bit runtime flavors on a newer QAIRT so the
quantized model wins on speed too; (4) HOFAR physics head + rPPG
physiology head consume the validated feature pipeline.

## 8. Reproducibility

- Export: `export_onnx.py --wkv cumsum` (gate: cosine 1.000000 vs torch)
- Rewrite chain: onnxsim \u2192 ScatterND cleanup (`rewrite_static_qshift.py`)
  \u2192 gate (10-input cosine \u2265 0.99999)
- Frames: `build_real_frames.py` (ImageNet-1k val, license recorded)
- Quantize: converter-embedded overrides \u2192 qairt-quantizer, all-INT16
  activations + INT8 weights, real-frame calibration
- Device: SNPE-HTP route (NOT the QNN context route \u2014 see finding 5.2),
  high-performance profile, raw NHWC inputs for cumsum graphs
- Every number: docs/10 verbatim; every decision: docs/13.
