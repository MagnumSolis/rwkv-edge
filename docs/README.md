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

## Status log (most recent first)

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
- **Next:** apply the fix gate → resume doc-11 phases Q2–Q7 (naive INT8
  collapse point → mixed-precision cosine ≥ 0.98 gate → v81/sm8845 HTP
  compile → device benchmark 16–25 ms/frame).
