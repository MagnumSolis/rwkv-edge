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

## Status log (most recent first)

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
- **Next:** run doc 9 on the laptop with the OnePlus 15R connected (QNN SDK +
  adb exist only there).
