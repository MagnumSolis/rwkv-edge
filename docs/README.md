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
| 8 | [PTQ Results Log](08-ptq-results-log.md) | Every measured number: export gate, the INT8 collapse (cosine 0.26), graph forensics, mixed-precision outcome |

## Status log (most recent first)

- **Phase 2 complete (export):** VRWKV-Tiny → ONNX, CPU-only via the pure-torch
  Bi-WKV transcription. ORT vs torch cosine = **1.000000**, max abs err
  2.96e-05 (gate ≥ 0.9999 — passed). Emitted opset 18 (dynamo exporter cannot
  downgrade `Pad` to 17; benign per the session log).
- **Phase 2b in progress (PTQ):** naive full-INT8 quantization running
  (collapse data point), then SQNR profile → mixed precision. Target cosine
  ≥ 0.98 vs FP32.
- **Phases needing your laptop + phone:** QAIRT conversion (`snpe-onnx-to-dlc`,
  HTP context generation) and on-device benchmarking — neither the SDK nor
  adb exists in this sandbox.
