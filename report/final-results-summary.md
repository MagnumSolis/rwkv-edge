# Final results summary (MLEE Semester I, as of 2026-11-14)

Vision-RWKV-Tiny on the Hexagon v81 NPU of a OnePlus 15R (SM8845), QAIRT 2.51, 50 held-out
ImageNet-1k val frames per variant. Sources: docs/14 section 2 (SNPE rows), docs/18 (QNN row,
on-device top-1, Nov 14 re-run).

## 1. All measured variants

| Variant | Graph | Runtime | Ops | Cosine vs FP32 | Latency mean (ms) | Size |
|---|---|---|---|---|---|---|
| FP32 (baseline) | unrolled | SNPE | 23,007 | 0.999993 | 521.0 | 52.4 MB |
| naive INT8 | unrolled | SNPE | 23,007 | 0.283 (collapsed) | 476.9 | 20.9 MB |
| mixed INT16+clip | unrolled | SNPE | 23,007 | 0.316 (invalid) | 526.9 | 25.7 MB |
| FP32 | cumsum | SNPE | 2,288 | 0.999995 | 64.5 | 26.0 MB |
| naive INT8 | cumsum | SNPE | 2,288 | 0.063 (collapsed) | 56.8 | 7.57 MB |
| **mixed INT16/INT8** (memory profile) | cumsum | SNPE | 2,288 | **0.9968** | 118.2 | **7.78 MB** |
| **FP32, fp16 math** (speed profile) | cumsum | QNN context binary | 2,288 | **0.999995** | **26.7** | 26.7 MB |

On-device ImageNet top-1 (50 frames): 33/50 for FP32 SNPE, mixed INT16/INT8 and QNN fp16, the
same as host FP32, with the same predicted class on 50/50 frames.

## 2. Gates

| Gate | Target | Result |
|---|---|---|
| NPU execution, headless ADB | real silicon | Achieved |
| Cosine, quantized, on-device | ≥ 0.98 | **Pass**: 0.9968 |
| Memory reduction | about 75% | **Exceeded**: −85% (7.78 vs 52.4 MB) |
| Latency | 16 to 25 ms | **Near miss**: 26.7 ms on QNN (25.2 to 26.7 ms over three runs); 64.5 ms on SNPE |

## 3. Key findings

1. Naive INT8 collapses the WKV recurrence on the device; INT16 activations with INT8 weights
   restore cosine 0.9968 at −85% size.
2. The cumsum reformulation cuts ops 10× (23,007 → 2,288) and latency 8.1× (521.0 → 64.5 ms),
   bit-exact.
3. Under SNPE the graph is dispatch-bound (about 21 µs per op). Running the same graph as one
   QNN context binary gives byte-identical outputs at 26.7 ms (2.4× faster): the cost was
   runtime dispatch, not arithmetic.
4. On QAIRT 2.51 the quantized model cannot use the QNN route and is 1.8× slower than FP32 on
   SNPE, so it is the memory-optimal profile, not the speed one.

## 4. Deliverables

- Poster: `poster/poster.tex` (tikzposter, A0 layout for A3 print).
- Report: `report/report-draft.md` (MLEE template section order), to move into the .docx template.
- Figures: `figs/pareto.png`, `figs/cosine.png`, `figs/pipeline.png`.
- Code and reproduction: `README.md`; device run `scripts/demo_device.sh`.
