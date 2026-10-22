# 10. QNN Toolchain Results Log (laptop "wheel-of-fortune", QAIRT 2.51)

Running log of the doc 9 laptop phase. Every measured number and every
toolchain surprise goes here verbatim-summarized. All commands were run on
the Ubuntu host in the `qnn` conda env with
`QAIRT_SDK_ROOT=~/qnn/qairt/2.51.0.260929`.

## Step 0 — environment sanity (2026-10-22)

- SDK root set; converter / quantizer / context-binary-generator present.
- Device: OnePlus 15R, serial `3C167P001DX00000`, state `device` (USB debug
  authorized). First attempt showed no devices (daemon cold start); fixed by
  replug + USB-mode check.

## Step 1 — onnxsim (2026-10-22)

`python -m onnxsim vrwkv_tiny.onnx vrwkv_tiny_sim.onnx`

| Metric | Original | Simplified |
|---|---|---|
| Model size | 134.8 MiB | **44.0 MiB** |
| Initializers | 3359 | 1272 |
| Sub | 5904 | 3588 |
| Exp | 3192 | 2424 |
| Identity | 24 | 0 |
| MACs | 1.2G | 1.2G (unchanged — math identical) |
| FLOPs | 2.3G | 2.3G |
| Memory footprint | 101.8 MiB | 43.2 MiB |
| Compute density | 1.16 FLOP/Byte | 1.31 FLOP/Byte |

Key insight: compute density ~1 FLOP/Byte is extremely low — quantitative
confirmation that the WKV recurrence is **memory-bound** (docs 2, 3). This
predicts the HTP DDR-bandwidth summary (step 4) will be the number to watch
for latency, and that weight-only compression alone cannot fix the memory
traffic of the WKV chain.

## Step 2 — ONNX → DLC FP32 (2026-10-22)

Command (note: `PYTHONPATH=$QAIRT_SDK_ROOT/lib/python` and
`SNPE_ROOT=$QAIRT_SDK_ROOT` are REQUIRED or the wrapper dies with
`No module named 'qti'`):

```bash
export SNPE_ROOT=$QAIRT_SDK_ROOT
export PYTHONPATH=$SNPE_ROOT/lib/python:$PYTHONPATH
$QAIRT_SDK_ROOT/bin/x86_64-linux-clang/snpe-onnx-to-dlc \
    --input_network vrwkv_tiny_sim.onnx -o vrwkv_tiny_fp32.dlc
```

Result: `INFO_CONVERSION_SUCCESS`, **vrwkv_tiny_fp32.dlc = 28 MB**.
Post-optimization stats from the converter: **Total MACs 143,768,844,
Total Params 5,898,432**. (The SDK's IR optimizer fused the elementwise WKV
chains so its MAC count is the true GEMM cost, far below onnxsim's
elementwise-inclusive 1.2G.)

Warnings observed — all benign, do NOT chase:
- `WARNING_OP_VERSION_NOT_SUPPORTED: ScatterND ... expected [11,13,16] got [18]`
  (~216 occurrences — one per block's Q-shift scatter). Conversion succeeded.
- `WARNING_OP_VERSION_NOT_SUPPORTED: Clip ... expected [1,6,11,12] got [13]`
  (12 — one per block).
- `INFO_STATIC_RESHAPE` lines: converter converting dynamic slices to static
  (0,1,14,14) — 24 slices = 12 blocks × 2 Q-shifts, dims check out
  (224/16 = 14).

Watch-point for HTP compile: ScatterND is not a native HTP op. If step 4
fails on it, capture the exact error before touching anything.

## Toolchain discoveries (QAIRT 2.51-specific, supersedes doc 9 §3)

1. **`snpe-dlc-info` is broken in 2.51**: crashes with
   `AttributeError: 'NoneType' object has no attribute 'get_ops'` inside
   `qti/aisw/dlc_utils/snpe_dlc_utils.py:1132`. Not a model problem — all
   other tools read the DLC fine. Workaround: use
   `qairt-quantizer --dump_encoding_json` to enumerate tensor names.
2. **`snpe-dlc-quantize` (wrapper) is broken**: bash getopt error at line
   224 on any argument, then `snpe-dlc-quant: command not found`. Use either
   the underlying `snpe-dlc-quant` (bin dir on PATH) or `qairt-quantizer`.
3. **`snpe-dlc-quant` has NO `--quantize_overrides` flag** (help exhausted;
   flag does not exist in 2.51's legacy tool). Doc 9's command sketch is
   based on older SNPE.
4. **`qairt-quantizer` is the modern entry point** and reads quantization
   overrides *embedded in the DLC* (has `--ignore_quantization_overrides`,
   implying they come from the converter). The converter
   `snpe-onnx-to-dlc` has a `quantization_overrides=` knob (seen in the
   DLC metadata record). Therefore the v2.51 mixed-precision flow is:
   - (a) convert with `--quantization_overrides overrides.json`, or
   - (b) quantize with `qairt-quantizer --dump_encoding_json` to get the
     full per-tensor encoding JSON, edit WKV tensors to
     `dtype=float/bitwidth=16`, and re-feed. Exact accepted schema to be
     confirmed from the converter's `--quantization_overrides` help text.
5. `qairt-quantizer` extras useful to us: `--act_quantizer_calibration`
     (min-max/sqnr/entropy/mse/percentile — SQNR calibration is native),
     `--bias_bitwidth 32`, `--use_per_row_quantization`,
     `--float_bitwidth 16` (global FP16 fallback option),
     `--target_backend` / `--target_soc_model`.
6. DLC stores weights packed: FP32 DLC is already 28 MB vs the ~136 MB
   ONNX(.onnx+.data). The size gate (f) should be evaluated as
   quantized-DLC vs 28 MB FP32 DLC AND vs the ~110–136 MB ONNX artifact,
   both reported.

## Next steps (see docs/11-execution-brief.md)

- Confirm converter `--quantization_overrides` schema.
- Generate calibration frames (100–200 raw float32, 1×3×224×224).
- Naive full-INT8 quantize FIRST (collapse data point on the QNN toolchain,
  comparable to ORT's 0.26).
- Mixed-precision (INT8 GEMMs + FP16 WKV), cosine ≥ 0.98 gate.
- HTP compile: verify `v81` + `soc sm8845` in the log.
- Device benchmark: 50 frames, detailed profiling, 16–25 ms target.
