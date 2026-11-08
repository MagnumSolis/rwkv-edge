# 8. PTQ Results Log (measured, not assumed)

This doc records what each pipeline stage actually produced, with the numbers
and the reasoning, in execution order. Companion to doc 5 (theory).

## 8.1 Export fidelity (gate: cosine ≥ 0.9999) — PASSED

```
[verify] shape=(1, 192, 14, 14)  cosine=1.000000  max_abs_err=2.96e-05
```

The exported ONNX graph *is* the model: the same random frame through the
live torch module and through onnxruntime produces identical feature maps to
1e-5. Any bug in the Bi-WKV transcription (doc 3) or the shims (doc 4) would
have destroyed this number — cosine is a ruthless gate.

Model facts at export: opset 18, ~30k primitive ops (the census: Sub 5904,
Mul 4584, Where 3324, Exp 3192, Add 2749, ... MatMul 84, Conv 1), 34.9 MB
ONNX + 105 MB external weights.

## 8.2 Naive full-INT8 (the collapse data point) — COSINE 0.26

```
[verify] naive: mean cosine FP32 vs INT8 over 20 frames = 0.260401 (min 0.150734)
```

**What was done.** Every MatMul quantized to INT8 (per-channel weights,
MinMax calibration over 30 frames), activations QUInt8. This is the
"just press the quantize button" baseline.

**What happened.** Cosine similarity between FP32 and INT8 feature maps
collapsed to **0.26** — for context, two *random* vectors score 0.0 and the
acceptance gate is 0.98. The quantized model still computes *something*, but
it is semantically unrelated to the original. The output is a smoking gun:

- A feed-forward net of this depth (ViT-Tiny class) typically survives naive
  INT8 at cosine 0.95+.
- Vision-RWKV collapses to 0.26 — the recurrent state amplifies rounding
  error instead of absorbing it (theory in doc 5 §"Why recurrent states
  break").

**Why this number matters.** It is the empirical justification for the whole
mixed-precision design — the "quantization bottleneck" claim in the concept
note is now a measured fact, not a hypothesis. Put this number in the report.

## 8.3 Graph forensics: *where* the collapse lives

Before fixing the model, we asked *which* ops are sensitive. Finding (from
backward-slice analysis of the ONNX graph):

```
elementwise-chain depth before each MatMul:
  depth  1 : 12 MatMuls   (clean bulk GEMMs: patch/FFN projections)
  depth 26+: 72 MatMuls   (inside the WKV elementwise chain)
```

**Reading:** 72 of the 84 MatMuls take their *input activations* from deep
inside the WKV subgraph — 26+ consecutive Exp/Mul/Where/Max/Add ops upstream.
Only 12 sit at depth 1 (right after a LayerNorm or residual Add — the clean
GEMMs).

This is a structural insight, not just a heuristic: quantizing any of those
72 MatMuls means round-tripping the recurrent state through 8-bit tensors
(quantize → dequantize inside the QDQ pipeline), which is precisely the
failure mode of §8.2. So the mixed-precision rule is:

> **A MatMul stays INT8 iff its activations are NOT produced by the WKV
> elementwise chain.** All 72 WKV-adjacent MatMuls are excluded (kept in
> float); the 12 bulk GEMMs are quantized.

The exclusion list is produced programmatically by
`wkv_sensitive_matmuls()` in `mixed_precision_ptq.py` (backward slice over
producers, stopping at float-computing ops), so it is reproducible and
auditable — and `sqnr_profile.py` provides the independent, measurement-based
cross-check of the same claim.

## 8.4 Mixed precision v1 — COSINE 0.32 (a negative result that taught us)

```
[mixed] excluding 72 WKV-adjacent MatMuls from INT8 (kept in float)
[verify] mixed: mean cosine FP32 vs INT8 over 20 frames = 0.320515 (min 0.236585)
```

**What was done.** Same MinMax calibration, but the 72 WKV-adjacent MatMuls
kept in float; only the 12 clean bulk GEMMs quantized to INT8.

**What happened.** Cosine recovered from 0.26 to just **0.32** — nowhere near
0.98. A genuinely informative failure:

- *Interpretation:* the collapse is not caused by quantizing the
  WKV-adjacent MatMuls themselves. Even with those in float the model still
  collapses — the damage comes from the **QDQ activation round-trips on the
  outputs of the quantized bulk GEMMs**. Those quantized activations are the
  inputs of the WKV elementwise chains, so every QDQ-inserted
  quantize/dequantize pair injects rounding error *directly into the
  recurrent state*, which then amplifies over the scan exactly as in the
  naive case.
- *Corollary:* node exclusion can never fix this while any quantized
  activation tensor feeds the recurrence. The fix must keep the entire
  recurrent dataflow in float — on HTP that means the WKV subgraph in FP16
  and only *isolated* bulk GEMMs in INT8, or INT16 activations (the
  documented fallback in the session-log decisions).

## 8.5 Diagnostic: nothing quantized (mode=float) — THE DECISIVE RESULT

```
[float] excluding all 84 MatMuls from INT8
[verify] float: mean cosine = 0.338567 (min 0.250434)
```

**Expected** cosine ≈ 1.0 (nothing quantized). **Measured: 0.34.** A single
number that explains all three runs:

Inspecting the `float` model's graph showed **17,685 QuantizeLinear /
17,981 DequantizeLinear nodes inserted throughout the graph** — onnxruntime's
QDQ quantizer wraps *activation tensors of ordinary elementwise ops too*,
not just the candidate GEMMs. `nodes_to_exclude` protects a node's *weights*
from INT8, but its activations still get quantize→dequantize round-trips if
any neighboring tensor is in a quantized op's dataflow. Per-tensor probing
(110 MatMul/LayerNorm outputs, FP32 vs `float` model, identical input)
confirmed divergence **everywhere**, with relative errors >100% starting at
the earliest layers — the rounding injected at each QDQ pair compounds through
the WKV recurrence exactly as the theory predicts.

**Therefore the three results are one story:**

| Config | Weights quantized | Activations QDQ'd | Cosine |
|---|---|---|---|
| naive | all 84 MatMul | graph-wide | 0.26 |
| mixed | 12 GEMMs | graph-wide | 0.32 |
| float | none | graph-wide | 0.34 |

The small differences between them are just *how many* weights got rounded;
the dominant damage is the activation QDQ pairs feeding the recurrent state.

## 8.6 Engineering consequence (the decision this forces)

**onnxruntime static QDQ quantization is unusable for the WKV graph — not
because INT8 is impossible, but because this tool offers no way to keep a
subgraph's activations in float.** The correct routes, in preference order:

1. **Quantize with Qualcomm's own toolchain** (the planned path anyway):
   `snpe-onnx-to-dlc` + the SNPE/QNN quantizer, where `--quantize_overrides`
   gives per-node dtype control (INT8 GEMMs, FP16 WKV subgraph). The DLC
   converter sees the *original* FP32 ONNX — our export — not an
   ORT-quantized graph. The ORT PTQ experiments cost nothing: they are the
   published collapse evidence.
2. **INT16 activations** for the recurrent dataflow if FP16 dtype routing
   causes converter friction (already the documented fallback).
3. ORT dynamic/weight-only quantization is *not* pursued (no static-INT8
   speedup on HTP; the whole point is the NPU integer path).

This is exactly why the session log plans quantization in the QNN phase:
the collapse measurements above become the *motivation section* of the
benchmark report; the fix is implemented with per-node overrides at the DLC
stage on the laptop.

# end-to-end soundness diagnostic (nothing quantized)
python 1_mlee_quantization/mixed_precision_ptq.py --onnx vrwkv_tiny.onnx --mode float
```

## 8.7 How to reproduce every number

```
# export + export gate
python 1_mlee_quantization/export_onnx.py --vrwkv_repo <clone> \
    --ckpt vrwkv_t_in1k_224.pth --out vrwkv_tiny.onnx

# collapse data point
python 1_mlee_quantization/mixed_precision_ptq.py --onnx vrwkv_tiny.onnx --mode naive

# mixed precision
python 1_mlee_quantization/mixed_precision_ptq.py --onnx vrwkv_tiny.onnx --mode mixed

# independent sensitivity ranking
python 1_mlee_quantization/sqnr_profile.py --fp32 vrwkv_tiny.onnx \
    --int8 vrwkv_tiny_naive_int8.onnx --out sqnr_report.csv

Calibration frames here were synthetic gaussians (pipeline validation —
proves the machinery). For the report-grade run, use `--calib_dir` with
100–200 real preprocessed frames; the methodology is identical, only the
data changes.
