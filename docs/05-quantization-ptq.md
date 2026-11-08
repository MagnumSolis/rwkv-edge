# 5. Quantization & PTQ

## The math of INT8

Quantization maps a float `x ∈ [α, β]` to an 8-bit integer by a linear map:

```
q  = clip(round(x / S) + Z, q_min, q_max)     (quantize)
x̂  = S · (q − Z)                             (dequantize)
```

- `S` — the **scale** (one float per tensor or per channel)
- `Z` — the **zero-point**: the integer that represents 0.0

Two flavors:

- **Symmetric** (Z = 0): the range is centered `[−α, α]`. Hardware loves it:
  the MAC (multiply-accumulate) becomes `Σ q_w·q_x` scaled by `S_w·S_x` with
  no offset cross-terms. Used for weights (which are naturally zero-centered).
- **Asymmetric** (Z ≠ 0): for skewed ranges like ReLU outputs (all ≥ 0);
  costs a few extra integer ops.

An INT8 tensor has 256 levels; float32 has ~2³². Quantization is therefore
lossy — the art is choosing S so the *important* values keep enough levels.

## Static PTQ and calibration

Post-training quantization means: **no retraining** — we take the trained
FP32 model and retrofit integers. In *static* PTQ both weights and
activations are quantized offline, so the runtime is pure integer math (the
fastest possible on an NPU). But activation scales can't be known from
weights alone — we must **calibrate**: run 100–200 representative inputs
through the FP32 model and record each activation tensor's range, then pick
S (MinMax, or histogram/KL which trades off outliers vs resolution).

Our pipeline (`mixed_precision_ptq.py`) uses MinMax with per-channel weight
scales (each output channel of a GEMM gets its own scale — tighter fit for
the 192-dim projections). Calibration frames can be synthetic gaussians
(pipeline validation, what runs in CI-like smoke tests) or a `--calib_dir`
of real preprocessed frames for the actual benchmark.

## Why recurrent states break naive INT8

In a feed-forward net, quantization noise is local: each tensor's error
affects only downstream tensors, bounded by the graph depth. Vision-RWKV
has a **loop**: `a_t = a_{t-1}·e^{-w} + e^{k_t}·v_t`. The state at token 196
is built from 195 previous additions. If each step's state is rounded to
8 bits, the rounding error ε_t feeds back:

```
a_t = (a_{t-1} + ε_{t-1})·e^{-w} + …  →  error accumulates across the scan
```

Three compounding problems:

1. **Iterative drift** — errors don't cancel; they compound over the scan.
2. **Dynamic range** — the same state tensor must represent decayed sums
   near 0 and `e^{k}` spikes near 80; 256 levels can't span that well.
3. **Ratios** — the WKV output is `a/b`; small relative errors in numerator
   and denominator divide into large output error.

This is the project's central claim — *standard PTQ collapses on recurrent
state-space models* — and the reason the pipeline measures the collapse
first (naive full-INT8) rather than assuming it.

## The mixed-precision strategy

Split the model by role:

- **Bulk GEMMs → INT8.** The R/K/V projections and FFN matrices hold ~90% of
  the parameters and nearly all the FLOPs. Integer MACs here give the speed
  and the ~75% memory cut.
- **The WKV subgraph → float.** The elementwise Exp/Mul/Add/Div chain that
  forms the state stays FP16/FP32. Elementwise ops are bandwidth-bound and
  cheap; keeping them in float costs almost nothing in latency but preserves
  the recurrence's numerics.

## Evidence-driven exclusion: SQNR

Which nodes to exclude is a measurement, not a guess
(`sqnr_profile.py`): augment the graph to expose every MatMul's output, run
identical inputs through FP32 and INT8, and compute per-layer

```
SQNR_dB = 10·log10( Σx² / Σ(x − x̂)² )
```

(signal power over noise power — the standard engineering figure of merit
for quantization fidelity). Nodes ranking worst are added to the
`nodes_to_exclude` list. In `mixed_precision_ptq.py --mode mixed`, the
heuristic seed is: any MatMul whose input descends from the WKV elementwise
chain (Exp/Where/Max/ScatterND producers) is excluded — those are the
projections consuming the recurrent state; the SQNR report refines the list.

## Gates

| Gate | Threshold | Why |
|------|-----------|-----|
| Export fidelity | cosine ≥ 0.9999 (torch vs ORT) | the graph must *be* the model |
| PTQ fidelity | cosine ≥ 0.98 (FP32 vs INT8) | semantic vector survives quantization |
| Memory | ~110 MB → ~28 MB | INT8 weights ≈ 4× smaller |
| Latency | 16–25 ms/frame on Hexagon v81 | the semester contract (doc 7) |

Naive-INT8's expected *failure* (cosine well below 0.98) is itself a result:
it is the collapse data point that motivates the mixed-precision design in
the report to Prof. Vyas.
