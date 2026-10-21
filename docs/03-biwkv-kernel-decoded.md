# 3. The Bi-WKV Kernel, Decoded

This documents how the *actual shipped implementation* computes Bi-WKV — the
CUDA chunked parallel scan in
`Vision-RWKV/classification/mmcls_custom/models/backbones/cuda_new/` — and how
`1_mlee_quantization/bi_wkv_torch.py` transcribes it exactly, in pure torch,
so the model can be exported on a CPU-only machine.

## Why the naive recurrence can't be parallelized

The recurrence `a_t = a_{t-1}·e^{-w} + e^{k_t}v_t` is inherently sequential:
token t needs the state after token t−1. A GPU (or an NPU) wants thousands of
independent work items. The naive fix — one thread walks the sequence — is
200 serial steps of tiny work; hopeless.

## The chunked parallel scan

The kernel's trick: **precompute every token's own "private" state in
parallel, then merge.** The sequence (T = 196 tokens at 224²/16²) is split
into chunks of `TOKEN_SPLIT = 32`.

**Loop 1 — per-chunk private states (parallel over chunks).** Each chunk
computes what its state would be if the sequence *started* at the chunk:
a forward pass accumulating `a, b` with decay `e^{-w·l}` (l = index within
the chunk), and a reverse pass accumulating with decay `e^{-w·(l+1)}` anchored
just past the chunk end. The exponentials are kept in **log space**: the
kernel tracks running maxima (`o1`, `o2` for the two directions, `no` for the
combined) so every `exp()` argument is ≤ 0 — this is the *log-space
stabilization* that prevents overflow when `k` values are large. States are
stored as value+exponent pairs; `MAX_EXP = 80` clamps the worst case.

**Loop 2 & 3 — the merge.** For the *backward* direction, thread `t` (in
chunk c) needs the accumulated reverse state over all chunks **after** its
own… merged chunk-by-chunk with decay `e^{-w·(t−i−1)}`. Crucially, the
kernel **discards** the thread's own chunk's loop-1 reverse state and rebuilds
it from the merged neighbors (the loop-2 merge covers chunks `0..t−1` with
exponent weights `(t−i−1)·w`); this is what makes each thread's view exactly
the "true" bidirectional recurrence, not an approximation. Loop 3 does the
mirror for the forward direction, merging chunks `t..31` with `e^{-w·(i−t)}`.

**Output loop.** With forward state `(c, d, e1)` and reverse state `(a, b,
e2)` (values + exponents), plus the own-token contribution `(e3, w)`:

```
y = (c·e1 + a·e2 + e3·v) / (d·e1 + b·e2 + e3 + ε)
```

then the reverse state is updated for the next token (`no = max(o2−w, k)`, …)
and the forward state likewise. The result is mathematically identical to the
sequential recurrence — the scan is a *reassociation* of the same sum, valid
because the merge weights are exactly the decay factors.

T = 196 → `_T = ceil(196/32) = 7` interior positions, 28 full chunks of 7
rows (each chunk is 7 tokens in this token-per-column layout); chunks 28–31
are padding (zero states, exponents −1e38). The 196-token output is the first
196 columns of the computed (padded) grid.

## The pure-torch transcription (`bi_wkv_torch.py`)

The CUDA kernel is a 4-deep-nested loop nest over (batch, channel, chunk,
token). The transcription keeps the *exact* operation order and the exact
exponent bookkeeping but **vectorizes over chunks and channels**: states are
tensors of shape `(TOKEN_SPLIT, B, C)`, the 7-token inner loops are 7
vectorized steps with masks, and the 32-chunk merge loops are 32 vectorized
steps. Where the CUDA kernel branches on `if (t == i)`, torch uses masks and
`Where` — which is what makes it traceable by ONNX export (no data-dependent
Python control flow; loop trip counts are compile-time constants).

Design constants mirrored from the kernel: `MIN = −1e38` (exponent sentinel),
`EPS = 1e−6` (denominator floor), `TOKEN_SPLIT = 32`, and the self-token
exponent clamp `max(…, 80)` which is a no-op for all valid chunks (the own
token's `k` is always ≤ the running max `o3`).

## Why this matters for the project

1. **CPU-only export** — no CUDA, no 4050, no 780M/ROCm needed anywhere in
   the pipeline. (Cross-validation against the real CUDA kernel on the 4050 is
   optional polish via `validate_wkv()`.)
2. **Exportable graph** — the transcription emits ~30k primitive ONNX ops
   (Exp/Mul/Sub/Where/Max…), unrolled, fixed-shape: exactly what a hardware
   compiler needs.
3. **Numerical provenance** — because the transcription reproduces the
   kernel's log-space stabilization, the exported model inherits the same
   overflow safety, which naive "pretty" WKV rewrites do not.

Verification: ORT-vs-torch cosine 1.000000 on the exported graph (doc 4).
