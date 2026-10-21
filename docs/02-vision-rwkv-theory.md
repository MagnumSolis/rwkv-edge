# 2. Vision-RWKV Theory

## The problem with attention

A transformer computes attention between every pair of tokens. For an image
cut into N patches, the attention matrix is N×N, so compute and memory grow
as **O(N²)**. A 224×224 image with 16×16 patches has N = 196 tokens — fine —
but the quadratic wall is why vision transformers are expensive at higher
resolutions and on small chips:

Attention(Q, K, V) = Softmax(QKᵀ / √d_k) · V

The N×N matrix comes from QKᵀ. Every token must "meet" every other token
once. RWKV's insight: you can give every token a view of *all* other tokens
without ever materializing that matrix.

## The WKV recurrence

RWKV replaces the attention matrix with a **running summary of the past**.
Each channel keeps two scalar accumulators, `a` (a value-weighted numerator)
and `b` (a normalizing denominator), updated token by token:

```
a_t = a_{t-1} · e^{-w} + e^{k_t} · v_t
b_t = b_{t-1} · e^{-w} + e^{k_t}
wkv_t = (a_{t-1}·e^{-w} + e^{u+k_t}·v_t) / (b_{t-1}·e^{-w} + e^{u+k_t})
```

Interpretation:

- `w` — a learned **decay** per channel. Think of it as an RC filter's time
  constant: each past contribution fades as `e^{-w·(age)}`. Big `w` = short
  memory, small `w` = long memory.
- `k_t` — a learned **salience** score (how strongly this token writes into
  the state). `v_t` — the content it writes.
- `u` — a learned **bonus for the current token**, letting the model weigh
  "right now" separately from "history".
- The denominator `b` plays softmax's role: it normalizes the weighted mean,
  which is why `wkv_t` stays bounded no matter how long the sequence runs.

Compare with softmax attention: softmax also computes a normalized weighted
sum of values, but over an explicit N×N set of pairwise scores. WKV computes
the same *kind* of quantity through a **linear recurrence** — so processing N
tokens costs O(N·D), not O(N²·D). That single change is the whole foundation:
it is what makes an attention-quality backbone fit an NPU.

The block output gates the WKV result with a *receptance*:

```
Y_t = r_t ⊙ wkv_t,   r_t = σ(X·W_r)
```

σ is the sigmoid — a 0..1 "how much do I accept" gate per channel. This gives
the network content-based control with no extra sequence cost.

## Bi-WKV: WKV for images

Text is causal (token 5 cannot see token 6). Images are not: a patch in the
middle depends on neighbors in *all directions*. Vision-RWKV therefore runs
**two scans in parallel** — forward (index 1→N) and backward (N→1) — and sums:

```
wkv_t = wkv_t^forward + wkv_t^backward
```

Every patch now sees the whole image through two O(N) sweeps, both directions,
at zero attention cost. (In the CUDA kernel this bidirectionality is what the
"bi" in `bi_wkv_cuda_forward` means; see doc 3.)

## Q-Shift: restoring 2D neighborhood

Flattening a 224×224 image into a 196-token 1D sequence destroys adjacency:
two vertically adjacent patches are 14 indices apart in the scan. Before the
R/K/V projections, Q-Shift splits the feature channels into four groups and
shifts each group one pixel in the raster — up, down, left, right:

```
X[:, :C/4]   shifted down   (pulls from the row above)
X[:, C/4:C/2] shifted up
X[:, C/2:3C/4] shifted right
X[:, 3C/4:]  shifted left
```

So every token already carries raw features from its four 2D neighbors before
the linear scan even starts. The WKV scan then handles *long-range* context
and Q-Shift handles *local* context — the two together compensate for what
the 2D→1D flattening lost.

## The full block (VRWKV-Tiny, depth 12, embed 192)

Each of the 12 blocks runs a **spatial-mix** (Q-Shift → R,K,V projections →
Bi-WKV → receptance gating, with residual) followed by a **channel-mix**
(a shifted gated FFN: `out = r' ⊙ (W_v · (r'⊙x)² · W_u)`-style gating —
receptance again, cheap elementwise nonlinearity instead of attention).
LayerNorm keeps activations in a stable range — which matters enormously for
quantization (doc 5).

## Why this architecture for the edge

1. **Linear complexity** — NPU cost scales with resolution linearly.
2. **Fixed-shape inner loops** — the scan is a chain of elementwise ops and
   small GEMMs, no dynamic control flow after unrolling → exportable.
3. **State = signal processing** — the recurrence reads like an IIR filter
   chain, which is exactly the "signal processing not image classification"
   paradigm the sensor is built on, and it is what HOFAR later hooks into.
