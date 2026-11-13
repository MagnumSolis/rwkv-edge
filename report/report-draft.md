# Mixed-Precision Vision-RWKV on a Smartphone NPU: Precision Saves Accuracy, Op Count Decides Latency

<!--
Draft for the MLEE report template (MLEE_Project_Report_Template.docx). The section
numbering follows the template exactly so the text can be pasted section by section.
Source of truth for every number: docs/14-final-results.md (section noted inline as
[d14 §n]). Dispatch arithmetic and protocol details: docs/10-device-results.md [d10].
Placeholders to fill before submission: [TEAM ID], [STUDENT IDS], [COURSE TITLE],
[DATE], [ROLES]. Delete this comment block when transferring.
-->

| Field | Value |
|---|---|
| Course | MLEE: [COURSE TITLE], Semester I, 2026-27 |
| Team ID | [TEAM ID] |
| Team members | Aditya Pradhan ([STUDENT ID]); Lakshit Tanwar ([STUDENT ID]) |
| Instructor | Prof. Ritesh Vyas |
| Date of submission | [DATE] (deadline 20 November 2026) |
| Code / data link | https://github.com/MagnumSolis/rwkv-edge (private; access on request) |

## Abstract

Linear-complexity vision backbones such as Vision-RWKV are attractive for on-device video
analysis, but their recurrent core is hostile to integer quantization. We exported
Vision-RWKV-Tiny, reformulated its bidirectional WKV scan as chunked prefix sums, quantized
it with post-training quantization, and measured it bare-metal on the Hexagon v81 NPU of a
OnePlus 15R through headless ADB. Naive INT8 collapses the recurrent state (cosine similarity
vs FP32 of 0.283 on the unrolled graph and 0.063 on the cumsum graph). Keeping all activations
at 16 bits with INT8 weights restores cosine 0.9968 on the device, above the 0.98 gate, at
7.78 MB versus the 52.4 MB FP32 baseline (−85%). The cumsum reformulation cut the op count
from 23,007 to 2,288 and latency from 521.0 ms to 64.5 ms per frame (8.1×). The 16 to 25 ms
latency target was missed; per-layer profiling shows the residual is per-op dispatch overhead,
not arithmetic. Precision allocation decides accuracy; op count decides latency.

**Keywords:** Vision-RWKV, post-training quantization, mixed precision, Hexagon NPU, edge inference

## 1. Introduction

**Context and motivation.** Video understanding on a phone, for example checking camera
input as it is captured, needs a vision backbone that runs on the phone's neural processing
unit (NPU) rather than in the cloud. Vision Transformers scale quadratically with the number
of image patches because every patch attends to every other patch. Vision-RWKV [1] replaces
attention with a linear recurrence, so its cost grows as O(N) in the number of patches, which
makes it a natural candidate for a power-limited mobile accelerator. Mobile NPUs, however, are
integer machines: they are fastest and most memory-efficient with 8-bit or 16-bit fixed-point
arithmetic. Running a recurrent vision model on them therefore requires quantization, and the
RWKV family is known to break under standard post-training quantization (PTQ) [2]. The
backbone also serves as the feature extractor for a planned Semester-2 trajectory head trained
with the second-order supervision idea of HOFAR [3].

**Problem statement.** Given the pretrained Vision-RWKV-Tiny backbone (input: one RGB frame of
224×224×3; output: the 192×14×14 per-patch feature map before pooling), produce a quantized
model that runs entirely on the Hexagon HTP v81 NPU of a OnePlus 15R (Snapdragon 8 Gen 5,
SM8845) and whose output stays close to the FP32 model, while reducing memory and latency.

**Objectives.** The targets were fixed in October 2026:

- Accuracy: cosine similarity between quantized and FP32 feature maps, measured from device
  outputs, of at least 0.98.
- Memory: about 75% reduction of the deployed model size.
- Latency: 16 to 25 ms per frame (25 ms contract, 16.6 ms stretch for 60 fps).

**Contributions.** (i) A measured on-device demonstration that naive INT8 collapses the
Vision-RWKV recurrence and that 16-bit activation precision restores it; (ii) a graph
reformulation of the Bi-WKV scan as chunked cumulative sums that reduces op count 10× and
latency 8.1× with bit-exact output; (iii) a diagnosis that the remaining latency is
dispatch-bound; (iv) a set of reproducible toolchain findings for QAIRT 2.51 on HTP v81.

**Report organisation.** Section 2 reviews the RWKV recurrence and why it resists
quantization. Section 3 describes the export, reformulation, quantization, deployment and
benchmarking pipeline. Section 4 presents the six measured variants and discusses accuracy,
memory and latency. Section 5 concludes and outlines Semester-2 work.

## 2. Background

### 2.1 Theoretical Preliminaries

Vision-RWKV flattens the 14×14 grid of 16×16 patches into a sequence of N = 196 tokens. Its
token-mixing kernel, WKV, can be read as note-passing: each patch receives a running note from
the previous patch, lets the old content fade by a learned per-channel decay w, adds its own
evidence, and passes the note on. In one direction the note is a pair of accumulators:

    a_t = e^(−w) · a_(t−1) + e^(k_t)              (1)
    b_t = e^(−w) · b_(t−1) + e^(k_t) · v_t        (2)
    out_t = b_t / a_t                              (3)

where k_t and v_t are the key and value projections of patch t. Each step costs O(1), so a
frame costs O(N). Bi-WKV runs this relay in both directions and merges the results, and a
Q-shift operation mixes neighbouring patches before each block [1]. Because the decay is
fixed at inference time, equations (1) and (2) are exponentially weighted prefix sums, a fact
Section 3.3 exploits.

**Quantization.** PTQ maps FP32 tensors to b-bit integers with a scale and offset estimated
from calibration data. The rounding step is Δ = range / (2^b − 1), so INT16 has a step
about 257× finer than INT8 over the same range.

### 2.2 Related Work

*From attention to linear recurrence.* Vision Transformers [4] made attention the standard
token mixer for images, at quadratic cost in the number of patches. RWKV [5] showed that a
linear recurrence with learned decay can match Transformer quality in language models while
running as an RNN at inference. Vision-RWKV [1] carries this to images with bidirectional
scanning and Q-shift, matching ViT-class accuracy at linear cost; it is the backbone studied here.

*Integer quantization for accelerators.* Integer-arithmetic-only inference [6] established
the affine scale and zero-point scheme that mobile NPUs execute, and the quantization white
paper of Nagel et al. [7] systematised PTQ practice: per-channel weights, calibration-based
activation ranges, and mixed bit-widths for sensitive layers. Our mixed-precision choice follows
that last idea, applied to the recurrent dataflow.

*Quantizing RWKV.* RWKVQuant [2] documents that standard PTQ methods that work for
Transformers degrade sharply on the RWKV family, and proposes a hybrid of scalar and vector
quantization. It targets language models on GPUs; it does not address vision models or
integer NPU execution.

*High-order supervision.* HOFAR [3] is an image-generation method that augments flow-based
autoregressive transformers with high-order (acceleration-level) supervision. It is not a
detection method; we use only its second-order supervision idea, for the Semester-2 head.

### 2.3 Gap and Motivation

Published quantization work on RWKV reports host or GPU accuracy, which our own experiments
show can be misleading (Section 4.3). We found no measured integer deployment of a recurrent
vision backbone on a phone NPU. This project therefore asks a narrow, testable question: which
precision allocation keeps the Vision-RWKV recurrence intact when executed on the real
accelerator, and what limits its latency there?

## 3. Methodology

### 3.1 Overall Approach

Figure 1 shows the pipeline. On the host, the model is exported to ONNX, its Bi-WKV scan is
reformulated as chunked cumulative sums, and the graph is converted and quantized with the
Qualcomm AI Runtime (QAIRT) SDK [8]. On the phone, the model runs on the Hexagon NPU through the
SNPE runtime, driven headless over ADB, and every output is pulled back for comparison with the
host FP32 reference.

![Figure 1](../figs/pipeline.png)

*Figure 1: Pipeline. Host-side graph work (blue): export, reformulation, quantization.
Device-side measurement (orange): SNPE-HTP deployment and headless ADB benchmarking.*

### 3.2 Data and Preprocessing

No training is performed; data is used for calibration and evaluation only [d10].

- **Source:** the ImageNet-1k validation set in a 256×256 repack [9], the same domain as the
  pretrained weights (ImageNet Terms of Access, non-commercial research).
- **Calibration set:** 200 frames sampled at stride 250 across the class-sorted split (181 classes).
- **Benchmark set:** 50 held-out frames at offset 125, stride 1000 (48 classes), disjoint from
  the calibration set.
- **Preprocessing:** the pretrained model's test pipeline: resize short edge to 256 (bicubic),
  centre-crop 224, normalise with RGB mean (123.675, 116.28, 103.53) and std (58.395, 57.12,
  57.375), stored as raw little-endian float32 tensors. The cumsum-graph DLC expects NHWC
  [1,224,224,3] input (Section 4.3).
- The three unrolled-graph rows of Table 2 were measured earlier with seeded noise inputs [d14 §2].

### 3.3 Model and Algorithm Design

**Export.** Vision-RWKV-Tiny (embedding 192, depth 12, patch 16) was loaded from the
pretrained ImageNet-1k checkpoint, its classification head replaced by identity, and exported as
a static ONNX graph (opset 18) at 1×3×224×224. The Bi-WKV custom CUDA op was rewritten in pure
PyTorch and unrolled into primitive ops: 23,007 ops, torch vs ONNX cosine 1.000000.

**Cumsum reformulation.** Since equations (1) and (2) are exponentially weighted prefix sums,
the 196-step sequential scan per block can be computed with cumulative sums. We split the
sequence into chunks of 16, compute within-chunk cumulative sums, and carry state across chunk
boundaries with renormalization to keep exponentials in range. This collapses the scan to
about 85 vectorised ops per block and the whole graph from 23,007 to 2,288 ops [d14 §4]. A
bit-exact gate (10-input cosine ≥ 0.99999) guards every graph edit, including the removal of
24 no-op ScatterND nodes whose zero-extent tensors break the DLC deserializer [d14 §5].

**Mixed-precision PTQ.** The baseline is naive INT8 (8-bit weights and activations). The
proposed configuration keeps INT8 weights for the dense projections and raises every
activation to 16 bits, so the recurrent accumulators a and b never pass through an 8-bit
checkpoint. Overrides are embedded at conversion time and applied by the QAIRT quantizer with
32-bit biases, calibrated on the 200 real frames [d10]. The planned layer-wise SQNR sensitivity
search was not needed because this configuration passed the gate directly.

### 3.4 Implementation and Experimental Setup

*Table 1: Key settings.*

| Parameter | Value / Description |
|---|---|
| Model | Vision-RWKV-Tiny, ImageNet-1k pretrained, head stripped, input 224×224×3 |
| Graphs | unrolled (23,007 ops); chunk-16 cumsum (2,288 ops) |
| Quantization | naive INT8; mixed INT16 activations / INT8 weights (32-bit bias) |
| Calibration | 200 ImageNet-1k val frames (181 classes) |
| Benchmark | 50 held-out ImageNet-1k val frames per variant |
| Host tools | Ubuntu 24.04, PyTorch, ONNX, onnxruntime 1.19.2, Qualcomm QAIRT 2.51 |
| Device | OnePlus 15R, Snapdragon 8 Gen 5 (SM8845), Hexagon HTP v81, 8 MB VTCM |
| Runtime | SNPE, `snpe-net-run --use_dsp`, high-performance profile |

The QNN context-binary route (`qnn-net-run --retrieve_context`) crashed the DSP on every
quantized graph, even a one-MatMul synthetic, while SNPE ran the same DLCs correctly, so all
reported rows use SNPE [d14 §5].

### 3.5 Evaluation Metrics

- **Cosine similarity** between the device output and the host FP32 reference on the same
  input, averaged over the 50 benchmark frames (minimum also reported). It measures fidelity
  of the 192×14×14 feature map, which is what downstream heads consume. Only device outputs
  count: host execution of quantized DLCs runs dequantized floats and overstates accuracy.
- **Latency:** mean, p50 and p99 inference time per frame over 50 frames, as reported by the
  SNPE runtime.
- **Memory:** size of the deployed DLC container.

## 4. Results and Discussion

### 4.1 Quantitative Results

Table 2 lists all six measured variants [d14 §2]. The baseline is the FP32 unrolled graph.

*Table 2: All variants measured on the Hexagon v81 NPU (50 frames each).*

| Variant | Graph | Ops | Cosine vs FP32 | Latency mean / p50 / p99 (ms) | DLC size |
|---|---|---|---|---|---|
| FP32 (baseline) | unrolled | 23,007 | 0.999993 | 521.0 / 519.5 / 539.2 | 52.4 MB |
| naive INT8 | unrolled | 23,007 | 0.283 (collapsed) | 476.9 / 477.1 / 494.9 | 20.9 MB |
| mixed INT16+clip | unrolled | 23,007 | 0.316 (invalid, 8-bit flavor) | 526.9 / 527.0 / 533.9 | 25.7 MB |
| FP32 | cumsum | 2,288 | 0.999995 (min 0.99998) | 64.5 / 65.4 / 88.3 | 26.0 MB |
| naive INT8 | cumsum | 2,288 | 0.063 (collapsed) | 56.8 / 59.9 / 81.4 | 7.57 MB |
| **mixed INT16/INT8** | cumsum | 2,288 | **0.9968 (min 0.9865)** | 118.2 / 118.4 / 150.5 | **7.78 MB** |

*Table 3: Gate scorecard [d14 §7].*

| Gate | Target | Result |
|---|---|---|
| NPU execution (headless ADB) | real silicon | Achieved |
| Cosine, quantized, on-device | ≥ 0.98 | Pass: 0.9968 |
| Memory reduction | about 75% | Exceeded: −85% (7.78 MB vs 52.4 MB) |
| Latency | 16 to 25 ms | Miss: 64.5 ms (cause identified) |

### 4.2 Qualitative Results and Visualisations

![Figure 2](../figs/cosine.png)

*Figure 2: On-device cosine similarity vs FP32. Both naive INT8 variants collapse far below
the 0.98 gate; the mixed INT16/INT8 cumsum model passes at 0.9968.*

![Figure 3](../figs/pareto.png)

*Figure 3: Latency vs DLC size, with cosine labels. No single variant is best on both axes.
The FP32 cumsum model is the speed-optimal deployment point (64.5 ms, 26.0 MB); the mixed
INT16/INT8 cumsum model is the memory-optimal point (118.2 ms, 7.78 MB, cosine 0.9968).*

### 4.3 Discussion

**Accuracy: the recurrence needs precision allocation, not INT8 avoidance.** Naive INT8
collapses on both graph forms (0.283 and 0.063). The accumulators in equations (1) and (2)
sum many small terms, and each rounding error is carried forward through all 196 steps; the
division in (3) then amplifies errors in a small denominator. Raising activations to 16 bits
while keeping weights at 8 bits restores cosine 0.9968 at 7.78 MB. The collapse severity also
depends on how the scan is written as a graph: prefix sums amplify the 8-bit step size (0.063
vs 0.283), yet the chunked renormalization makes the cumsum graph more robust at 16 bits
[d14 §3].

**Memory: quantization delivers the memory target, not latency.** The mixed model is −85%
against the FP32 baseline. On this SDK, however, it is 1.8× slower than the FP32 cumsum graph
(118.2 vs 64.5 ms): the SNPE HTP runtime offers only an 8-bit DSP flavor, and 16-bit
activations execute through a less efficient path inside it [d10]. The two cumsum models are
therefore two deployment points of one model, chosen by whether the application is
latency-limited or memory-limited.

**Latency: dispatch-bound, not compute-bound.** A restaurant analogy fits the profile. The
kitchen (the HTP vector units) cooks each dish quickly, but every dish needs a waiter trip,
and each op pays a fixed dispatch toll of about 21 µs. Per-layer profiling of the unrolled
graph found no layer above 0.1% of runtime [d14 §4]. On the cumsum graph, 2,288 ops × 21 µs ≈
48 ms of the 64.5 ms is dispatch [d10]. Cheaper ingredients (lower precision) do not shorten
the walk: precision changes moved latency by at most 12%, while cutting ops 10× bought 8.1×.
The largest remaining group is the Q-shift Slice/Transpose chains, about 900 ops costing about
19 ms [d10].

**Strengths.** All numbers are measured on the target silicon with held-out real frames; every
graph edit is gated bit-exact; the accuracy gate was passed without a per-layer search.

**Weaknesses.** The latency target was missed by a factor of about 2.6 (64.5 vs 25 ms). The
quantized model does not yet help speed on this runtime.

**Threats to validity.** (a) Cosine to the FP32 feature map measures fidelity, not task
accuracy; ImageNet top-1 through the stripped classifier head was not measured on the device.
(b) The unrolled rows used seeded noise inputs and the cumsum rows real frames [d14 §2], so
comparisons are like-for-like only within a graph form. (c) Host emulation is unreliable: host
QNN runs of naive INT8 scored 0.994 because the CPU executes dequantized floats, and
onnxruntime scored 0.34 with nothing quantized because of QDQ round-trips [d14 §3]; only device
outputs are reported. (d) Findings are specific to QAIRT 2.51 on HTP v81, including three
toolchain defects we worked around: silent NHWC transposition of cumsum-graph I/O, fp16
exp(−inf) returning e^(−1) instead of 0 (masks pad with a finite −30), and unbuildable FP16
mixed precision [d14 §5]. (e) 50 benchmark frames per variant; the minimum cosine (0.9865) is
reported alongside the mean.

## 5. Conclusion

We quantized Vision-RWKV-Tiny and ran it bare-metal on the Hexagon v81 NPU of a OnePlus 15R.
Naive INT8 collapses the WKV recurrence on the device (cosine 0.283 and 0.063); 16-bit
activations with INT8 weights restore cosine 0.9968, passing the 0.98 gate, and cut the
deployed size by 85% to 7.78 MB. A chunked-cumsum reformulation of the Bi-WKV scan reduced
the graph from 23,007 to 2,288 ops and latency from 521.0 to 64.5 ms per frame, but the 16
to 25 ms target was missed because the graph is dispatch-bound. The broader finding is that
on HTP-class NPUs precision allocation decides accuracy and op count decides latency.

**Limitations and future work (Semester 2), in order:**

1. Fold the Q-shift into the scan (Tier-2 fusion), removing about 900 ops; target below 25 ms.
2. A fused WKV custom HTP op (Tier-3) if Tier-2 is not enough.
3. Re-test 16-bit runtime flavors on a newer QAIRT so the quantized model also wins on speed.
4. Consume the validated feature stream with a trajectory physics head trained with the
   second-order supervision idea of HOFAR [3], and an rPPG physiology head.

### Acknowledgements

We thank Prof. Ritesh Vyas for supervising the project.

## References

[1] Y. Duan, W. Wang, Z. Chen, X. Zhu, L. Lu, T. Lu, Y. Qiao, H. Li, J. Dai, and W. Wang,
"Vision-RWKV: Efficient and scalable visual perception with RWKV-like architectures," in
*Proc. Int. Conf. Learn. Represent. (ICLR)*, 2025, arXiv:2403.02308.

[2] C. Xu, Y. Yue, Z. Xu, X. Hu, J. Yu, Z. Chen, S. Zhou, Z. Yuan, and D. Yang, "RWKVQuant:
Quantizing the RWKV family with proxy guided hybrid of scalar and vector quantization,"
arXiv:2505.03803, 2025.

[3] Y. Liang, Z. Sha, Z. Shi, Z. Song, and M. Wan, "HOFAR: High-order augmentation of flow
autoregressive transformers," arXiv:2503.08032, 2025.

[4] A. Dosovitskiy et al., "An image is worth 16x16 words: Transformers for image recognition
at scale," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2021.

[5] B. Peng et al., "RWKV: Reinventing RNNs for the Transformer era," in *Findings of the Assoc.
Comput. Linguistics: EMNLP*, 2023, pp. 14048-14077.

[6] B. Jacob et al., "Quantization and training of neural networks for efficient
integer-arithmetic-only inference," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit.
(CVPR)*, 2018, pp. 2704-2713.

[7] M. Nagel, M. Fournarakis, R. A. Amjad, Y. Bondarenko, M. van Baalen, and T. Blankevoort,
"A white paper on neural network quantization," arXiv:2106.08295, 2021.

[8] Qualcomm Technologies, Inc., "Qualcomm AI Runtime (QAIRT) SDK, version 2.51.0.260929,"
2026.

[9] "imagenet-1k-256x256," Hugging Face dataset benjamin-paine/imagenet-1k-256x256 (validation
split), a 256×256 repack of the ImageNet-1k validation set, ImageNet Terms of Access.

## Annex A: Team Contributions

[ROLES] Fill in who did what for the project, the report and the poster. The template asks
for one row per member:

| Team member | Contribution | Report / Poster |
|---|---|---|
| Aditya Pradhan | [ROLES] | [ROLES] |
| Lakshit Tanwar | [ROLES] | [ROLES] |
