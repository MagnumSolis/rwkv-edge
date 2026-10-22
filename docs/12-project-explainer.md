# 12. The Whole Project, From Scratch — A Complete Explainer

Written for a team member (or supervisor) who wants to understand EVERYTHING:
what we are building, why, how each piece works, what has been done, what
went wrong, and what remains. No prerequisites beyond basic deep-learning
vocabulary. Read top to bottom; skim the tables when in a hurry.

---

## 1. The product vision (why this project exists)

**Goal:** a real-time AI-video / deepfake detector that runs entirely on a
smartphone — no cloud, no server. The phone's camera feed goes in; a
verdict ("real" / "manipulated", plus later a physiology-based confidence)
comes out, frame after frame, fast enough for live use.

**The hardware:** OnePlus 15R, Snapdragon 8 Gen 5. Its key component for
us is the **Hexagon NPU** — a dedicated neural-network accelerator with
its own memory system, separate from the phone's CPU/GPU. Code that runs
on it consumes a fraction of the battery a CPU would need. The specific
silicon: SoC **SM8845**, Hexagon architecture **v81** (Qualcomm's model
number for this NPU generation is "socModel 97"), with **8 MB of VTCM**
(the NPU's fast on-chip scratchpad memory).

**The three-model architecture** (doc 1):
1. **Vision-RWKV sensor** (this project): the image backbone that extracts
   features from every video frame. Chosen because it's *linear-cost*
   (see §2), making it the only modern backbone class with a credible
   path to 60 fps on a phone NPU.
2. **HOFAR** (Semester 2): a physics engine that looks at *trajectories* —
   how faces/objects move over time — and flags motion that violates
   physics (deepfakes often get this wrong).
3. **rPPG physiology head** (parallel track): detects the *pulse* signal
   in face videos (tiny periodic color changes from blood flow). Real
   faces have it; many generated ones don't. Ensemble evidence only.

**This semester's deliverable:** get the Vision-RWKV sensor quantized
(compressed) and running bare-metal on the Hexagon NPU with a measured
benchmark report: **16–25 ms per frame** (the 25 ms is the contractual
"real-time" bound; 16.6 ms = 60 fps is the stretch goal), **~75% smaller**
model memory, and quantized output that still matches the original
(**cosine similarity ≥ 0.98**). Deliverable owner: Prof. Ritesh Vyas.

---

## 2. The model: why Vision-RWKV, in plain language

### 2.1 The problem with attention

A ViT (Vision Transformer) uses **self-attention**: every image patch
compares itself with every other patch. With N patches that's N×N
comparisons — cost grows **quadratically** (O(N²)). A phone NPU with 8 MB
of fast memory simply cannot run a useful ViT in real time at this
resolution; the attention matrix alone blows the budget.

### 2.2 The RWKV idea (doc 2)

RWKV replaces attention with a **recurrence**: as you process patch after
patch, you keep two running summaries of everything seen so far — think of
them as *accumulators*:

- `a_t` — a denominator accumulator ("how much total evidence is here")
- `b_t` — a numerator accumulator ("what is the total weighted value")

Each new patch t updates them:

```
a_t = decay·a_{t-1} + k_t          (old evidence decays; new keys add)
b_t = decay·b_{t-1} + k_t·v_t      (values, weighted by keys)
output_t = b_t / a_t               (normalize and emit)
```

The `decay` factor is a *fixed number per channel* (learned during
training, frozen at inference). Old patches fade exponentially; every
step is O(1). Total cost for N patches: **O(N) — linear**. That is the
whole trick: attention replaced by a leaky running average.

This recurrence is called the **WKV kernel**. Its steps are just
multiply/add/divide (elementwise) — but chained: patch t's output depends
on patch t-1's state.

### 2.3 Bi-WKV and Q-Shift (docs 2–3)

Images aren't sequences, so Vision-RWKV:
- flattens the 14×14 patch grid into a sequence,
- runs WKV **in both directions** (left→right AND right→left) and merges —
  "Bi-WKV",
- shifts half the channels cyclically left/right by one patch position
  before each block ("Q-Shift"), which lets information jump between
  channels — a cheap stand-in for the mixing attention would do.

**The Q-Shift is where our current blocker lives** (§6): a cyclic shift is
implemented in the exported graph as *slice the tensor into two pieces,
then scatter both pieces back into shifted positions*. When the shift
amount is zero, the slice is **empty** — a tensor with a dimension of
size 0. That empty tensor is legal ONNX and mathematically a no-op, but
it breaks Qualcomm's toolchain (proven; details below).

### 2.4 Why this model is brutal to quantize (doc 5)

**Quantization** = storing/processing numbers as INT8 (8-bit integers,
-127..127) instead of FP32 (32-bit floats). Benefit: 4× smaller weights,
and integer math is what NPUs are fastest at.

But WKV is a **recurrence**: `a_t` feeds `a_{t+1}` feeds `a_{t+2}`… Every
time you round the state to 8 bits, the error doesn't just sit there — it
**compounds through the whole chain** (doc 5 §"collapse"). Worse, the
output is `b/a` — a division — so a too-small `a` amplifies everything.
This is the project's central technical thesis, and it's what our
mixed-precision strategy (§4) is designed around.

Another quantitative fact we measured: the model's **compute density is
~1.3 FLOP/Byte** — an extremely "thin" workload, i.e., the WKV recurrence
is **memory-bound**: the NPU spends its time *moving* small numbers, not
multiplying big matrices. This is why the benchmark must watch DDR (main
memory) bandwidth numbers, not just FLOPs.

---

## 3. The toolchain (how a model gets onto the Hexagon NPU)

The path from a trained model to the NPU, with the exact formats:

```
PyTorch model                (research format; weights in .pth)
   │  export_onnx.py         head stripped, static 224×224×3 input
   ▼
ONNX graph                   (open standard; our graph: opset 18,
   │  onnxsim                ~30k ops → simplified, folded)
   ▼
simplified ONNX
   │  snpe-onnx-to-dlc       Qualcomm converter (SDK v2.51)
   ▼
DLC file                     (Qualcomm's container; still FP32 here)
   │  qairt-quantizer        calibration → quantization encodings
   ▼
quantized DLC                (INT8/FP16 mix — where our overrides go)
   │  qnn-context-binary-generator   compiles for the NPU
   ▼
HTP context binary           (.bin.SM8845.bin — actual NPU machine code)
   │  adb push + qnn-net-run
   ▼
Hexagon v81 NPU              (on-device inference)
```

Key facts about each stage (doc 6 has the full pitfall catalog):

- **ONNX export**: must be *static* (fixed input size — NPUs dislike
  dynamic shapes). We stripped the classification head: the model now
  outputs the 192-channel feature map (1×192×14×14), which the future
  HOFAR/rPPG heads consume.
- **DLC conversion**: `snpe-onnx-to-dlc` with `-o` (NOT `--dlc` — pitfall
  1). It needs `PYTHONPATH=$QAIRT_SDK_ROOT/lib/python` exported or the
  wrapper dies (`No module named 'qti'`).
- **Quantization** happens at the DLC level in the QNN toolchain (this is
  the doc-8 decision; see §4).
- **HTP compile**: `qnn-context-binary-generator` **requires**
  `--backend_extensions_lib_path libQnnHtpNetRunExtensions.so` and
  `--htp_socs sm8845`. Without the extensions lib it *silently compiles
  for the wrong, older NPU generation* (v68) — the binary still runs but
  on the wrong Hexagon. The compile log MUST show `v81` + `sm8845`. This
  is gate (c) and we have not yet reached it.
- **Device run**: push the context binary + raw input files to
  `/data/local/tmp/qnn`, run `qnn-net-run` with `LD_LIBRARY_PATH` and
  `ADSP_LIBRARY_PATH` set, `--profiling_level detailed` for the benchmark.
- **I/O format**: QNN eats **raw little-endian binary** float32 files,
  byte-size exactly equal to the tensor extent (1×3×224×224×4 =
  602,112 bytes). Text files fail silently.

---

## 4. Quantization strategy (docs 5, 8 — the core thesis)

### 4.1 What we tried first, and the disaster

The standard tool, **onnxruntime static PTQ** (Post-Training
Quantization), was run first (doc 8). Results, measured as cosine
similarity between FP32 and quantized outputs:

| Experiment | Cosine |
|---|---|
| Naive full-INT8 | **0.26** |
| Mixed: 72 WKV-adjacent MatMuls excluded from quantization | **0.32** |
| Diagnostic: *nothing* quantized at all (only ORT's bookkeeping) | **0.34** |

Read that again: **a model with nothing quantized scored 0.34** — worse
than useless. The third row is the smoking gun: ORT's quantizer inserts
Quantize→DeQuantize (QDQ) nodes that round-trip **activations** through
INT8 graph-wide (~17.7k QDQ nodes), even for tensors you asked it to
leave alone. "Excluding" a node only protects its *weights*; the
recurrent state still gets squeezed through 8-bit checkpoints at every
step. That alone collapses the recurrence — the round-trip, not the
number of quantized MatMuls, is the killer.

**Decision (doc 8 §8.6):** abandon onnxruntime PTQ entirely. Do
quantization in **Qualcomm's toolchain**, which offers per-tensor dtype
control (keep the WKV dataflow in FP16 while the bulk GEMMs go INT8).

### 4.2 The mixed-precision plan

- **INT8** for the dense projections (the big matrix multiplies: patch
  embedding, the r/k/v projections, FFN layers) — that's where the
  memory size and speed wins are.
- **FP16** (half-precision float) for everything in and around the WKV
  recurrence — its states never pass through an 8-bit checkpoint, so
  the accumulators keep ~3 decimal digits of headroom and the error
  cannot compound the way it did with ORT.
- **INT16** is the pre-approved fallback if the converter refuses FP16
  for some tensor.
- Overrides are applied via an encodings JSON (per-tensor
  `dtype`/`bitwidth`), and we enumerate the WKV tensors with a
  backward-slice script (`wkv_sensitive_matmuls()` in
  `1_mlee_quantization/mixed_precision_ptq.py`): any MatMul whose input
  sits ≥10 elementwise ops deep inside the WKV chain is sensitive; its
  surrounding tensors go float.

**Gate:** mixed-precision cosine vs FP32 on identical inputs ≥ **0.98**.

### 4.3 Calibration

PTQ needs **calibration data**: representative inputs the quantizer runs
to observe activation ranges (min/max per tensor). We generate 150
synthetic frames (random noise, correct shape) for pipeline validation;
the final run should use 100–200 real video frames for honest ranges.
One caveat found: our calib and benchmark frames shared seed 42 — fine
for now, fix before the final report.

---

## 5. What has been accomplished (verified, in order)

| # | Milestone | Evidence |
|---|---|---|
| 1 | Golden pipeline proven | hand-built MatMul graph: ONNX→DLC→HTP→device matched NumPy bit-for-bit on the real Hexagon v81 |
| 2 | VRWKV-Tiny ONNX export | opset 18, cosine vs torch **1.000000** (gate ≥0.9999), max abs err 2.96e-05; pure-torch Bi-WKV transcription (CUDA kernel never used; export is CPU-only) |
| 3 | ORT PTQ collapse measured | 0.26 / 0.32 / 0.34 table above → toolchain decision |
| 4 | onnxsim simplification | 134.8 → **44.0 MiB**, MACs unchanged (1.2G) — math identical; compute density 1.31 FLOP/Byte |
| 5 | FP32 DLC conversion | `INFO_CONVERSION_SUCCESS`, 28 MB DLC, 143.8M MACs / 5.9M params after SDK optimization |
| 6 | Calibration data | 150 calib + 50 benchmark frames, each exactly 602,112 bytes, verified |
| 7 | QNN toolchain recon | working quantizer = `qairt-quantizer`; three broken/missing tools documented (doc 10) |
| 8 | Q2 blocker root-caused | zero-extent Q-shift tensors break the SDK's DLC deserializer — proven by bisect (§6) |

Everything above is reproducible from the repo: `1_mlee_quantization/`
(export + PTQ scripts), `2_qnn_hardware_deployment/` (raw tensor
generator, compile/deploy script), `docs/` (this knowledge base).

---

## 6. The debugging saga (Oct 22–23) — how every blocker fell

This is the part worth studying: five toolchain landmines, each hit, root-
caused with controlled experiments, and either fixed with bit-exact graph
surgery or routed around. Doc 10 has every verbatim error; here's the arc.

### 6.1 The DLC nobody could read (Q2 blocker)

Every SDK tool failed to deserialize the FP32 DLC the converter itself had
just written. Root cause by prefix-bisect: the Q-shift's *empty rolls*
produce 24 ScatterND ops with zero-sized update tensors — a mathematical
no-op, but the SDK's serializer writes a record its own readers cannot
repopulate (one bisect cut even crashed the converter with SIGFPE).
**Fix:** remove the 24 no-op scatters (bit-exact, gated) — `vrwkv_tiny_sim_clean.onnx`.

### 6.2 "ScatterNd doesn't run on v81" — a conclusion we later retracted

With the DLC readable, quantization + HTP compile succeeded (v81/sm8845
lines, zero requant errors after clipping the −1e38 mask-sentinel
encodings) — but every device run failed with "Graph Execution failure."
A synthetic 1-op ScatterNd model failed identically while FP32 controls
ran, so we concluded ScatterNd was unsupported on the HTP v81 runtime, and
rewrote all 192 remaining Q-shift rolls as Slice+Concat (bit-exact). The
rewrite was correct work — but the conclusion was WRONG (see 6.4).

### 6.3 The compile onion: ScatterNd → GatherElements → Where

The FP32 comparison compile kept failing one op deeper each time:
ScatterNd.tcm → (rewritten away) → QNN_GatherElements → (rewritten as
one-hot MatMul / Slice+Where, bit-exact) → q::Select.exe (float-mode HTP
supports no Where at all). The Wheres turned out to be moot (6.4) — the
SNPE route executes float Where fine.

### 6.4 The decisive differential: it was QUANTIZATION, not ops

The breakthrough experiment: the SAME 100-op synthetic graph RUNS as FP32
and FAILS as INT8. Across the whole project, no quantized binary had ever
executed on the device — every op-class conclusion was dtype-confounded
(the ScatterNd "proof" compared an INT8 model against an FP32 control).
The real fault: the QNN context-binary runtime route crashes on quantized
graphs (even one INT8 MatMul), while SNPE's DSP runtime executes the same
DLCs correctly. **The QNN quantized route was the bug all along.**

### 6.5 The SNPE breakthrough: everything runs, and the truth comes out

Via the SNPE-HTP on-device runtime:
- FP32 real model: **cosine 0.999993** — the whole graph (3,324 Wheres,
  all Gathers, all rewrites) runs correctly on the NPU.
- Naive INT8: **0.283** — the RWKV INT8 collapse is REAL on silicon,
  matching the lab's 0.26 prediction. The earlier host cosines (0.994)
  were dequantized-float artifacts; only the device tells the truth.
- Mixed INT16: 0.316 but INVALID — the `--use_dsp` flavor is 8-bit
  (`dsp_fixed8_tf`) and squashed the INT16 encodings. Untested, not
  disproven.
- Latency: 477–527 ms/frame for ALL precisions — proven by per-layer
  profiling to be per-op dispatch overhead (23,007 ops × ~21 µs), not
  compute. **Op count, not precision, is the latency lever.**

### 6.6 What the saga taught (the methodology lessons)

1. Always include a dtype/precision differential control in any "op X is
   unsupported" conclusion — the same graph at both precisions is the
   only clean comparison.
2. Compile-success ≠ runtime-success; "cache binary copied" lines prove
   nothing (the generator prints them after failures).
3. Host-CPU runs of quantized DLCs execute dequantized floats — they
   cannot validate quantized accuracy. The device is the only truth.
4. Bit-exact gates on every graph surgery caught two real bugs in our
   own rewrites (a Slice starts-bug) before they shipped.
5. Controlled synthetic isolations (1-op models) are the cheapest
   decisive experiments in a toolchain investigation.

## 7. Current state & the combined program (what's running now)

Measured on silicon, via the SNPE-HTP route (doc 10 §Track 2c):

| Gate | Status | Number |
|---|---|---|
| Runs on the Hexagon NPU | ✅ achieved | FP32 0.999993 over 50 frames |
| Memory reduction | ✅ largely achieved | −60% (naive INT8 DLC) |
| Cosine ≥ 0.98 (quantized) | ⏳ open | INT8 collapses (0.283); mixed untested (8-bit flavor) |
| Latency 16–25 ms | ⚠️ missed ~20×, cause proven | 477–527 ms; op-overhead-bound |

The **combined program** (doc 10 §Seventh decision) composes four
independent levers, none trading accuracy against latency:
1. **Front A** — enumerate 16-bit HTP runtime flavors (the accuracy route);
2. **Front C** — real-frame calibration (replacing Gaussian-noise
   calibration — honest activation ranges, plus report credibility);
3. **Tier-1** — the chunked-cumsum WKV reformulation: the recurrence is an
   exponentially-weighted prefix sum, so the 196-step scan becomes ~10
   vectorized ops per block instead of ~2,000 — ~100× fewer ops, attacking
   the proven latency cause (and reducing error compounding as a bonus);
4. High-performance HTP power profile on all final measurements.

End state target: **≤ 50 ms (stretch 16–25 ms) at cosine ≥ 0.98, −60%
memory.** If the 16-bit flavor doesn't exist in this SDK, the accuracy
story closes as "mitigation SDK-pending" — documented, evidenced, and
honest. Tier-3 (a true fused-WKV custom HTP op) is the Semester-2 endgame.

Also standing: the matq18 pair (one INT8 MatMul that crashes the QNN route
but runs SNPE) is a ready minimal repro for Qualcomm support.

## 8. The repo & how to work in it

```
rwkv-edge/
├── AGENTS.md                     # operating manual: facts, golden commands, pitfalls
├── 1_mlee_quantization/          # export_onnx.py, mixed_precision_ptq.py,
│                                 #   sqnr_profile.py, bi_wkv_torch.py
├── 2_qnn_hardware_deployment/    # generate_raw_tensors.py, compile_and_deploy.sh
└── docs/                         # THE knowledge base (read in order):
    ├── 01-07                     # vision, theory, WKV math, export, PTQ theory,
    │                             #   QNN deployment, benchmarking methodology
    ├── 08-ptq-results-log.md     # the ORT collapse evidence (0.26/0.32/0.34)
    ├── 09-laptop-runbook.md     # original laptop commands (has corrigendum)
    ├── 10-device-results.md      # LIVE results log — every measured number
    ├── 11-execution-brief.md     # the autonomous-agent procedure (phases Q1–Q7)
    └── 12-... (this doc)
```

**Working rules** (from AGENTS.md / team policy):
- Never commit model binaries (`*.onnx` with weights, `*.dlc`,
  `*_htp.bin*`, `*.raw`, `*.zip`, qairt/) — gitignored by policy.
- Heavy toolchain (QAIRT SDK, adb, the phone) lives only on the laptop;
  the sandbox plans and reviews, the laptop executes.
- Every result goes into `docs/10-device-results.md` as it happens —
  the docs are the single source of truth.
- On failure: capture the verbatim error, diagnose against the pitfall
  catalog, follow the pre-agreed decision tree. No silent model edits.
- Repo stays private (provisional patents planned winter 2026–27).

---

## 9. Glossary (the terms this project uses constantly)

| Term | Meaning |
|---|---|
| **NPU / HTP** | The phone's neural accelerator; HTP = Hexagon Tensor Processor, Qualcomm's name for it |
| **v81 / sm8845 / socModel 97** | This NPU's generation; the compile MUST target these (gate c) |
| **VTCM** | The NPU's fast on-chip memory (8 MB here); what doesn't fit goes to slow DDR |
| **ONNX** | Open standard graph format; the exchange format between training and Qualcomm tools |
| **DLC** | Qualcomm's model container; what the quantizer and compiler eat |
| **PTQ** | Post-Training Quantization — compress a trained model without retraining |
| **INT8 / FP16 / INT16** | 8-bit integer, 16-bit float, 16-bit integer — the precision menu |
| **QDQ nodes** | Quantize/Dequantize pairs ORT inserts graph-wide — our diagnosed villain |
| **WKV** | The RWKV recurrence kernel (accumulators a_t, b_t + decay) |
| **Bi-WKV** | WKV run in both sequence directions and merged |
| **Q-Shift** | The cyclic channel shift in each block; source of the current SDK bug |
| **Cosine similarity** | Angle between output vectors, 1.0 = identical; our accuracy gate metric |
| **SQNR** | Signal-to-Quantization-Noise Ratio; per-tensor sensitivity ranking |
| **Calibration** | Feeding representative inputs so the quantizer can measure ranges |
| **HTP context binary** | Compiled NPU machine code (`.bin.SM8845.bin`) |
| **qnn-net-run** | On-device runner for context binaries + raw input files |
| **ADB** | Android Debug Bridge — the laptop↔phone tether |
| **Pareto frontier** | The accuracy/size/latency trade-off plot for the report |

---

*Authored 2026-10-22; rewritten 2026-10-23 after the SNPE breakthrough and
silicon measurements. Sections 6–7 now reflect the full debugging arc and
the combined program. Doc 10 remains the live results log.*
