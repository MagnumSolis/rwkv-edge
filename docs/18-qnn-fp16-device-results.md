# 18. QNN fp16 context binary on the OnePlus 15R: device results

Date: 2026-11-14. Scope: the approved runtime-only exception of Nov 13 (AGENTS.md section 2).
The cumsum graph is unchanged (2,288 ops, the same `vrwkv_cumsum_fp32.dlc` used in doc 14);
only the runtime differs. Docs 01-16 are not modified; doc 17 is the AI Hub cloud track on
branch `lakshit/aihub-cloud-track`.

## 1. Question

Doc 14 attributes about 48 ms of the 64.5 ms SNPE latency to per-op dispatch (2,288 ops × about
21 µs). The AI Hub run of the same graph (doc 17) reported 4.76 ms on a Galaxy S26 (SM8850,
Hexagon v81) under the QNN runtime. Does the QNN HTP context-binary route, which executes the
whole graph as one prepared job, remove that dispatch cost on our own phone?

## 2. Setup

| Item | Value |
|---|---|
| Device | OnePlus 15R (CPH2767), SM8845, Hexagon HTP v81, adb serial over USB |
| SDK | QAIRT 2.51.0.260929 |
| Graph | `vrwkv_cumsum_fp32.dlc` (26,033,168 B), 2,288 ops, unchanged |
| QNN artifact | `vrwkv_cumsum_fp16_htp.SM8845.bin` (26,734,592 B), soc_id 97, dspArch 81, VTCM 8 MB, O3 |
| Precision | fp16 relaxed precision (pure FP32 mode has no HTP CumulativeSum/Pad: graph prepare err 1002) |
| Frames | the 50 held-out ImageNet-1k val frames of doc 14, raw NHWC float32 |
| Reference | host onnxruntime FP32 on `vrwkv_tiny_cumsum_static.onnx` |
| Perf profile | high_performance for all three variants |

Commands:

    bash 2_qnn_hardware_deployment/compile_qnn_fp16.sh ~/qnn/vrwkv_cumsum_fp32.dlc ~/qnn/qnn_route
    ONLY="fp16_qnn" bash scripts/demo_device.sh     # run A, 01:54
    bash scripts/demo_device.sh                     # run B, 01:55, all three variants

Device commands inside the script:

    snpe-net-run --container <dlc> --input_list list_snpe.txt --use_dsp \
        --perf_profile high_performance --profiling_level detailed
    qnn-net-run --backend libQnnHtp.so --retrieve_context vrwkv_cumsum_fp16_htp.SM8845.bin \
        --input_list list_qnn.txt --perf_profile high_performance --profiling_level basic

Compile log: exactly one ERROR line, the benign "unexpected GraphHtpSettings option 66"
(docs/10 compile table).

## 3. Results (run B, all variants in one session)

| Variant | Runtime | Cosine mean / min vs FP32 | Top-1 (50) | Agree w/ FP32 | Latency mean / p50 / p99 (ms) | min / max (ms) |
|---|---|---|---|---|---|---|
| FP32 cumsum | SNPE | 0.999995 / 0.999980 | 33/50 | 50/50 | 62.68 / 62.19 / 103.22 | 48.91 / 103.22 |
| mixed INT16/INT8 cumsum | SNPE | 0.996805 / 0.986544 | 33/50 | 50/50 | 110.16 / 111.27 / 148.74 | 94.93 / 148.74 |
| **fp16 cumsum** | **QNN context binary** | **0.999995 / 0.999980** | **33/50** | **50/50** | **26.66 / 26.59 / 29.08** | **25.93 / 29.08** |

Host FP32 reference top-1 on the same 50 frames: 33/50 (0.66). On the 200 calibration frames the
host FP32 model scores 148/200 (0.74), consistent with the published about 75% for VRWKV-T,
which validates the reattached classifier head (GAP then head.fc), labels and preprocessing.

Excluding the first frame (warm-up):

| Variant | mean / p50 / p99 (ms) |
|---|---|
| FP32, SNPE | 61.86 / 62.19 / 70.45 |
| mixed, SNPE | 109.37 / 111.27 / 114.12 |
| fp16, QNN | 26.61 / 26.59 / 27.36 |

Run A (QNN only, one minute earlier): mean 25.22, p50 25.18, p99 27.01, min 24.93, max 27.01 ms;
excluding the first frame 25.19 / 25.18 / 25.59 ms. Same cosine and top-1 as run B.

QNN backend breakdown, run B averages (qnn-profile-viewer): NetRun 26,655 µs; RPC execute
26,496 µs; accelerator execute 25,282 µs; accelerator execute excluding wait 25,003 µs; 6 HVX
threads. Nearly all of the per-frame time is on the accelerator, not in host-side RPC.

Host wall clock for 50 frames (includes load, file I/O and process start, so an upper bound
only): FP32 SNPE 6,829 ms; mixed SNPE 8,892 ms; fp16 QNN 2,311 ms (run A: 1,666 ms).

## 4. Findings

1. **Same bits, different runtime.** The QNN fp16 outputs are byte-identical to the SNPE FP32
   outputs on all 50 frames (`cmp` per Result_i: 50/50 identical). Both runtimes execute the same fp16 HTP kernels. The latency difference is therefore pure
   runtime overhead, not arithmetic or precision.
2. **Whole-graph execution removes most of the SNPE overhead.** 62.68 → 26.66 ms (2.35×) in the
   same session; against the doc 14 figure, 64.5 → 26.66 ms (2.42×). About 36 ms per frame is
   removed, the same order as the 48 ms dispatch estimate of doc 14. The doc 14 diagnosis
   (dispatch-bound under SNPE) is confirmed by direct measurement.
3. **Latency gate: near miss, not a pass.** 25.22 ms (run A) and 26.66 ms (run B) means, both
   just above the 25 ms contract and well above the 16.6 ms stretch. Report it as a near miss.
4. **S1 SNPE numbers reproduce.** Same-session SNPE means (62.68, 110.16 ms) are within 3% and 7%
   of doc 14 (64.5, 118.2 ms), and the mixed cosine 0.996805 reproduces doc 14's 0.9968.
5. **Quantization does not change top-1 on these frames.** All three variants predict the FP32
   class on 50/50 frames, so the 0.9968-cosine model loses no task accuracy here.
6. **The gap to AI Hub (4.76 ms) is unexplained.** Different phone (Galaxy S26, SM8850) and a
   different timing instrument; we do not claim our binary can reach it. Candidate causes for
   Semester 2: AI Hub compile options, HTP performance settings, and what its metric includes.

## 5. Caveats

- Different instruments: SNPE latency is SNPEDiag TOTAL_INFERENCE_TIME, QNN latency is the
  qnn-net-run NetRun per-execute time. Both are runtime-reported per-frame inference times, and
  the QNN accelerator time (25.3 ms) sits within 1.4 ms of NetRun, but they are not one metric.
- SNPE ran with detailed profiling (the S1 setting); QNN with basic profiling. Detailed profiling
  may add some SNPE overhead.
- Run-to-run spread on QNN is about 1.4 ms (25.22 vs 26.66 ms means), so thermal state matters
  at this level.
- The quantized DLC still cannot use the QNN route (pitfall 11), so the memory-optimal profile
  stays at 110 to 118 ms.
- Compiler output is not byte-reproducible across recompiles (same size, different bytes).

## 6. Toolchain notes from this run

- 2.51 writes `SNPEDiag_0.log`, not `SNPEDiag.log`; the qnn-profile-viewer `.txt` holds only
  average/min/max, and per-frame times are the `EXECUTE,...,US,NETRUN` rows of its CSV. Both
  parsers fixed in commit 68f3a0f.
- qnn-net-run input list with a `# input` header line followed by absolute device paths ran all
  50 frames correctly on this SDK.

## 7. Proposed decision (for the doc 13 index; doc 13 itself is frozen)

**#8 (proposed, Nov 14):** two deployment profiles on the 15R. Speed profile = FP32 cumsum graph
as a QNN fp16 context binary (26.66 ms, cosine 0.999995, 26.7 MB). Memory profile = mixed
INT16/INT8 DLC on SNPE (110 to 118 ms, cosine 0.9968, 7.78 MB). Semester-2 Tier-2 Q-shift fusion
is measured on the QNN route, where the remaining gap to 25 ms is about 1.7 ms.

## 8. Raw data

`~/qnn/eval_run_20261114_015432/` (run A) and `~/qnn/eval_run_20261114_015513/` (run B):
per-frame outputs, runtime logs, `eval.json`, `latency.json`, profile CSVs. Not in git.
