# 7. Benchmarking & Reporting

## Why raw-tensor ADB benchmarking

The honest way to measure an NPU is *without* the rest of the phone stack:
no camera, no app framework, no JNI overhead — just the model. We push
pre-baked input tensors over USB and let `qnn-net-run` feed them straight to
the Hexagon. This is the industry-standard method for mobile NPU benchmarking
because the only thing being measured is the thing we're claiming: **model
latency on the target silicon**.

## The frame-budget rule

Video is 30–60 fps. One frame every 33.3 ms (30 fps) or 16.6 ms (60 fps).
The detector must fit *inside* that budget to be "always-on":

- **Contract (concept note): 25 ms/frame** — real-time at 40 fps equivalent.
- **Stretch: 16.6 ms** — 60 fps.
- This semester's target band: **16–25 ms**. The "under 5 ms" figure in the
  ideation docs is a *product aspiration*, not the benchmark goal.

## Method

1. `generate_raw_tensors.py` produces N input files (raw float32,
   602,112 bytes each for 1×3×224×224) plus `input_list.txt`.
2. `qnn-net-run` executes sequentially with `--profiling_level detailed`
   and the phone in a high-performance power profile (plugged in, screen on,
   not thermally throttled — thermal state is recorded alongside).
3. Pull `output/Result_0/*.raw` and `execution_metadata.yaml`; the per-frame
   timings come from the profiling log.
4. Report 20–50 sequential frames: mean/p50/p99 latency, not just the mean —
   NPU clocks ramp, and the p99 is what an always-on product feels.

## Metrics for the report (Prof. Vyas)

| Metric | FP32 baseline | Expected INT8 | Why it matters |
|---|---|---|---|
| Latency/frame | measured on device | 16–25 ms band | the deliverable |
| Model size | ~110 MB (34.9 MB ONNX + 105 MB data) | ~28 MB | memory-bandwidth & OTA cost |
| Semantic fidelity | 1.0 by definition | cosine ≥ 0.98 vs FP32 | quantization didn't destroy meaning |
| Collapse data point | naive INT8 cosine | expected ≪ 0.98 | *evidence* for the mixed-precision claim |
| SQNR per layer | ∞ by definition | ranked report | justifies the exclusion list |

The headline chart is the **Pareto frontier**: latency vs cosine across
configurations (FP32, naive INT8, mixed precision) — the mixed-precision
point should dominate: near-INT8 latency at near-FP32 fidelity.

## Fallback (if HTP compilation of the real model fails)

ONNX Runtime Mobile on generic ARM (Termux): benchmark MobileNetV4 vs
ViT-Tiny vs Vision-RWKV quantization tolerance. Still produces a defensible
comparative study; only the *absolute* NPU numbers are lost.

## Known risks for the real-model run

- The WKV subgraph unrolls to ~30k ops; the DLC converter may choke on
  specific ops (Slice/Shape/Gather from Q-Shift are the suspects). If so:
  capture the exact op error, try `python -m onnxsim vrwkv_tiny.onnx
  vrwkv_tiny_sim.onnx` first, and do **not** silently modify the model.
- Opset 18 (see doc 4) vs the SDK's opset-17 preference — expect checker
  warnings, verify conversion succeeds.
- External data: `vrwkv_tiny.onnx.data` must accompany the `.onnx` file.
