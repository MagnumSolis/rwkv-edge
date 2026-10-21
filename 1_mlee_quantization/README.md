# 1_mlee_quantization — Phase 2 (MLEE Semester 1)

Quantization of Vision-RWKV-Tiny for the Hexagon NPU (OnePlus 15R, SM8845).

## Order of execution (laptop, heavy toolchain)

1. `export_onnx.py` — VRWKV-Tiny → static ONNX (opset 17, 224×224×3, head stripped,
   FP32 export verified against onnxruntime; cosine must be ≥ 0.9999 before proceeding).
   Run in the `torch` conda env. Requires a clone of OpenGVLab/Vision-RWKV.
2. `mixed_precision_ptq.py` (next) — naive full-INT8 first (collapse measurement),
   then SQNR sensitivity profiling → `nodes_to_exclude` → INT8 projections + FP16
   recurrent loop. Target cosine ≥ 0.98, ~75% memory reduction.
3. `custom_data_reader.py` (next) — calibration reader, 100–200 frames.

## Notes

- Weights and `.onnx` are gitignored (repo policy); artifacts live on the laptop only.
- Quantization is evidence-driven: the INT8-collapse data point motivates the
  mixed-precision design in the benchmark report for Prof. Vyas.
