# AGENTS.md — Vision-RWKV Edge Quantization (MLEE, BITS Pilani)

You are assisting Aditya Pradhan on Vision-RWKV edge quantization: mixed-precision INT8 PTQ
of Vision-RWKV (O(N) vision backbone) running bare-metal on the Hexagon NPU of a
OnePlus 15R (SM8845, Snapdragon 8 Gen 5). Academic Semester-1 MLEE project; feeds a
Semester-2 SOP (HOFAR trajectory physics) and an eventual on-device deepfake-detection product.

## Project facts you must respect

- Team: Aditya Pradhan & Lakshit Tanwar; supervisor Prof. Ritesh Vyas (BITS Pilani).
- Target: SM8845 → Hexagon HTP arch **v81** → QNN socModel **97**, VTCM 8 MB.
- Core technical thesis: uniform INT8 PTQ **collapses the RWKV recurrent state** (rounding errors
  compound through the a_t/b_t accumulators). The fix: INT8 for dense projections (W_r, W_k, W_v)
  + FP16 for the recurrent WKV loop, via onnxruntime.quantization node exclusion.
- Deliverable targets: 16–25 ms/frame NPU latency (≤25 ms contract, 16.6 ms 60fps stretch),
  ~75% memory reduction (~110 MB → ~28 MB), cosine similarity FP32-vs-quantized ≥ 0.98.
- Headless ADB benchmarking IS the deliverable methodology. NO app UI in the academic phase.

## Environment (host "wheel-of-fortune", Ubuntu 24.04 native)

- Qualcomm QAIRT SDK v2.51 at ~/qnn/qairt/2.51.0.260929 (QNN_SDK_ROOT / QAIRT_SDK_ROOT).
- conda env `qnn`: onnx 1.16.1, onnxruntime 1.19.2, onnxsim 0.8.1 (SDK tooling; needs libc++1).
- conda env `torch`: PyTorch / VRWKV export.
- Proven sandbox: ~/qnn/hello. Device deploy dir: /data/local/tmp/qnn (adb push).
- Runtime stack pushed from $QAIRT_SDK_ROOT/lib/aarch64-android/: qnn-net-run,
  libQnnSystem.so, libQnnHtp.so, libQnnHtpV81Stub.so + libQnnHtpV81Skel.so
  (v81 stub/skel MUST match device arch).

## Golden pipeline (verified Oct 2026 — output matched NumPy reference)

### A — ONNX → DLC (host)

    $QAIRT_SDK_ROOT/bin/x86_64-linux-clang/snpe-onnx-to-dlc \
        --input_network model.onnx \
        -o model.dlc

### B — DLC → HTP context binary for SM8845 (host)

    $QAIRT_SDK_ROOT/bin/x86_64-linux-clang/qnn-context-binary-generator \
        --dlc_path model.dlc \
        --backend $QAIRT_SDK_ROOT/lib/x86_64-linux-clang/libQnnHtp.so \
        --backend_extensions_lib_path $QAIRT_SDK_ROOT/lib/x86_64-linux-clang/libQnnHtpNetRunExtensions.so \
        --binary_file model_htp.bin \
        --htp_socs sm8845 \
        --output_dir ctx \
        --log_level info

Output: ctx/model_htp.bin.SM8845.bin (the .SM8845 suffix is added automatically).

### C — Execute on device

    DEVICE_DIR=/data/local/tmp/qnn
    adb push ctx/model_htp.bin.SM8845.bin $DEVICE_DIR/
    adb push input_raw.bin input_list.txt $DEVICE_DIR/
    adb shell "cd $DEVICE_DIR && \
      export LD_LIBRARY_PATH=$DEVICE_DIR && \
      export ADSP_LIBRARY_PATH=\"$DEVICE_DIR;/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp;/dsp\" && \
      ./qnn-net-run --backend libQnnHtp.so \
        --retrieve_context model_htp.bin.SM8845.bin \
        --input_list input_list.txt \
        --log_level verbose"

For benchmarks: --profiling_level detailed + high-performance power profile.

## I/O formats

- Inputs: RAW binary little-endian float32. File size MUST equal the tensor extent in bytes
  (1×16 floats = 64 bytes). Write with numpy .tobytes(). Text float files FAIL.
- input_list.txt: first line "# <tensor_name>", next line the filename.
- Outputs: output/Result_0/<tensor>.raw + output/execution_metadata.yaml.

## Hard-won pitfalls — check before debugging anything

1. `--dlc` is NOT a flag of snpe-onnx-to-dlc; the output flag is `-o`.
2. ONNX ir_version 14 vs SDK checker v10 warnings are BENIGN — conversion still succeeds. Don't chase.
3. `--backend_extensions_lib_path libQnnHtpNetRunExtensions.so` is MANDATORY for SoC-correct
   compilation. Without it the generator silently compiles for host-default arch (v68/UNKNOWN_SDM);
   the binary still runs but on the wrong Hexagon generation.
4. qnn-net-run inputs are raw binary, not text (see I/O formats).
5. Context binary gets renamed with .SM8845 suffix — reference the suffixed name in --retrieve_context.
6. HTP stub/skel version must be v81 for SM8845 / 8 Gen 5 (v73/v75 are 8-Gen-2-class).
7. Device env vars (LD_LIBRARY_PATH, ADSP_LIBRARY_PATH) are mandatory.
8. Avoid the qnn-onnx-converter → qnn-model-lib-generator route unless asked: it needs *.cpp naming
   plus ndk-build/Android NDK; context binaries with --retrieve_context are the chosen path.

## Current status & remaining roadmap (as of Oct 2026)

DONE: SDK installed, envs pinned, converter routes explored (DLC chosen), SM8845 context-binary
compilation working, full ADB deployment, NPU inference verified on real silicon (hand-built
MatMul graph matched NumPy reference).

TODO (in order):
1. VRWKV-Tiny export: clone OpenGVLab/Vision-RWKV, load pretrained Tiny, strip head (nn.Identity),
   export static ONNX opset 17 at 224×224×3, verify in onnxruntime, inspect in Netron.
2. WKV op decision: prefer unrolling Bi-WKV into primitive ops (Exp/Mul/Add/Div — decay is static)
   over a QNN custom-op package; study the SDK word_rnn example for recurrent graph patterns.
3. Mixed-precision PTQ: calibration reader with 100–200 raw frames; run naive full-INT8 FIRST to
   measure collapse (motivating data point); SQNR sensitivity profiling; build nodes_to_exclude
   for the recurrent state nodes; produce vrwkv_int8_mixed.onnx; verify cosine similarity.
4. Deploy real model via the golden pipeline; watch the compile log's DDR bandwidth summary for
   WKV memory-boundedness.
5. Benchmark & report: 20–50 sequential frames (recurrent-state stability), detailed profiling,
   Pareto frontier plot for Prof. Vyas.

Open unknowns: whether QNN cleanly inserts dtype conversion between INT8 GEMMs and FP16 recurrent
subgraph; calibration data source (ImageNet-1k val vs real video frames); WKV unrolled vs custom op.

Fallback if Hexagon compilation of the real model fails: ONNX Runtime Mobile on generic ARM (Termux),
comparative quantization-tolerance study MobileNetV4 vs ViT-Tiny vs Vision-RWKV.

## Planned monorepo layout (project-sahayak-vision)

1_mlee_quantization/ (export_onnx.py, mixed_precision_ptq.py, custom_data_reader.py) ·
2_qnn_hardware_deployment/ (generate_raw_tensors.py, compile + adb scripts) ·
3_sop_physics_engine/ (HOFAR) · 4_android_commercial_ui/ (future).

## References

- Vision-RWKV: arXiv:2403.02308 (ICLR 2025 Spotlight) · RWKVQuant: arXiv:2505.03803 · HOFAR: arXiv:2503.08032
- Notion hub: https://jagged-decade-07f.notion.site/The-AI-Video-Detection-System-for-Edge-Devices-3dd11e6756b3801a9110f8e95433b9c6
