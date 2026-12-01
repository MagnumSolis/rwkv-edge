# AGENTS.md: rwkv-edge

You are the hands-on coding agent for this repository. Vibe (Aditya's chat agent) handles architecture, specs, decision docs, and PR review from the GitHub side; you implement, run the toolchain, and package results. Read this file completely before starting any task. CLAUDE.md is a symlink to this file.

## 1. What this project is

Edge optimization of Vision-RWKV (linear-complexity O(N) vision backbone, arXiv:2403.02308, ICLR 2025 Spotlight) on the Hexagon NPU of a OnePlus 15R. MLEE Semester-1 course project at BITS Pilani, feeding a Semester-2 SOP: a HOFAR-style trajectory physics head (HOFAR, arXiv:2503.08032, is an image-generation paper whose second-order flow-matching supervision we borrow; it is not a detection method).

Team: Aditya Pradhan and Lakshit Tanwar. Supervisor: Prof. Ritesh Vyas (BITS Pilani).

## 2. Current state (as of 2026-11-09)

Semester 1 is CLOSED (PR #3 merged into main, merge commit 6ac51dd). Final measured table (source of truth: docs/14-final-results.md section 2; OnePlus 15R Hexagon v81, SNPE-HTP runtime, 50-frame runs):

| Variant | Graph | Ops | Cosine vs FP32 | Latency mean (ms) | DLC size |
|---|---|---|---|---|---|
| FP32 | unrolled | 23,007 | 0.999993 | 521.0 | 52.4 MB |
| naive INT8 | unrolled | 23,007 | 0.283 (collapsed) | 476.9 | 20.9 MB |
| mixed INT16+clip | unrolled | 23,007 | 0.316 (invalid, 8-bit flavor) | 526.9 | 25.7 MB |
| FP32 | cumsum | 2,288 | 0.999995 | 64.5 | 26.0 MB |
| naive INT8 | cumsum | 2,288 | 0.063 (collapsed) | 56.8 | 7.57 MB |
| mixed INT16/INT8 | cumsum | 2,288 | 0.9968 (gate pass) | 118.2 | 7.78 MB |

Gates: cosine >= 0.98 PASS (0.9968); memory ~75% EXCEEDED (-85%, 7.78 MB vs 52.4 MB); latency 16-25 ms MISS (64.5 ms, cause proven).

- Latency is DISPATCH-bound, not compute-bound: 2,288 ops x ~21 us/op ~= 48 ms of the 64.5 ms (docs/10, Oct 23 explainer session). The Q-shift Slice/Transpose chains (~900 ops) pay ~19 ms.
- Quantized is 1.8x SLOWER than FP32 on QAIRT 2.51 (no native 16-bit HTP flavor; 16-bit activations route through the 8-bit-flavor path). FP32 = speed-optimal profile; mixed INT16/INT8 = memory-optimal profile. Quantization owns the memory deliverable, NOT latency.
- The SNPE route (snpe-net-run --use_dsp) is the deliverable runtime path.

Current phase: Nov 20 submission packaging (report, A3 poster, figures; PR #10 merged). Approved exception (Nov 13): runtime-only QNN fp16 context-binary test of the unchanged cumsum graph (2_qnn_hardware_deployment/compile_qnn_fp16.sh, scripts/demo_device.sh), motivated by the AI Hub 4.76 ms result (doc 17 on branch lakshit/aihub-cloud-track). No graph changes. Result (Nov 14, docs/18): 26.66 ms mean (25.22 ms in a second run), outputs byte-identical to SNPE FP32 on 50/50 frames, cosine 0.999995, device top-1 33/50 for all three variants; proposed decision #8 (QNN fp16 = speed profile) is in doc 18 section 7 because doc 13 is frozen. Semester-2 fusion work (Tier-2 Q-shift fusion, Tier-3 fused WKV op) starts after submission; every new decision becomes a numbered entry in doc 13 (currently #1 to #7).

Key docs: 14 (final results), 18 (QNN fp16 runtime test), 12 (explainer), 13 (decision index), 10 (device log), 15 (S2 roadmap), 16 (teammate handoff). Docs 01-16 are the submitted record: do not modify or delete them.

## 3. Environment

- Host: Ubuntu 24.04, user visionary-solis, AMD iGPU (no CUDA). This repo: ~/rwkv-edge (github.com/MagnumSolis/rwkv-edge, private). ~/qnn is the SDK/toolchain workspace (SDK, ~/qnn/hello sandbox, real-frame inputs, ctx_* binaries, demo_run_* artifacts) and is NOT a git repo.
- SDK: Qualcomm QAIRT v2.51.0.260929 at ~/qnn/qairt/2.51.0.260929. QAIRT_SDK_ROOT / QNN_SDK_ROOT point there. apt package libc++1 required.
- conda env `qnn`: onnx 1.16.1, onnxruntime 1.19.2, onnxsim 0.8.1 (toolchain work).
- conda env `torch`: PyTorch (VRWKV export).
- SDK python wrappers need: export SNPE_ROOT=$QAIRT_SDK_ROOT; export PYTHONPATH=$SNPE_ROOT/lib/python:$PYTHONPATH (else "No module named 'qti'").
- Device: OnePlus 15R. SM8845 = Snapdragon 8 Gen 5 = Hexagon HTP arch v81 = QNN socModel 97, VTCM 8 MB. Deploy dir /data/local/tmp/qnn. Phone work is Aditya's, not the agent's.
- Device runtime: push from $QAIRT_SDK_ROOT/lib/aarch64-android/: (a) qnn-net-run + libQnnSystem.so + libQnnHtp.so + libQnnHtpV81Stub.so + libQnnHtpV81Skel.so (v81 stub/skel must match device arch), and (b) the SNPE runtime (snpe-net-run and SNPE HTP libs), because quantized DLCs REQUIRE the SNPE route (pitfall 11).

## 4. Golden pipelines

### 4a. FP32 graphs: ONNX -> DLC -> HTP context binary -> device

    $QAIRT_SDK_ROOT/bin/x86_64-linux-clang/snpe-onnx-to-dlc \
        --input_network model.onnx \
        -o model.dlc

    $QAIRT_SDK_ROOT/bin/x86_64-linux-clang/qnn-context-binary-generator \
        --dlc_path model.dlc \
        --backend $QAIRT_SDK_ROOT/lib/x86_64-linux-clang/libQnnHtp.so \
        --backend_extensions_lib_path $QAIRT_SDK_ROOT/lib/x86_64-linux-clang/libQnnHtpNetRunExtensions.so \
        --binary_file model_htp.bin \
        --htp_socs sm8845 \
        --output_dir ctx \
        --log_level info

Output gets auto-renamed to model_htp.bin.SM8845.bin.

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

The --backend_extensions_lib_path flag is MANDATORY: without it the generator silently compiles for host-default arch (v68/UNKNOWN_SDM) and the binary still runs, but on the wrong Hexagon generation.

qnn-net-run input_list.txt syntax: first line "# <tensor_name>", next line the filename.

### 4b. Quantized graphs: SNPE route (deliverable path)

Quantized DLCs do NOT execute via the QNN context-binary route (qnn-net-run --retrieve_context) on this device + QAIRT 2.51: skelExecute err 1003 / cDSP qurt_exit crash, even for a single INT8 MatMul (matq18 repro). The SNPE on-device runtime executes the SAME quantized DLCs correctly:

    adb push model_quant.dlc $DEVICE_DIR/
    adb shell "cd $DEVICE_DIR && \
      export LD_LIBRARY_PATH=$DEVICE_DIR && \
      export ADSP_LIBRARY_PATH=\"$DEVICE_DIR;/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp;/dsp\" && \
      snpe-net-run --container model_quant.dlc \
        --input_list input_list_snpe.txt \
        --use_dsp"

snpe-net-run input_list format DIFFERS from qnn-net-run: plain ABSOLUTE device paths, one per line, NO "# tensor" header. The header form fails with the misleading "error_code=204; One or more specified output layers don't exist". Measure timing on the HOST around adb calls (pitfall 14).

### 4c. I/O rules

- Inputs are RAW binary, little-endian float32; file size must equal the tensor extent in bytes (numpy .tobytes()). Text float files fail with "file size should match the tensor extent".
- Always run qairt-dlc-info on the DLC BEFORE device runs and check input dims: the converter silently transposes CumSum graphs to NHWC [1,224,224,3] raw input.
- Quantized DLCs inherit the source model's graph name (e.g. vrwkv_cumsum_all_int16.dlc prints "graph vrwkv_cumsum_fp32_ovr"). Not a bug.

## 5. Pitfall catalog (check before debugging anything)

1. snpe-onnx-to-dlc output flag is -o, NOT --dlc.
2. ONNX ir_version 14 vs checker v10 "simplification failed / model invalid" warnings are benign; conversion still succeeds. Do not chase them.
3. Avoid the qnn-model-lib-generator route (needs *.cpp extension and ndk-build). Context binaries / SNPE containers are the deploy paths.
4. SoC-correct HTP compilation requires --backend_extensions_lib_path libQnnHtpNetRunExtensions.so (4a).
5. qnn-net-run inputs are raw binary, not text (4c).
6. Context binary gets renamed with .SM8845.bin suffix (4a).
7. HTP stub/skel must be v81 for SM8845.
8. Device env vars LD_LIBRARY_PATH + ADSP_LIBRARY_PATH are mandatory (4a/4b).
9. snpe-net-run input_list: absolute paths, no header (4b).
10. SDK python wrappers need SNPE_ROOT + PYTHONPATH (section 3).
11. Quantized graphs crash the cDSP on the QNN context-binary route; use snpe-net-run --use_dsp (4b). Settled: SNPE IS the deliverable path for quantized models.
12. Check DLC input dims with qairt-dlc-info before device runs (NHWC transposition of CumSum-graph I/O).
13. HTP fp16 exp(-inf) returns e^-1 (0.3679), not 0. Never feed -1e38/-inf sentinels into exp on this target. Pad with a finite sentinel: PAD_VALUE = -30 (underflows to exact 0).
14. Never do date +%s%N arithmetic inside adb shell (bogus values). Time on the host around the adb call.
15. Graph name inheritance: quantized DLCs print the source model's graph name (4c).

Further toolchain findings (docs/14 section 5): the DLC deserializer breaks on zero-extent tensors (fixed by removing 24 no-op ScatterNDs, bit-exact); FP16 mixed precision is unbuildable in this SDK; snpe-dlc-quantize wrapper and snpe-dlc-info are broken in 2.51; "Cache binary copied" lines print even after failed compiles.

## 6. Verification discipline (non-negotiable)

- After every compile/conversion: grep -i error in the full log, even when exit code is 0.
- qairt-dlc-info before every device run; verify input dims and quantization encodings.
- Accuracy truth for quantized models comes from DEVICE outputs only, never host emulation (host CPU executes dequantized floats).
- Bit-exact gate (10-input cosine >= 0.99999) on every graph surgery.
- Timing measured host-side around adb calls.
- Every reported number traces to docs/14 (or docs/10 verbatim). Never invent figures.

## 7. Git and writing rules

- Never commit to main. One task per commit; conventional messages (feat:/fix:/docs:/bench:).
- Never rewrite pushed history; push with explicit remote branch names (git push -u origin <branch>:<branch>).
- NEVER commit SDK files, *.dlc, *.onnx, *_htp.bin, ctx/, raw input/output artifacts, or environment changes.
- Plain Unicode math. No em dashes in new files, comments, or commit messages.

## 8. Quantization methodology (mixed-precision PTQ)

- Naive uniform INT8 collapses the WKV recurrent state: rounding errors compound through the a/b/c/d accumulators, and exp(-w) values (0.05 to 0.98) vs exp(k) cannot both fit INT8 dynamic range. Collapse severity depends on graph formulation (0.283 unrolled, 0.063 cumsum).
- Cure (final, measured): INT16 for ALL activations (2,376 tensors) + INT8 weights, 32-bit bias, via converter-embedded overrides then qairt-quantizer, calibrated on 200 real ImageNet-1k val frames (build_real_frames.py). Precision allocation, not INT8-avoidance.
- sqnr_profile.py exists for evidence-driven exclusion lists, but the S1 gate passed without an SQNR widening step (docs/10).
- Prior art: RWKVQuant (arXiv:2505.03803) documents standard-PTQ failure on the RWKV family.

## 9. Work queue

1. Nov 20 submission (FIRM): report (report/report-draft.md, then the Nalanda template with member roles), A3 poster (poster/poster.tex, print deadline Nov 18), Pareto plot (scripts/pareto_plot.py -> figs/pareto.png), phone demo (Aditya).
2. Semester 2, in order (docs/14 section 7, docs/15): Tier-2 Q-shift fusion (target < 25 ms); Tier-3 fused WKV custom HTP op if needed; revisit 16-bit runtime flavors on a newer QAIRT; HOFAR physics head and rPPG physiology head on the validated feature pipeline.

## 10. Task report format (goes to Vibe for review)

1. Exact commands that mattered.
2. Files changed + one-line diff summary.
3. Gate results with NUMBERS (ms, cosine, op count, bytes), never adjectives.
4. Console excerpts of any error hit + the fix applied.
5. One paragraph: what the result means + recommended next step.
