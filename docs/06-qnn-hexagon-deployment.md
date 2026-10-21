# 6. QNN / Hexagon Deployment

## The toolchain chain

Qualcomm's QAIRT SDK converts an ONNX graph into a **context binary** — a
pre-compiled, loadable program for the Hexagon Tensor (HTP) NPU core:

```
vrwkv_tiny.onnx ──snpe-onnx-to-dlc──▶ vrwkv_tiny.dlc
              ──qnn-context-binary-generator──▶ model_htp.bin.SM8845.bin
              ──adb push + qnn-net-run──▶ Hexagon v81 output on device
```

- **Step A (ONNX → DLC):** `snpe-onnx-to-dlc --input_network model.onnx -o model.dlc`.
  DLC is Qualcomm's exchange format: the same graph, parsed and validated.
  ir_version/opset warnings from the SDK checker are documented-benign.
- **Step B (DLC → HTP context binary):** the context generator *compiles for
  the specific Hexagon generation*: it fuses ops, tiles them onto the HTP's
  vector/HMX units, and bakes the memory plan into VTCM (the 8 MB tightly-
  coupled memory on v81). This is a true compilation, not a serialization.
- **Step C (device):** `qnn-net-run` loads the binary on the phone via the
  QNN HTP backend (`libQnnHtp.so` + v81 Stub on the app side, v81 Skel on the
  DSP side), streams raw input tensors, and writes raw outputs plus
  `execution_metadata.yaml`.

## The target: OnePlus 15R / SM8845

| Property | Value |
|---|---|
| SoC | SM8845 — Snapdragon 8 Gen 5 |
| Hexagon arch | HTP **v81** |
| QNN SoC model ID | 97 (`--htp_socs sm8845`) |
| VTCM | 8 MB |
| Deployment dir | `/data/local/tmp/qnn` |

## The golden commands

```bash
# Step A — ONNX to DLC (host)
$QAIRT_SDK_ROOT/bin/x86_64-linux-clang/snpe-onnx-to-dlc \
    --input_network model.onnx -o model.dlc

# Step B — DLC to HTP context binary for SM8845 (host)
$QAIRT_SDK_ROOT/bin/x86_64-linux-clang/qnn-context-binary-generator \
    --dlc_path model.dlc \
    --backend $QAIRT_SDK_ROOT/lib/x86_64-linux-clang/libQnnHtp.so \
    --backend_extensions_lib_path $QAIRT_SDK_ROOT/lib/x86_64-linux-clang/libQnnHtpNetRunExtensions.so \
    --binary_file model_htp.bin --htp_socs sm8845 --output_dir ctx --log_level info
# → ctx/model_htp.bin.SM8845.bin

# Step C — push and execute on the Hexagon (device)
DEVICE_DIR=/data/local/tmp/qnn
adb push ctx/model_htp.bin.SM8845.bin $DEVICE_DIR/
adb push input_raw.bin input_list.txt $DEVICE_DIR/
adb shell "cd $DEVICE_DIR && \
  export LD_LIBRARY_PATH=$DEVICE_DIR && \
  export ADSP_LIBRARY_PATH=\"$DEVICE_DIR;/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp;/dsp\" && \
  ./qnn-net-run --backend libQnnHtp.so \
    --retrieve_context model_htp.bin.SM8845.bin \
    --input_list input_list.txt --log_level verbose"
```

`2_qnn_hardware_deployment/compile_and_deploy.sh` automates all three steps.

## The pitfall catalog (each one cost a debugging session)

1. `-o`, not `--dlc`, is the output flag of snpe-onnx-to-dlc.
2. SDK checker version warnings (ir_version etc.) are benign — conversion
   still succeeds; do not chase them.
3. `--backend_extensions_lib_path` → **libQnnHtpNetRunExtensions.so is
   mandatory**. Without it the generator *silently* compiles for the host
   default (v68 / UNKNOWN_SDM): the binary still runs — but on the wrong
   Hexagon generation. **Success check: the log must say v81 and soc sm8845.**
4. qnn-net-run inputs are **raw little-endian float32 binaries** — file size
   must equal the tensor extent in bytes (1×3×224×224×4 = 602,112 bytes).
   Text float files fail. `input_list.txt`: first line `# tensor_name`,
   following lines the filenames.
5. The context binary is renamed with an SoC suffix — reference
   `model_htp.bin.SM8845.bin` in `--retrieve_context`.
6. Stub/Skel version must match the device arch: **v81** for SM8845.
7. Device env vars are mandatory: `LD_LIBRARY_PATH` **and**
   `ADSP_LIBRARY_PATH` including vendor DSP paths.
8. The ONNX external-data file (`.onnx.data`) must sit next to the `.onnx`
   during conversion.

## What was proven on silicon already

A hand-built MatMul graph (`A[1,16] × W[16,8] = Y[1,8]`) went through the
entire chain and executed on the OnePlus 15R's Hexagon v81 with output
**bit-for-bit identical** to the NumPy reference. That verified: toolchain,
ADB bridging, context-binary loading, actual DSP engagement, and numerics.
The only remaining unknowns for the real model are *scale* (196-token WKV
graph) and *quantized numerics* — engineering, not existence proofs.

## Division of labor (honest boundary)

This repo's sandbox can run: export, quantization, SQNR profiling, raw-tensor
generation, and all validation up to the QNN input. It **cannot** run the
QAIRT SDK tools or adb — those live on the Ubuntu host ("wheel-of-fortune")
with the SDK at `~/qnn/qairt/2.51.0.260929` and the phone attached. When you
reach that step: connect the OnePlus, enable USB debugging, and run
`compile_and_deploy.sh` on the laptop.
