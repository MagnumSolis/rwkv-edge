#!/usr/bin/env bash
# Golden pipeline, parameterized: ONNX -> DLC -> HTP context binary (SM8845/v81).
# Run on the laptop (qairt env). Usage:
#   ./2_qnn_hardware_deployment/compile_and_deploy.sh vrwkv_tiny.onnx
#
# Pitfalls encoded (AGENTS.md):
#   - snpe-onnx-to-dlc output flag is -o (NOT --dlc)
#   --backend_extensions_lib_path is MANDATORY or binary silently targets v68
set -euo pipefail

MODEL_ONNX="${1:?usage: $0 model.onnx}"
BASE="$(basename "$MODEL_ONNX" .onnx)"
QAIRT="${QAIRT_SDK_ROOT:-$HOME/qnn/qairt/2.51.0.260929}"
BIN="$QAIRT/bin/x86_64-linux-clang"

echo "[A] ONNX -> DLC"
"$BIN/snpe-onnx-to-dlc" --input_network "$MODEL_ONNX" -o "$BASE.dlc"

echo "[B] DLC -> HTP context binary for SM8845"
"$BIN/qnn-context-binary-generator" \
    --dlc_path "$BASE.dlc" \
    --backend "$QAIRT/lib/x86_64-linux-clang/libQnnHtp.so" \
    --backend_extensions_lib_path "$QAIRT/lib/x86_64-linux-clang/libQnnHtpNetRunExtensions.so" \
    --binary_file "${BASE}_htp.bin" \
    --htp_socs sm8845 \
    --output_dir ctx \
    --log_level info

CTX="ctx/${BASE}_htp.bin.SM8845.bin"
[ -f "$CTX" ] || { echo "[error] expected $CTX not found — check compile log"; exit 1; }
echo "[ok] $CTX"

cat <<EOF

Next (device):
  DEVICE_DIR=/data/local/tmp/qnn
  adb push $CTX \$DEVICE_DIR/
  adb push deploy/input_*.bin deploy/input_list.txt \$DEVICE_DIR/
  adb shell "cd \$DEVICE_DIR && \\
    export LD_LIBRARY_PATH=\$DEVICE_DIR && \\
    export ADSP_LIBRARY_PATH="\$DEVICE_DIR;/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp;/dsp" && \\
    ./qnn-net-run --backend libQnnHtp.so \\
      --retrieve_context $(basename "$CTX") \\
      --input_list input_list.txt \\
      --profiling_level detailed \\
      --log_level verbose"
EOF
