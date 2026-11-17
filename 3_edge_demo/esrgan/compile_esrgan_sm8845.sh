#!/usr/bin/env bash
# P4: compile Real-ESRGAN x4plus (static 1x3x128x128 -> 1x3x512x512) into a QNN HTP context
# binary for the OnePlus 15R (SM8845, Hexagon v81, soc_id 97), fp16 relaxed precision.
# Mirrors 2_qnn_hardware_deployment/compile_qnn_fp16.sh (same backend config, soc_id 97 not
# dsp_arch, same benign "option 66" log line) with an ONNX -> DLC step in front.
#
# Needs a local QAIRT 2.51.0.260929 (licence: the SDK itself may not be redistributed; only the
# compiled model binary is shared) and the `qnn` conda env (python 3.12) for qairt-converter.
#
# Usage: conda activate qnn
#        bash 3_edge_demo/esrgan/compile_esrgan_sm8845.sh [onnx] [outdir]
# Output: <outdir>/ctx/esrgan_x4_128_htp.SM8845.bin  (+ esrgan_x4_128_fp32.dlc, logs)
set -euo pipefail
QAIRT_SDK_ROOT="${QAIRT_SDK_ROOT:-$HOME/qnn/qairt/2.51.0.260929}"
ONNX="${1:-$HOME/rwkv-work/esrgan/onnx/esrgan_x4_128.onnx}"
OUT="${2:-$HOME/rwkv-work/esrgan/qnn_sm8845}"
BIN="$QAIRT_SDK_ROOT/bin/x86_64-linux-clang"
LIB="$QAIRT_SDK_ROOT/lib/x86_64-linux-clang"
export PYTHONPATH="$QAIRT_SDK_ROOT/lib/python${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
mkdir -p "$OUT"
DLC="$OUT/esrgan_x4_128_fp32.dlc"

echo "[1/3] ONNX -> DLC ($ONNX)"
sha256sum "$ONNX"
"$BIN/qairt-converter" --input_network "$ONNX" --output_path "$DLC" > "$OUT/convert.log" 2>&1
"$BIN/qairt-dlc-info" -i "$DLC" > "$OUT/dlc_info.txt" 2>&1
# Graph name and I/O layout (AGENTS.md: always check input dims before device runs).
GRAPH="${GRAPH:-$(grep -m1 -oP 'Graph Name\W+\K[\w.-]+' "$OUT/dlc_info.txt" || echo esrgan_x4_128_fp32)}"
echo "graph: $GRAPH"
grep -E "^\| *(lr|sr|output_0)\b|Input Name|Output Name|lr |sr " "$OUT/dlc_info.txt" | head -8 || true

echo "[2/3] DLC -> SM8845 context binary"
cat > "$OUT/htp_backend.json" <<EOF
{
  "graphs": [{"graph_names": ["$GRAPH"], "fp16_relaxed_precision": 1, "vtcm_mb": 8, "O": 3}],
  "devices": [{"soc_id": 97}]
}
EOF
cat > "$OUT/htp_config.json" <<EOF
{"backend_extensions": {"shared_library_path": "$LIB/libQnnHtpNetRunExtensions.so",
                        "config_file_path": "$OUT/htp_backend.json"}}
EOF
rm -rf "$OUT/ctx"
"$BIN/qnn-context-binary-generator" \
  --dlc_path "$DLC" \
  --backend "$LIB/libQnnHtp.so" \
  --config_file "$OUT/htp_config.json" \
  --binary_file esrgan_x4_128_htp.bin \
  --output_dir "$OUT/ctx" --log_level info > "$OUT/compile_fp16.log" 2>&1
# The generator appends ".bin"; use the SoC suffix (pitfall 6).
mv "$OUT/ctx/esrgan_x4_128_htp.bin.bin" "$OUT/ctx/esrgan_x4_128_htp.SM8845.bin"

echo "[3/3] log grep (convert: expect 0; compile: expect only the benign option-66 line)"
echo "convert.log error lines:"; grep -i 'error' "$OUT/convert.log" || echo "  (none)"
echo "compile_fp16.log error lines:"; grep -i 'error' "$OUT/compile_fp16.log" || echo "  (none)"
grep -E 'soc_id|overwrite it to 81' "$OUT/compile_fp16.log" || true
ls -la "$OUT/ctx"
sha256sum "$OUT/ctx/esrgan_x4_128_htp.SM8845.bin" "$DLC"
