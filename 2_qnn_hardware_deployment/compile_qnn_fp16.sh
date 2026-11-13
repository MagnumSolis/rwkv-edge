#!/usr/bin/env bash
# Compile the FP32 cumsum DLC into a QNN HTP context binary for SM8845
# (Hexagon v81, SoC id 97) with fp16 relaxed precision.
#
# Why fp16: in pure FP32 mode the HTP has no CumulativeSum / Pad
# implementation ("no properties registered for q::QNN_CumulativeSum",
# graph prepare err 1002). fp16 relaxed precision is the same math the SNPE
# route already uses for the "FP32" row (docs/10: FP32 runs with fp16 math on
# the HTP) and the setting the AI Hub track compiled with (doc 17, decision L6).
#
# Use "soc_id": 97, not "soc_model"/"dsp_arch": with dsp_arch alone the
# generator warns "applying default SoC 87 for this arch" (wrong chip).
# The one "unexpected GraphHtpSettings option 66" ERROR line is benign
# (docs/10 compile table). Grep the log anyway (AGENTS.md section 6).
#
# Usage: bash 2_qnn_hardware_deployment/compile_qnn_fp16.sh [dlc] [outdir]
set -euo pipefail
QAIRT_SDK_ROOT="${QAIRT_SDK_ROOT:-$HOME/qnn/qairt/2.51.0.260929}"
DLC="${1:-$HOME/qnn/vrwkv_cumsum_fp32.dlc}"
OUT="${2:-$HOME/qnn/qnn_route}"
GRAPH="${GRAPH:-vrwkv_cumsum_fp32}"   # graph name inside the DLC (qairt-dlc-info)
mkdir -p "$OUT"

cat > "$OUT/htp_backend.json" <<EOF
{
  "graphs": [{"graph_names": ["$GRAPH"], "fp16_relaxed_precision": 1, "vtcm_mb": 8, "O": 3}],
  "devices": [{"soc_id": 97}]
}
EOF
cat > "$OUT/htp_config.json" <<EOF
{"backend_extensions": {"shared_library_path": "$QAIRT_SDK_ROOT/lib/x86_64-linux-clang/libQnnHtpNetRunExtensions.so",
                        "config_file_path": "$OUT/htp_backend.json"}}
EOF

rm -rf "$OUT/ctx"
"$QAIRT_SDK_ROOT/bin/x86_64-linux-clang/qnn-context-binary-generator" \
  --dlc_path "$DLC" \
  --backend "$QAIRT_SDK_ROOT/lib/x86_64-linux-clang/libQnnHtp.so" \
  --config_file "$OUT/htp_config.json" \
  --binary_file vrwkv_cumsum_fp16_htp.bin \
  --output_dir "$OUT/ctx" --log_level info > "$OUT/compile_fp16.log" 2>&1

# The generator appends ".bin"; give it the SoC suffix used elsewhere (pitfall 6).
mv "$OUT/ctx/vrwkv_cumsum_fp16_htp.bin.bin" "$OUT/ctx/vrwkv_cumsum_fp16_htp.SM8845.bin"
echo "ERROR lines (expect exactly 1, the benign option 66):"
grep -i 'error' "$OUT/compile_fp16.log" || true
grep -E 'soc_id|overwrite it to 81' "$OUT/compile_fp16.log" || true
ls -la "$OUT/ctx"
