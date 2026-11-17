#!/usr/bin/env bash
# ESRGAN SM8845 smoke test on the OnePlus 15R from a NATIVE Linux laptop (plain `adb`, no WSL).
# This is how the 2026-11-17 run in HANDOFF_FROM_ADI.md was made. The demo app's phone engine
# (engines/phone_engine.py) stays the WSL/adb.exe path; this script is only the manual check.
#
# Safety: reuses the runtime in /data/local/tmp/qnn/eval READ-ONLY (LD_LIBRARY_PATH), writes only
# into $DEV (default /data/local/tmp/edge_demo_adi, outside /data/local/tmp/qnn), never deletes
# anything, and refuses to reuse an existing output dir.
#
# Usage: bash 3_edge_demo/esrgan/phone_smoke_linux.sh [image_128.npy] [repeats]
#   needs: adb, the `esrgan` conda env python (numpy, onnxruntime, pillow), QAIRT for the viewer
set -euo pipefail
NPY="${1:-$HOME/rwkv-work/esrgan/images/kodim23_128.npy}"
R="${2:-10}"
BIN="${BIN:-$HOME/rwkv-work/demo_assets/esrgan_x4_128_htp.SM8845.bin}"
ONNX="${ONNX:-$HOME/rwkv-work/esrgan/onnx/esrgan_x4_128.onnx}"
DEV="${DEV:-/data/local/tmp/edge_demo_adi}"
LIBDIR="${LIBDIR:-/data/local/tmp/qnn/eval}"
QAIRT_SDK_ROOT="${QAIRT_SDK_ROOT:-$HOME/qnn/qairt/2.51.0.260929}"
PY="${PY:-python}"
TAG="$(date +%Y%m%d_%H%M%S)"
LOCAL="${LOCAL:-$HOME/rwkv-work/esrgan/phone_smoke_$TAG}"
mkdir -p "$LOCAL"

adb devices -l
[ "$(adb shell getprop ro.soc.model | tr -d '\r')" = SM8845 ] || { echo "not an SM8845 device"; exit 1; }
adb shell "ls $LIBDIR/qnn-net-run $LIBDIR/libQnnHtp.so $LIBDIR/libQnnHtpV81Skel.so" >/dev/null

name="$(basename "$NPY" .npy)"
"$PY" -c "import numpy as n,sys; a=n.load(sys.argv[1]).astype('<f4'); assert a.shape==(1,3,128,128), a.shape; a.tofile(sys.argv[2])" "$NPY" "$LOCAL/${name}_lr.raw"
printf '# lr\n%s/%s_lr.raw\n' "$DEV" "$name" > "$LOCAL/list_1.txt"
{ echo '# lr'; for _ in $(seq $((R + 1))); do echo "$DEV/${name}_lr.raw"; done; } > "$LOCAL/list_R.txt"

adb shell "mkdir -p $DEV"
for o in "out_${TAG}_1" "out_${TAG}_R"; do
  if adb shell "[ -e $DEV/$o ]"; then echo "$DEV/$o exists, refusing"; exit 1; fi
done
adb push "$BIN" "$DEV/esrgan_x4_128_htp.SM8845.bin"
adb push "$LOCAL/${name}_lr.raw" "$LOCAL/list_1.txt" "$LOCAL/list_R.txt" "$DEV/"

run() {  # $1 list, $2 outdir
  adb shell "cd $LIBDIR && export LD_LIBRARY_PATH=$LIBDIR ADSP_LIBRARY_PATH=$LIBDIR && \
    ./qnn-net-run --backend libQnnHtp.so --retrieve_context $DEV/esrgan_x4_128_htp.SM8845.bin \
    --input_list $DEV/$1 --output_dir $DEV/$2 --perf_profile high_performance \
    --profiling_level basic --log_level warn > $DEV/$2.log 2>&1; echo rc=\$?"
}
run list_1.txt "out_${TAG}_1"
run list_R.txt "out_${TAG}_R"
adb pull "$DEV/out_${TAG}_1" "$LOCAL/" >/dev/null
adb pull "$DEV/out_${TAG}_1.log" "$DEV/out_${TAG}_R.log" "$LOCAL/" >/dev/null
adb pull "$DEV/out_${TAG}_R/qnn-profiling-data_0.log" "$LOCAL/profile_R.log" >/dev/null
L="$QAIRT_SDK_ROOT/lib/x86_64-linux-clang"
LD_LIBRARY_PATH="$L" "$QAIRT_SDK_ROOT/bin/x86_64-linux-clang/qnn-profile-viewer" --input_log "$LOCAL/profile_R.log" \
  > "$LOCAL/profile_R.txt" 2>&1 || true
sed -n '/Execute Stats (Average)/,/Execute Stats (Min)/p' "$LOCAL/profile_R.txt" | grep -E "NetRun|accelerator \(execute\)" || true

"$PY" - "$LOCAL" "$NPY" "$ONNX" <<'EOF'
import sys, numpy as np, onnxruntime as ort
from pathlib import Path
from PIL import Image
local, npy, onnx = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
f = next(local.glob("out_*_1/Result_0/sr.raw"))
assert f.stat().st_size == 3145728, f.stat().st_size
d = np.fromfile(f, "<f4").reshape(3, 512, 512)
ref = ort.InferenceSession(onnx, providers=["CPUExecutionProvider"]).run(None, {"lr": np.load(npy).astype(np.float32)})[0][0]
a, b = np.clip(d, 0, 1), np.clip(ref, 0, 1)
psnr = 10 * np.log10(1 / np.mean((a - b) ** 2))
cos = float((d.ravel() @ ref.ravel()) / np.linalg.norm(d) / np.linalg.norm(ref))
Image.fromarray((a.transpose(1, 2, 0) * 255 + 0.5).astype(np.uint8)).save(local / "sr_15r.png")
print(f"[smoke] {f.name} 3,145,728 B OK  finite {np.isfinite(d).all()}  cos {cos:.7f}  PSNR {psnr:.2f} dB  "
      f"({'PASS' if psnr >= 35 else 'FAIL'} vs 35 dB)  -> {local}")
EOF
