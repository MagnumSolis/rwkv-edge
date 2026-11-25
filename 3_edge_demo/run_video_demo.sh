#!/usr/bin/env bash
# One command for the video demo: a short clip through Vision-RWKV on the laptop (FP32) and on the
# OnePlus 15R NPU in ONE qnn-net-run call, then one offline page (opened unless --dry-run).
#
#   bash 3_edge_demo/run_video_demo.sh --dry-run    # no device calls; works out of the box
#   ADB_SERIAL=<serial> bash 3_edge_demo/run_video_demo.sh
#
# Env overrides:
#   PY          python (default: python; use ~/miniforge3/envs/esrgan/bin/python if the env is not active)
#   CLIP        video file (default ~/rwkv-work/demo_assets/clips/parrot_pan_30fps.mp4; built if missing)
#   FRAMES_DIR  folder of PNG/JPG frames instead of a clip (no ffmpeg needed)
#   N           frames (default 60, max 90)      FPS  clip frame rate (default 30)
#   ADB_SERIAL  adb serial (needed when more than one device is attached)   ADB  adb path
#   OUT_ROOT    parent of the run dir (default ~/rwkv-work/demo_out)
#   NO_OPEN=1   do not open the page in a browser (same as --no-open; used by deck_server.py)
# Extra arguments are passed to video_demo.py (e.g. --keep-stage, --first). --no-open is handled here.
# Does not touch the image demo (run_phone_demo.sh / demo.py).
set -euo pipefail
cd "$(dirname "$0")/.."
. 3_edge_demo/sdk_env.sh   # QAIRT_SDK_ROOT for the NPU runtime timer, this process and its children only
PY="${PY:-python}"
N="${N:-60}"
FPS="${FPS:-30}"
OUT_ROOT="${OUT_ROOT:-$HOME/rwkv-work/demo_out}"
DEFAULT_CLIP="$HOME/rwkv-work/demo_assets/clips/parrot_pan_30fps.mp4"
OPEN="--open"; ARGS=()
for a in "$@"; do
  if [ "$a" = "--dry-run" ]; then OPEN=""; fi
  if [ "$a" = "--no-open" ]; then OPEN=""; continue; fi
  ARGS+=("$a")
done
[ -n "${NO_OPEN:-}" ] && OPEN=""
[ -n "${ADB:-}" ] && ARGS+=(--adb "$ADB")
[ -n "${ADB_SERIAL:-}" ] && ARGS+=(--serial "$ADB_SERIAL")

if [ -n "${FRAMES_DIR:-}" ]; then
  SRC=(--frames-dir "$FRAMES_DIR")
else
  CLIP="${CLIP:-$DEFAULT_CLIP}"
  if [ ! -f "$CLIP" ] && [ "$CLIP" = "$DEFAULT_CLIP" ]; then
    echo "=== building the test clip (first run)"
    "$PY" 3_edge_demo/make_test_clip.py --out "$CLIP"
  fi
  SRC=(--clip "$CLIP")
fi
OUT="$OUT_ROOT/video_$(date +%Y%m%d_%H%M%S)"
echo "=== video demo: ${SRC[*]}, $N frames at $FPS fps -> $OUT"
"$PY" 3_edge_demo/video_demo.py "${SRC[@]}" --n-frames "$N" --fps "$FPS" --out "$OUT" $OPEN "${ARGS[@]}"
echo "=== done; page: $OUT/index.html"
