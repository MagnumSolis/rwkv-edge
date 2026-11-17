#!/usr/bin/env bash
# One command for the live eval: phone doctor, Real-ESRGAN x4 on three Kodak images on the
# 15R NPU, then Vision-RWKV + ESRGAN on the last image, and open that page.
#
#   bash 3_edge_demo/run_phone_demo.sh              # phone on USB, conda env esrgan active
#   bash 3_edge_demo/run_phone_demo.sh --dry-run    # no device: prints and validates every adb command
#
# Env overrides: REPEATS (phone R, default 20), HOST_REPEATS (laptop reference runs, default 3),
# IMAGES (default ~/rwkv-work/esrgan/images), LAST (image of the final page, default kodim23_512.png),
# PY (python, default python), ADB (adb path, else auto). Stops at the first failure (set -e;
# demo.py exits 1 on any phone STOP). Device dir /data/local/tmp/qnn/edge_demo only.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-python}"
R="${REPEATS:-20}"
HR="${HOST_REPEATS:-3}"
IMG="${IMAGES:-$HOME/rwkv-work/esrgan/images}"
LAST="${LAST:-$IMG/kodim23_512.png}"
DRY=""; OPEN="--open"
if [ "${1:-}" = "--dry-run" ]; then DRY="--dry-run"; OPEN=""; fi
ADBARG=(); [ -n "${ADB:-}" ] && ADBARG=(--adb "$ADB")

echo "=== 1/4 doctor"
if [ -z "$DRY" ]; then
  "$PY" 3_edge_demo/engines/phone_engine.py --doctor "${ADBARG[@]}"
else
  echo "(dry run: doctor needs the device, skipped)"
fi
n=2
for im in kodim19 kodim05; do
  echo "=== $n/4 ESRGAN x4 on $im (phone NPU vs laptop CPU)"
  "$PY" 3_edge_demo/demo.py --image "$IMG/${im}_512.png" --engine phone --models esrgan \
      --repeats "$R" --host-repeats "$HR" $DRY "${ADBARG[@]}"
  n=$((n + 1))
done
echo "=== 4/4 Vision-RWKV + ESRGAN on $(basename "$LAST") (opens the page)"
"$PY" 3_edge_demo/demo.py --image "$LAST" --engine phone --models vrwkv,esrgan \
    --repeats "$R" --host-repeats "$HR" $DRY $OPEN "${ADBARG[@]}"
echo "=== done; pages under ~/rwkv-work/demo_out/"
ls -1dt ~/rwkv-work/demo_out/2* | head -3
