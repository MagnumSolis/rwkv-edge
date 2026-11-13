#!/usr/bin/env bash
# ============================================================================
# Vision-RWKV-Tiny on the OnePlus 15R Hexagon v81 NPU (or a Galaxy S23, v73): demo + evaluation run.
#
# Runs the same 50 held-out ImageNet-val frames through three deployments and
# pulls EVERY output tensor back to the host for scoring:
#
#   fp32_snpe   FP32 cumsum DLC, SNPE runtime (--use_dsp)        [S1 speed row]
#   mixed_snpe  mixed INT16 act / INT8 wt DLC, SNPE runtime      [S1 memory row]
#   fp16_qnn    same FP32 cumsum graph as a QNN HTP context binary compiled
#               with fp16 relaxed precision for SM8845 (qnn-net-run
#               --retrieve_context): whole-graph execution, no per-op SNPE
#               dispatch. New in Nov 2026; motivated by the AI Hub run
#               (4.76 ms on a Galaxy S26, branch lakshit/aihub-cloud-track).
#
# Then scores them with scripts/eval_outputs.py (cosine vs host FP32, ImageNet
# top-1, top-1 agreement) and extracts runtime-reported per-frame latency.
#
# Lineage: ~/demo_benchmark.sh v5 (verified on the phone Oct 24, 2026). Kept:
# SNPE input lists are ABSOLUTE device paths with NO "# tensor" header
# (pitfall 9); wall time is measured on the HOST (pitfall 14); cumsum DLCs
# take raw NHWC [1,224,224,3] input (pitfall 12); quantized DLC prints the
# source graph name "vrwkv_cumsum_fp32_ovr" (pitfall 15).
#
# Usage:   bash scripts/demo_device.sh            # all three variants
#          ONLY="fp16_qnn" bash scripts/demo_device.sh
#          ANDROID_SERIAL=<serial> bash scripts/demo_device.sh   # two phones on USB
# Phones:  the SoC is read from the device (ro.soc.model) and picks the
#          matching HTP stub/skel and QNN context binary:
#            SM8845  OnePlus 15R, Hexagon v81 (the project target)
#            SM8550  Galaxy S23, Snapdragon 8 Gen 2, Hexagon v73 (second phone;
#                    compile first: SOC=SM8550 bash 2_qnn_hardware_deployment/compile_qnn_fp16.sh)
# Needs:   phone on USB with debugging allowed (adb devices shows "device"),
#          conda envs `qnn` and `torch` on the host, artifacts listed below.
# ============================================================================
set -uo pipefail

QAIRT_SDK_ROOT="${QAIRT_SDK_ROOT:-$HOME/qnn/qairt/2.51.0.260929}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
FP32_DLC="${FP32_DLC:-$HOME/qnn/vrwkv_cumsum_fp32.dlc}"
MIXED_DLC="${MIXED_DLC:-$HOME/qnn/cumsum_ptq/vrwkv_cumsum_all_int16.dlc}"
BENCH_NCHW="${BENCH_NCHW:-$HOME/qnn/real_bench}"        # .npy + manifest (host scoring)
BENCH_NHWC="${BENCH_NHWC:-$HOME/qnn/real_bench_nhwc}"   # raw NHWC .bin (device input)
REF_ONNX="${REF_ONNX:-$HOME/qnn/vrwkv_tiny_cumsum_static.onnx}"
CKPT="${CKPT:-$HOME/qnn/ckpts/vrwkv_t_in1k_224.pth}"
ONLY="${ONLY:-fp32_snpe mixed_snpe fp16_qnn}"

DEV="/data/local/tmp/qnn/eval"
TS="$(date +%Y%m%d_%H%M%S)"
LOG="$HOME/qnn/eval_run_$TS"; mkdir -p "$LOG"
say(){ printf '\n===== %s =====\n' "$*" | tee -a "$LOG/run.log"; }
die(){ printf '\n!! %s\n' "$*" | tee -a "$LOG/run.log" >&2; exit 1; }
exec > >(tee -a "$LOG/run.log") 2>&1

### 0. preflight ##############################################################
say "0. PREFLIGHT"
adb get-state >/dev/null 2>&1 || die "no device: plug in the phone, allow USB debugging, check 'adb devices'"
adb devices -l
adb shell getprop ro.product.model
SOC="$(adb shell getprop ro.soc.model | tr -d '\r')"
echo "SoC: $SOC"
case "$SOC" in
  SM8845) HV=V81; HDIR=hexagon-v81
          QNN_CTX="${QNN_CTX:-$HOME/qnn/qnn_route/ctx/vrwkv_cumsum_fp16_htp.SM8845.bin}" ;;
  SM8550) HV=V73; HDIR=hexagon-v73
          QNN_CTX="${QNN_CTX:-$HOME/qnn/qnn_route/SM8550/ctx/vrwkv_cumsum_fp16_htp.SM8550.bin}" ;;
  *) die "unsupported SoC '$SOC' (known: SM8845, SM8550)" ;;
esac
printf 'model=%s\nsoc=%s\nhtp=%s\nqnn_ctx=%s\n' "$(adb shell getprop ro.product.model | tr -d '\r')" \
  "$SOC" "$HV" "$QNN_CTX" > "$LOG/device.txt"
for f in "$FP32_DLC" "$MIXED_DLC" "$QNN_CTX" "$REF_ONNX" "$CKPT" "$BENCH_NCHW/manifest.json"; do
  [ -f "$f" ] || die "missing artifact: $f"
done
mapfile -t FRAMES < <(find "$BENCH_NHWC" -maxdepth 1 -type f -size 602112c -name '*.bin' | sort)
[ "${#FRAMES[@]}" -eq 50 ] || die "expected 50 NHWC frames in $BENCH_NHWC, found ${#FRAMES[@]}"
echo "frames: ${#FRAMES[@]} (NHWC raw float32, 602,112 B each)"

### 1. runtime + artifacts to the phone ######################################
say "1. PUSH RUNTIME (adb push --sync skips unchanged files)"
adb shell mkdir -p "$DEV/frames"
A="$QAIRT_SDK_ROOT/lib/aarch64-android"; H="$QAIRT_SDK_ROOT/lib/$HDIR/unsigned"
for f in "$QAIRT_SDK_ROOT/bin/aarch64-android/snpe-net-run" "$QAIRT_SDK_ROOT/bin/aarch64-android/qnn-net-run" \
         "$A/libSNPE.so" "$A/libSnpeHtpPrepare.so" "$A/libSnpeHtp${HV}Stub.so" \
         "$A/libQnnHtp.so" "$A/libQnnHtp${HV}Stub.so" "$A/libQnnSystem.so" "$A/libQnnHtpPrepare.so" \
         "$H/libSnpeHtp${HV}Skel.so" "$H/libQnnHtp${HV}Skel.so" "$H/libQnnHtp${HV}.so" \
         "$FP32_DLC" "$MIXED_DLC" "$QNN_CTX"; do
  adb push --sync "$f" "$DEV/" >/dev/null || die "push failed: $f"
done
adb shell chmod 755 "$DEV/snpe-net-run" "$DEV/qnn-net-run"
for f in "${FRAMES[@]}"; do adb push --sync "$f" "$DEV/frames/" >/dev/null; done
# SNPE list: absolute device paths, no header (pitfall 9).
: > "$LOG/list_snpe.txt"
for f in "${FRAMES[@]}"; do echo "$DEV/frames/$(basename "$f")" >> "$LOG/list_snpe.txt"; done
# QNN list: "# <tensor name>" header, then one path per frame (AGENTS.md 4a).
echo "# input" > "$LOG/list_qnn.txt"
for f in "${FRAMES[@]}"; do echo "$DEV/frames/$(basename "$f")" >> "$LOG/list_qnn.txt"; done
adb push "$LOG/list_snpe.txt" "$LOG/list_qnn.txt" "$DEV/" >/dev/null
ENV="cd $DEV && export LD_LIBRARY_PATH=$DEV && export ADSP_LIBRARY_PATH=\"$DEV;/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp;/dsp\""

wall(){ # host-side wall clock around one adb call (pitfall 14)
  local t0 t1; t0=$(date +%s%N); adb shell "$1"; local rc=$?; t1=$(date +%s%N)
  echo "WALL_MS=$(( (t1-t0)/1000000 )) rc=$rc"; return $rc
}

run_snpe(){ # $1 variant  $2 dlc basename
  say "RUN $1 (SNPE, --use_dsp, high_performance, detailed profiling as in S1)"
  wall "$ENV && rm -rf out_$1 && ./snpe-net-run --container $2 --input_list list_snpe.txt \
        --output_dir out_$1 --use_dsp --perf_profile high_performance \
        --profiling_level detailed > out_$1.log 2>&1" \
    | tee "$LOG/$1_wall.txt"
  adb shell "tail -n 3 $DEV/out_$1.log"
  adb pull "$DEV/out_$1" "$LOG/$1" >/dev/null && adb pull "$DEV/out_$1.log" "$LOG/" >/dev/null
  # 2.51 writes SNPEDiag_0.log (older SDKs: SNPEDiag.log).
  local diag; diag=$(ls "$LOG/$1"/SNPEDiag*.log 2>/dev/null | head -1)
  if [ -n "$diag" ]; then
    conda run -n qnn "$QAIRT_SDK_ROOT/bin/x86_64-linux-clang/snpe-diagview" \
      --input_log "$diag" --output "$LOG/$1_diag.csv" > "$LOG/$1_diagview.txt" 2>&1
  fi
}

run_qnn(){ # $1 variant  $2 context binary basename
  say "RUN $1 (QNN HTP context binary, high_performance)"
  wall "$ENV && rm -rf out_$1 && ./qnn-net-run --backend libQnnHtp.so --retrieve_context $2 \
        --input_list list_qnn.txt --output_dir out_$1 --perf_profile high_performance \
        --profiling_level basic --log_level warn > out_$1.log 2>&1" | tee "$LOG/$1_wall.txt"
  adb shell "tail -n 3 $DEV/out_$1.log"
  adb pull "$DEV/out_$1" "$LOG/$1" >/dev/null && adb pull "$DEV/out_$1.log" "$LOG/" >/dev/null
  local prof; prof=$(ls "$LOG/$1"/qnn-profiling-data*.log 2>/dev/null | head -1)
  if [ -n "$prof" ]; then
    conda run -n qnn "$QAIRT_SDK_ROOT/bin/x86_64-linux-clang/qnn-profile-viewer" \
      --input_log "$prof" --output "$LOG/$1_profile.csv" > "$LOG/$1_profile.txt" 2>&1
  fi
}

### 2. runs ###################################################################
VARIANTS=()
for v in $ONLY; do
  case "$v" in
    fp32_snpe)  run_snpe fp32_snpe  "$(basename "$FP32_DLC")"  && VARIANTS+=("--variant" "fp32_snpe=$LOG/fp32_snpe") ;;
    mixed_snpe) run_snpe mixed_snpe "$(basename "$MIXED_DLC")" && VARIANTS+=("--variant" "mixed_snpe=$LOG/mixed_snpe") ;;
    fp16_qnn)   run_qnn  fp16_qnn   "$(basename "$QNN_CTX")"   && VARIANTS+=("--variant" "fp16_qnn=$LOG/fp16_qnn") ;;
    *) die "unknown variant $v" ;;
  esac
done

### 3. score on the host ######################################################
say "3. ACCURACY (cosine vs host FP32, ImageNet top-1)"
conda run -n torch python "$REPO/scripts/eval_outputs.py" --bench "$BENCH_NCHW" --onnx "$REF_ONNX" \
  --ckpt "$CKPT" --cache "$HOME/qnn/qnn_route/ref_fp32_bench50.npy" "${VARIANTS[@]}" --out "$LOG/eval.json"

say "4. LATENCY (runtime-reported, per frame)"
python3 "$REPO/scripts/latency_stats.py" "$LOG"

say "DONE. Everything is in $LOG (send that folder back for the write-up)."
