#!/usr/bin/env bash
# One command for the presentation: deck server + Windows browser.
#
#   bash 3_edge_demo/present.sh          # live runs on the attached OnePlus 15R
#   bash 3_edge_demo/present.sh --dry    # rehearsal: every run is a dry run, no phone needed
#
# Sets TZ=Asia/Kolkata (run stamps and the title badge in IST; the system clock is not touched),
# finds adb.exe and the phone's serial (or takes ADB / ADB_SERIAL from the environment), starts
# deck_server.py on 127.0.0.1:$PORT (default 8765) and opens http://localhost:$PORT in the Windows
# browser. Ctrl+C stops the server. Env: PY, ADB, ADB_SERIAL, PORT, RUN (run folder to start with).
set -euo pipefail
cd "$(dirname "$0")/.."
export TZ=Asia/Kolkata
PY="${PY:-$HOME/miniforge3/envs/esrgan/bin/python}"
ADB="${ADB:-/mnt/c/platform-tools-latest-windows/platform-tools/adb.exe}"
PORT="${PORT:-8765}"
DRY=""
for a in "$@"; do
  case "$a" in
    --dry) DRY="--dry" ;;
    *) echo "unknown option $a (use --dry)"; exit 2 ;;
  esac
done
[ -x "$PY" ] || { echo "python not found at $PY (set PY=...)"; exit 1; }
. 3_edge_demo/sdk_env.sh   # QAIRT_SDK_ROOT for the server's runs (this process and its children only)
if [ "$SDK_TIMER" = "runtime" ]; then
  echo "NPU TIMER: qnn-profile-viewer found; runs are timed by the runtime and graded"
else
  echo "NPU TIMER NOT AVAILABLE: no qnn-profile-viewer at $SDK_VIEWER; live runs will be wall-clock and not graded"
fi

if [ -z "$DRY" ]; then
  if [ ! -x "$ADB" ]; then
    echo "PHONE: adb.exe not found at $ADB (set ADB=...); live runs will fail, saved runs still work."
  else
    DEVS="$("$ADB" devices 2>/dev/null | tr -d '\r' | awk 'NR>1 && NF>=2 {print $1" "$2}')"
    if [ -n "${ADB_SERIAL:-}" ]; then
      STATE="$(printf '%s\n' "$DEVS" | awk -v s="$ADB_SERIAL" '$1==s {print $2}')"
    else
      COUNT="$(printf '%s\n' "$DEVS" | grep -c . || true)"
      if [ "$COUNT" = "1" ]; then
        ADB_SERIAL="$(printf '%s\n' "$DEVS" | awk '{print $1}')"
        STATE="$(printf '%s\n' "$DEVS" | awk '{print $2}')"
      else
        STATE=""
        echo "PHONE: $COUNT devices attached; set ADB_SERIAL=<serial>. Live runs will fail until then."
      fi
    fi
    case "${STATE:-}" in
      device) echo "PHONE: ${ADB_SERIAL} ready" ;;
      unauthorized) echo "PHONE NOT AUTHORISED: unlock the 15R and accept 'Allow USB debugging' for this laptop, then pick a video again." ;;
      "") if [ -n "${ADB_SERIAL:-}" ]; then echo "PHONE: ${ADB_SERIAL} is not attached; check the USB cable. Saved runs still work."; fi ;;
      *) echo "PHONE: ${ADB_SERIAL} is '${STATE}'; live runs need state 'device'." ;;
    esac
  fi
fi
export ADB ADB_SERIAL="${ADB_SERIAL:-}"

ARGS=(--port "$PORT" --py "$PY" --adb "$ADB")
[ -n "${ADB_SERIAL:-}" ] && ARGS+=(--serial "$ADB_SERIAL")
[ -n "$DRY" ] && ARGS+=(--dry)
[ -n "${RUN:-}" ] && ARGS+=(--run "$RUN")
"$PY" 3_edge_demo/deck_server.py "${ARGS[@]}" &
SRV=$!
trap 'kill $SRV 2>/dev/null || true' EXIT INT TERM
for _ in $(seq 1 50); do
  curl -sf "http://127.0.0.1:$PORT/api/health" >/dev/null 2>&1 && break
  kill -0 $SRV 2>/dev/null || { echo "deck_server.py did not start"; exit 1; }
  sleep 0.2
done
(cd /mnt/c && cmd.exe /c start "" "http://localhost:$PORT/" >/dev/null 2>&1) || echo "open http://localhost:$PORT/ in the Windows browser"
echo "deck: http://localhost:$PORT/  (Ctrl+C to stop)"
wait $SRV
