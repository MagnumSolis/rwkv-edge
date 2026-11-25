# Sourced by run_video_demo.sh and present.sh (never by your shell profile): points THIS process and its
# children at the QAIRT SDK, so video_demo.py finds qnn-profile-viewer, the NPU runtime timer (decision D10).
# No global shell change. The viewer itself gets the SDK lib dir and a user-local libc++ on LD_LIBRARY_PATH
# only for its own subprocess (engines/video_phone.py::viewer_env), so the demo's Python is not affected.
# Sets SDK_TIMER=runtime when the viewer is usable, else SDK_TIMER=wall (runs fall back to wall-clock, not graded).
QAIRT_SDK_ROOT="${QAIRT_SDK_ROOT:-$HOME/qnn/qairt/2.51.0.260929}"
SDK_VIEWER="$QAIRT_SDK_ROOT/bin/x86_64-linux-clang/qnn-profile-viewer"
if [ -x "$SDK_VIEWER" ]; then
  export QAIRT_SDK_ROOT
  export QNN_SDK_ROOT="${QNN_SDK_ROOT:-$QAIRT_SDK_ROOT}"
  SDK_TIMER=runtime
else
  SDK_TIMER=wall
fi
