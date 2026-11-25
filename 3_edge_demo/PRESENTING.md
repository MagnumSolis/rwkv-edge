# Presenting the deck (eval, Room 1220)

## Start (one command, in WSL)

```bash
cd ~/rwkv-edge && bash 3_edge_demo/present.sh
```

It opens http://localhost:8765 in the Windows browser. Press `f` for full screen. Check its first lines:

- `PHONE: 3C167P001DX00000 ready`: the phone is connected and authorised.
- `NPU TIMER: qnn-profile-viewer found`: new runs are timed by the runtime and graded. If it says
  `NPU TIMER NOT AVAILABLE`, live runs still work but scene 6 shows them as wall-clock, not graded.

## Keys

| Key | Does |
|---|---|
| Right, Space, PageDown | next build step, then next scene |
| Left, PageUp | back |
| 1 to 9, Home, End | jump to scene 1 to 9, first, last |
| 1 then 0, 1 then 1 (quickly) | jump to scene 10 (Impact), 11 (Thank you) |
| p | presenter notes, timer, target time per scene |
| b | blank screen |
| r | replay the scene's build |
| f | full screen |
| L | load a saved run (needs the server) |
| k, comma, full stop | scene 5: play / pause, step one frame back / forward |

Scenes 2 and 5 have their own buttons and sliders (scene 2: Attention / Bi-WKV, click a patch, the decay and
image-side sliders; scene 5: patches, overlay, Play, scrubber, full screen, click the timeline). Using them never
changes the slide. After dragging a slider, the arrow keys move slides again.

Scene P (Pick a video): click a clip. A live run takes about 20 s; then the deck opens scene 4 with the new run.

## If something fails, in this order

1. Run the same clip once more (click it again).
2. Press `L` and load the saved run of the same clip (the list shows clip, time and timing method;
   prefer a "runtime timer" run).
3. `present.sh --dry` is NOT for the eval: every scene would say DRY RUN.
4. Open a saved deck as a file, no server: double-click `C:\rwkv-demo-clips\deck_offline.html`
   (or any run folder's `deck.html`). Everything but live runs works.
5. The old page: `video_demo_15r_2026-11-25_index.html` from the release `edge-demo-video-15r-run-2026-11-25`.
6. Last resort: `C:\rwkv-demo-clips\deck_backup.pdf` (every scene, all build steps shown).

## Phone checklist (before starting)

- Battery above 80 %, battery saver off.
- USB cable in; USB debugging authorised for this PC ("Always allow from this computer").
- Screen unlocked before running present.sh; keep it awake (Developer options: Stay awake).
- Warm-up, about 10 minutes before: one live run of the clip you will show. It checks the phone and the timer,
  and caches the clip (a first read from C: once took 30 s instead of 16 s). Do not run many clips back to back
  just before the talk: a warm phone runs slower.

## "unauthorized"

`present.sh` prints `PHONE NOT AUTHORISED: ...` (and `adb.exe devices -l` shows `3C167P001DX00000 unauthorized`).
Fix: unlock the phone and accept the "Allow USB debugging?" prompt, ticking "Always allow". No prompt? Unplug and
replug the cable; if still none, Developer options: Revoke USB debugging authorisations, replug, accept. Then pick
the video again (no restart needed).

## Stop

Ctrl+C in the terminal running present.sh. If port 8765 stays busy: `pkill -f deck_server.py`.

## After the eval (phone cleanup; print, do not run during the eval)

```bash
cd ~/rwkv-edge
~/miniforge3/envs/esrgan/bin/python 3_edge_demo/video_demo.py --cleanup --serial 3C167P001DX00000   # removes /data/local/tmp/qnn/edge_demo
/mnt/c/platform-tools-latest-windows/platform-tools/adb.exe -s 3C167P001DX00000 shell "rm -rf /data/local/tmp/edge_demo_adi"
```

Nothing else on the phone (`/data/local/tmp/qnn/eval`, `/data/local/tmp/qnn/demo`) is touched.
