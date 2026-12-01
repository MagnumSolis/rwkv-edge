# Runbook: the one-hour phone session (OnePlus 15R, SM8845)

> 2026-11-17: the phone hour runs REMOTELY on Aditya's native-Ubuntu laptop. Use
> `3_edge_demo/ADITYA_RUN.md` (copy-paste, native adb). This runbook stays as the WSL version.

> Updated 2026-11-17 by Aditya: read HANDOFF_FROM_ADI.md first. ESRGAN now has a tested SM8845
> QNN binary (`--route auto` uses it, ~300 ms/frame, PSNR 69 dB); the device dir is
> `/data/local/tmp/qnn/edge_demo` (Aditya's `/data/local/tmp/qnn/demo` already exists and must stay).

Goal: two screen-recorded demo takes with both models on the NPU, plus a VRWKV sanity check
against doc 18, within 60 minutes. Ordered by risk: ESRGAN (the heavy, least-exercised model) runs first, right after the
doctor, so a failure there costs minutes, not the session; its SNPE comparison run is a
diagnostic only. The spare Kodak image row was dropped to make room for the diagnostic.

Before the phone arrives (laptop, no phone): everything below the line "T-0" must already be
true. Commands run in WSL, env `esrgan`, from `~/rwkv-edge`.

    conda activate esrgan && cd ~/rwkv-edge
    python 3_edge_demo/fetch_assets.py --skip_download          # ALL OK
    python 3_edge_demo/demo.py --image ~/rwkv-work/esrgan/images/kodim23_512.png --engine phone --dry-run   # D4 PASS
    ls /mnt/c/platform-tools-latest-windows/platform-tools/adb.exe   # adb present

Variables used below: `ADB=/mnt/c/platform-tools-latest-windows/platform-tools/adb.exe`,
`DEV=/data/local/tmp/qnn/edge_demo` (ours; nothing outside it is ever touched), `LIBDIR` = where the
doctor finds qnn-net-run (expected `/data/local/tmp/qnn/eval`, left by `scripts/demo_device.sh`).
Rule for every pulled output: file size must equal the manifest bytes (VRWKV features.raw
150,528 B; ESRGAN output_0.raw 3,145,728 B) before anything is scored or shown. The engine
enforces this (`decode_outputs`); check it by eye too in the pulled folder.

| Minute | Step | Command / check | Pass criterion |
|---|---|---|---|
| 0-3 | Connect | USB cable, "Allow USB debugging" on the phone. `$ADB devices -l` | one line ending in `device`, model CPH2767 |
| 3-6 | Doctor | `python 3_edge_demo/demo.py --image ~/rwkv-work/esrgan/images/kodim23_512.png --engine phone --models vrwkv --repeats 2` (runs the doctor first; stop reading after the `[doctor]` lines if anything is missing) | `ro.soc.model` = SM8845; `qnn: complete` and `snpe: complete` in LIBDIR; both `--help` files saved under `C:\rwkv-demo-stage\<ts>\doctor\`; timing flags line printed (decision D7) |
| 6-12 | **ESRGAN qnn run (the demo path; tested by Aditya on 17 Nov, PSNR 69.18 dB, about 300 ms/frame)** | `python 3_edge_demo/demo.py --image ~/rwkv-work/esrgan/images/kodim23_512.png --engine phone --models esrgan --route qnn --repeats 5` | runner log `out_esrgan_1.log` has no error; `Result_0/sr.raw` = 3,145,728 B (check the size before scoring); PSNR vs host >= 35 dB (expect about 69 dB); page shows a sharp 512 image; per-frame time in the 300 ms band. **If it fails:** copy the verbatim error from `C:\rwkv-demo-stage\<ts>\pull\esrgan\out_esrgan_1.log` and the `[phone] STOP:` line into PLAN.md section 7, then CONTINUE with VRWKV; the ESRGAN fallback decision goes back to Lakshit after the session. |
| 12-22 | **Diagnostic (NOT part of the demo): 15R vs S26 gap, handoff section 4.** Same image, the AI Hub DLC through SNPE | `python 3_edge_demo/demo.py --image ~/rwkv-work/esrgan/images/kodim23_512.png --engine phone --models esrgan --route snpe --repeats 5` | `Result_0/output_0.raw` = 3,145,728 B before scoring; PSNR >= 35 dB. Record the differential per-frame ms for BOTH routes (qnn from the previous row, snpe from this one) in PLAN.md section 7 as "diagnostic". A failure here is informative, not blocking: capture the verbatim error and move on. 10 minutes hard cap. |
| 22-28 | VRWKV sanity vs doc 18 (5 bench frames) | Run the snippet in section "Snippets" (uses `PhoneEngine.run_model` on `real_bench/frame_000..004.npy`, route qnn, R=5, and compares with the host features saved by gate D1) | cosine >= 0.99998 on each of the 5 frames (doc 18 min 0.999980); per-frame time in the 25 to 30 ms band of doc 18 (differential, R=5) |
| 28-36 | Full demo take 1 (screen-record) | `python 3_edge_demo/demo.py --image ~/rwkv-work/esrgan/images/kodim23_512.png --engine phone --route auto --repeats 20 --open` | page opens; VRWKV top-1 macaw on both columns; cosine >= 0.9999; ESRGAN PSNR >= 35 dB; all phone cells filled, no "not run" |
| 36-44 | Full demo take 2 (screen-record), a different image | `python 3_edge_demo/demo.py --image <Lakshit's own photo or kodim19_512.png> --engine phone --route auto --repeats 20 --open` | same criteria; kodim19 host top-1 = beacon (74.0%, measured 17 Nov) |
| 44-48 | Pull logs | Already pulled per run under `C:\rwkv-demo-stage\<ts>\pull\<model>\` (runner stdout log, `qnn-profiling-data_0.log` / `execution_metadata.yaml` / `SNPEDiag_0.log`, Result_0). Copy the whole `C:\rwkv-demo-stage` folder to `~/rwkv-work/demo_phone_2026-11-XX/` plus `~/rwkv-work/demo_out/<ts>/` (pages + results.json). | folder sizes > 0; results.json has `phone_status: ok` |
| 48-52 | Clean up OUR dir only | `$ADB shell "rm -rf /data/local/tmp/qnn/edge_demo"` (never touch `/data/local/tmp/qnn/eval` or anything else) | `$ADB shell "ls /data/local/tmp/qnn"` still lists Aditya's dirs |
| 52-60 | Hand the phone back; write the numbers into PLAN.md section 7 (job: the per-frame ms, round trip, cosine, PSNR, timing mode and label) | - | every number traced to a results.json |

## What the doctor needs to find on the phone (else the P4 kit must supply it)

qnn route (VRWKV binary, later ESRGAN binary): `qnn-net-run`, `libQnnHtp.so`, `libQnnSystem.so`,
`libQnnHtpV81Stub.so`, `libQnnHtpV81Skel.so` (+ `libQnnHtpV81.so`, `libQnnHtpPrepare.so` optional),
all in one LIBDIR. snpe route (VRWKV DLC, ESRGAN DLC): `snpe-net-run`, `libSNPE.so`,
`libSnpeHtpV81Stub.so`, `libSnpeHtpV81Skel.so` (+ `libSnpeHtpPrepare.so`). These are exactly what
`scripts/demo_device.sh` pushed to `/data/local/tmp/qnn/eval` on Nov 14; if that dir survived,
nothing needs pushing. If anything is missing: the doctor prints the list; the files come from
Aditya's `~/qnn/qairt/2.51.0.260929/lib/aarch64-android/` and `lib/hexagon-v81/unsigned/` (P4).

## Timing modes (decision D7)

The doctor saves `qnn-net-run --help` and `snpe-net-run --help`. If `--num_inferences` is in the
help, the timing run uses `--num_inferences R+1` (and `--keep_num_outputs 1` if present) on a
1-input list, and a separate 1-input run supplies the output to pull. Check
`execution_metadata.yaml` -> `inferences_completed` = R+1 in the pulled timing folder. Otherwise
the list method is used (R+1 copies of the frame) and the ESRGAN number on the page carries the
label "includes writing each 3.1 MB output to phone storage (upper bound)".

## Snippets

VRWKV sanity on 5 bench frames (step 14-22), run in `esrgan` env from `~/rwkv-edge`:

    python - <<'EOF'
    import sys, numpy as np; sys.path.insert(0, "3_edge_demo/engines")
    from phone_engine import PhoneEngine
    from pathlib import Path
    eng = PhoneEngine(); eng.doctor()
    ref = np.load(Path("~/rwkv-work/demo_assets/gate_d1.host_feats.npy").expanduser())
    for i in range(5):
        x = np.load(Path(f"~/rwkv-work/frames/real_bench/frame_{i:03d}.npy").expanduser())
        r = eng.run_model("vrwkv", x, route="qnn", repeats=5, verify_sha=(i == 0))
        a, b = r["outputs"][0].ravel().astype(np.float64), ref[i].ravel().astype(np.float64)
        print(i, "cosine", a @ b / (np.linalg.norm(a) * np.linalg.norm(b)), "ms/frame", round(r["per_frame_ms"], 2))
    EOF

If `adb devices` shows `unauthorized`: unlock the phone, accept the dialog, rerun. If it shows
nothing: try another cable/port, `$ADB kill-server && $ADB devices`.

## Video demo (for Aditya, native Ubuntu + OnePlus 15R)

Added 2026-11-24 on branch `demo/video` (decision D10 in PLAN.md). A 2 s, 30 fps clip (60 frames)
goes through Vision-RWKV on the laptop (FP32) and on the 15R NPU in ONE `qnn-net-run` call. One
offline page shows a player with the phone and laptop labels, a filmstrip, cosine and NPU ms per frame
against the 33.3 ms budget, and summary cards. The image demo above is unchanged and stays the fallback.

### 1. Set up once (laptop, no phone needed, about 5 min)

    cd ~/rwkv-edge && git fetch && git switch demo/video && git pull
    conda activate esrgan
    pip install imageio imageio-ffmpeg          # reads/writes mp4; skip it and use FRAMES_DIR below if pip is not possible
    python 3_edge_demo/make_test_clip.py --png-dir ~/rwkv-work/demo_assets/clips/parrot_frames
    bash 3_edge_demo/run_video_demo.sh --dry-run

The clip lands in `~/rwkv-work/demo_assets/clips/parrot_pan_30fps.mp4`, a slow pan over the Kodak
macaws. The same 60 frames are also written as PNGs in `parrot_frames/`. The dry run makes no device
calls. It prints the 11 adb commands the live run will issue and writes a page with a purple
"DRY RUN - SIMULATED PHONE" banner on every section. Expect `agreement 60/60`, NPU mean about
26.6 ms and `exit 0`. Those numbers are simulated from the Nov 14 profile, not measured.

For the real per-frame NPU timer, the laptop needs `qnn-profile-viewer`. It is found automatically
in `~/qnn/qairt/2.51.0.260929/bin/x86_64-linux-clang/`, or via `$QNN_SDK_ROOT` / `$QAIRT_SDK_ROOT`.
Without it, the page says "wall-clock incl. overhead, runtime timer unavailable".

### 2. Before the live run (phone and screen)

- Close other apps on the phone. Keep it plugged in, with the screen on and unlocked. Use
  Developer options > Stay awake, and turn battery saver off.
- `adb devices -l` must show the 15R as `device`. Note its serial. If more than one device is listed,
  the demo refuses to run until you pass the serial.
- Before screen-recording, put the BROWSER window in front. The 17 Nov recording showed only the
  terminal because the page opened behind it. Start the recording, then run the command.

### 3. Live run (wall time not measured yet; the dry run takes about 4 s here)

    ADB_SERIAL=<serial> bash 3_edge_demo/run_video_demo.sh
    # your own clip:   CLIP=~/my_clip.mp4 ADB_SERIAL=<serial> bash 3_edge_demo/run_video_demo.sh
    # without ffmpeg:  FRAMES_DIR=~/rwkv-work/demo_assets/clips/parrot_frames ADB_SERIAL=<serial> bash 3_edge_demo/run_video_demo.sh
    # fewer frames:    N=50 ADB_SERIAL=<serial> bash 3_edge_demo/run_video_demo.sh

The page opens with `xdg-open`, and its path is printed:
`~/rwkv-work/demo_out/video_<ts>/index.html`. Next to it are `results.json` (every number shown),
`thumbs/` and `phone/pull/` (Result_i outputs, `run.log`, `qnn-profiling-data_0.log`, and
`fp16_qnn_profile.csv` if the viewer ran).

To rebuild a page later without the phone:

    python 3_edge_demo/video_demo.py --from-run ~/rwkv-work/demo_out/video_<ts> --open

The adb sequence of one live run (S = serial, R = /data/local/tmp/qnn/edge_demo/video_<ts>):

1. `adb -s S get-state` (or `adb devices -l` when no serial is given).
2. `getprop ro.soc.model`, then `ls` of the QNN runtime in `/data/local/tmp/qnn/eval` (read-only).
3. Remote size + sha256 of the context binary. It is pushed only if the phone copy differs.
4. ONE push of the inputs folder: N raws + list.txt.
5. One check that `R/inputs/list.txt` and N `frame_*.raw` are there.
6. ONE `qnn-net-run` call over the N frames.
7. ONE pull of `R/out`, plus `run.log`.
8. `rm -rf R`. The binary stays in `edge_demo/` for the next run.

Every call carries `-s S`, with a timeout of 30, 60 or 180 s.

### 4. What a good live run looks like

| Item | Expected | Where it comes from |
|---|---|---|
| Timing method line | `runtime timer: qnn-net-run NetRun per-execute time` | profile viewer found |
| NPU per frame (mean, warm-up excluded) | about 26 to 31 ms | docs/18 NetRun 26.66 ms; image demo 28.1 to 30.8 ms (17 Nov) |
| Frames within 33.3 ms | most or all of N-1 | same |
| Cosine phone vs laptop | about 0.99999 (min >= 0.99998) | docs/18: mean 0.999995, min 0.999980 |
| Top-1 agreement | N/N (60/60) | docs/18: 50/50 agreement |
| Label changes on the parrot clip | 0 (laptop: macaw on 60/60 frames, measured here) | this branch, dry run |
| Warm-up frame 0 | a few ms slower, marked amber, excluded | Nov 14 profile: 29.08 ms |
| adb overhead card | push, one call, pull in ms; NOT NPU time | this run |

### 5. If something fails

Copy the verbatim `[phone] STOP:` message first, then act:

| Message | Meaning | What to do |
|---|---|---|
| `cannot write mp4` / `No module named 'imageio'` | imageio-ffmpeg is not installed | `pip install imageio imageio-ffmpeg`, or use `FRAMES_DIR=...parrot_frames` |
| `more than one device attached: [...]` | two phones or an emulator are attached | `ADB_SERIAL=<serial>` (or `--serial`) |
| `no usable device` / `unauthorized` | phone locked or USB debugging not accepted | unlock, accept the dialog, `adb kill-server && adb devices -l` |
| `ro.soc.model is '...', expected SM8845` | wrong phone | use the 15R |
| `QNN runtime incomplete in /data/local/tmp/qnn/eval` | runtime libs gone | push them as in "What the doctor needs to find" above; the image demo needs them too |
| `remote check unavailable, pushing binary` | the phone has no `stat` / `sha256sum` | not an error: the binary is pushed (26.7 MB) and the run goes on |
| `pushed inputs not where qnn-net-run expects them` + an `ls -R` listing | the input folder push landed somewhere else (for example nested as `inputs/inputs`) or files are missing (check A6) | send the message and listing to Lakshit; fall back to the image demo |
| `qnn-net-run over N frames ... failed` + `run.log tail` | the runner failed on the phone | retry once with `N=50` (the Nov 14 run used 50 frames); else fall back |
| `adb timed out after 180 s` | USB stalled | replug the cable, retry once |
| Timing line says `wall-clock incl. overhead, runtime timer unavailable` | no qnn-profile-viewer, or it failed | the page is still valid but labelled; `export QNN_SDK_ROOT=~/qnn/qairt/2.51.0.260929` then `--from-run` (re-reads the profile) |

**Fallback (the image demo, unchanged, tested 17 Nov):**

    bash 3_edge_demo/run_phone_demo.sh
    # VRWKV only, one image:
    python 3_edge_demo/demo.py --image ~/rwkv-work/esrgan/images/kodim23_512.png --engine phone --models vrwkv --open

### 6. Cleanup (after the session)

    python 3_edge_demo/video_demo.py --cleanup --serial <serial>

This removes `/data/local/tmp/qnn/edge_demo` only. That is the video and image demos' scratch dir,
and the image demo re-pushes its binary when needed. `eval`, `demo` and everything else are never
touched. `/data/local/tmp/edge_demo_adi` (about 160 MB, 17 Nov) is still yours to remove by hand.
Commit nothing from the run: pages, clips, raws and outputs stay out of git.
