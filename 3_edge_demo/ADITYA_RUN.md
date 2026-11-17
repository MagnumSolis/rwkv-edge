# ADITYA_RUN: the remote phone hour, copy-paste (OnePlus 15R, native Ubuntu)

For Aditya, on his native-Ubuntu laptop (native `adb`, conda env `esrgan`, `~/rwkv-work`
rebuilt with symlinks as in HANDOFF_FROM_ADI.md section 5). The phone engine detects native
Linux by itself (`/proc/version` has no "microsoft"): it uses `adb` from PATH, pushes and pulls
straight from Linux paths, keeps every pulled file inside `~/rwkv-work/demo_out/<ts>/phone/`, and
opens pages with `xdg-open`. Phone side: writes only to `/data/local/tmp/qnn/edge_demo`;
runtime is used read-only from `/data/local/tmp/qnn/eval`.

Time: about 18 minutes expected, at most 25 minutes with the phone on USB (the SNPE diagnostic
has a 10-minute slot that normally needs 2 to 3). Upload happens after the phone is unplugged.

**Rules.** Never touch `/data/local/tmp/qnn/demo`, `/data/local/tmp/qnn/eval`,
`/data/local/tmp/edge_demo_adi` or anything else outside `edge_demo`. Commit nothing. On any
failure: copy the verbatim error line(s) (`[phone] STOP: ...`, and the runner log under
`~/rwkv-work/demo_out/<ts>/phone/pull/<model>/out_<model>_1.log`), then continue with the next
step; if ESRGAN fails, VRWKV and the takes still go ahead with `--models vrwkv`.

Expected values come from: docs/18 run B (VRWKV on this phone, Nov 14), HANDOFF_FROM_ADI.md
section 4 (your ESRGAN smoke run, Nov 17), 3_edge_demo/PLAN.md P2 (AI Hub S26).

## 0. Start the screen recorder now (records everything below)

SimpleScreenRecorder (`sudo apt install simplescreenrecorder`) or OBS (`sudo apt install obs-studio`).
Record the whole screen, terminal on the left and the browser on the right, MP4 (H.264), 1080p
30 fps. Save as `~/rwkv-work/edge_demo_15r_2026-11-17.mp4` (keep it under 2 GB for GitHub).
If you prefer, record only the two takes in step 6; the rest is in the logs anyway.

## 1. Update and assets (0 to 2 min)

    touch ~/rwkv-work/.phone_hour_start
    cd ~/rwkv-edge && git fetch && git switch demo/edge-showcase && git pull
    conda activate esrgan
    python 3_edge_demo/fetch_assets.py
    ls -l ~/rwkv-work/esrgan/images/kodim23_512.png ~/rwkv-work/esrgan/onnx/esrgan_x4_128.onnx

Expect: `[OK ]` on all four lines and `ALL OK`. New for you: `esrgan_snpe` (the AI Hub DLC,
67,748,288 B, sha f7de2a94...) now downloads from the private release
`edge-demo-esrgan-aihub-dlc-2026-11-17`. Both `ls` targets exist (you built them for P4).

## 2. Doctor (2 to 3 min)

Phone on USB, unlocked, charged, "Allow USB debugging" accepted.

    adb devices -l
    python 3_edge_demo/engines/phone_engine.py --doctor

Expect: `host OS native; device CPH2767 (SM8845); LIBDIR /data/local/tmp/qnn/eval;
missing {'qnn': [], 'snpe': []}`, exit 0. It also prints `qnn-net-run --help saved; timing flags
found: ...` for both runners (decision D7): note what it says.

## 3. ESRGAN on the NPU, qnn route, three Kodak images (3 to 7 min)

    for im in kodim23 kodim19 kodim05; do
      python 3_edge_demo/demo.py --image ~/rwkv-work/esrgan/images/${im}_512.png \
        --engine phone --models esrgan --repeats 20 --host-repeats 3 || break
    done

Expect per image: `[esrgan] route qnn asset esrgan_x4_128_htp.SM8845.bin`; the decoder accepts
`sr.raw` (3,145,728 B; a size mismatch is a STOP by design); PSNR vs host about 69.18 dB
(kodim23) and 68.42 dB (kodim19) as in your smoke run; kodim05 has no 15R value yet (S26 gave
68.88 dB), anything >= 35 dB passes. Per-frame NPU time: your smoke run measured NetRun 302.9 ms
(kodim23) and 303.9 ms (kodim19). If the doctor found no repeat flag the page labels the ESRGAN
time "includes writing each 3.1 MB output to phone storage (upper bound)", so a value somewhat
above 300 ms is expected.

## 4. VRWKV: kodim23 page + 5 bench frames vs doc 18 (7 to 10 min)

    python 3_edge_demo/demo.py --image ~/rwkv-work/esrgan/images/kodim23_512.png \
      --engine phone --models vrwkv --repeats 20 --host-repeats 3
    python 3_edge_demo/gates/p5_vrwkv_bench5.py

Expect: kodim23 top-1 `macaw` in both columns (host 87.0%); cosine phone vs host >= 0.99998
(doc 18: mean 0.999995, min 0.999980). Bench 5: every frame cosine >= 0.99998, phone top-1 =
host top-1 (doc 18: agreement 50/50), final line `PASS`. Per-frame time: doc 18 NetRun 26.66 ms
mean (25.22 ms in run A); the differential number also counts writing the 150 KB output, so a
little above that is expected.

## 5. Diagnostic, NOT part of the demo: ESRGAN through SNPE with the AI Hub DLC (10 to 20 min slot)

Purpose: the 15R vs S26 latency gap (HANDOFF_FROM_ADI.md section 4). Same image, the DLC that ran
at a 29.5 ms median on the S26 (AI Hub jobs j578o79rp / jglqw1x8p), now through SNPE on the 15R.

    python 3_edge_demo/demo.py --image ~/rwkv-work/esrgan/images/kodim23_512.png \
      --engine phone --models esrgan --route snpe --repeats 20 --host-repeats 3

Expect: `[esrgan] route snpe asset esrgan_x4_128.dlc`; output `output_0.raw` 3,145,728 B;
PSNR >= 35 dB. There is no expected time: this run is the measurement. Write down the
per-frame ms of this run next to the kodim23 qnn run from step 3. A failure here is
information, not a blocker: copy the verbatim error and go on. Stop at the 10-minute mark.

## 6. Two full demo takes, recorded (20 to 24 min)

    bash 3_edge_demo/run_phone_demo.sh
    LAST=~/rwkv-work/esrgan/images/kodim19_512.png bash 3_edge_demo/run_phone_demo.sh

Each take: doctor, ESRGAN on kodim19 and kodim05, then VRWKV + ESRGAN on the last image, and the
page opens in the browser. Scroll the page once on camera: both panels, the speed-up line in the
ESRGAN panel, the two footer blocks. Expect the same values as steps 3 and 4 (take 2: VRWKV top-1
`beacon`, 74.0% on the host, measured on Lakshit's laptop 17 Nov).

## 7. Clean up our dir only (24 to 25 min)

    adb shell "rm -rf /data/local/tmp/qnn/edge_demo"
    adb shell "ls /data/local/tmp/qnn"

Expect: `demo`, `eval` and your other dirs still listed; `edge_demo` gone. Unplug the phone.

## 8. Send back (after the phone is unplugged, about 3 min)

Everything goes into a NEW private prerelease; nothing goes into git.

    cd ~/rwkv-work
    RUNS=$(find demo_out -mindepth 1 -maxdepth 1 -newer .phone_hour_start | sort); echo "$RUNS"
    tar czf edge_demo_15r_run_2026-11-17.tar.gz $RUNS
    sha256sum edge_demo_15r_run_2026-11-17.tar.gz edge_demo_15r_2026-11-17.mp4 > SHA256SUMS_15r_run.txt
    cd ~/rwkv-edge
    gh release create edge-demo-15r-run-2026-11-17 -R MagnumSolis/rwkv-edge --prerelease \
      --target demo/edge-showcase --title "Edge demo: OnePlus 15R run (Aditya, 2026-11-17)" \
      --notes "Outputs of 3_edge_demo/ADITYA_RUN.md: every ~/rwkv-work/demo_out/<ts>/ of the session (index.html, results.json, phone/ pulls with runner logs, qnn-profiling-data, execution_metadata.yaml, SNPEDiag), bench5 result, doctor reports with both --help texts, screen recording. Not in git." \
      ~/rwkv-work/edge_demo_15r_run_2026-11-17.tar.gz ~/rwkv-work/edge_demo_15r_2026-11-17.mp4 \
      ~/rwkv-work/SHA256SUMS_15r_run.txt

The tarball holds every `demo_out/<ts>/` directory from this session (pages, results.json,
pulled runtime logs and profiles), the `bench5_<ts>/` result and the `phone_engine/<ts>/`
doctor reports. Then message Lakshit: the release URL, the timing-flags line from step 2, and any
verbatim errors.

| Step | Phone time | Pass if |
|---|---|---|
| 1 update + assets | 0-2 | ALL OK, 4 assets |
| 2 doctor | 2-3 | SM8845, LIBDIR eval, nothing missing |
| 3 ESRGAN qnn x3 | 3-7 | sr.raw size OK, PSNR >= 35 dB (about 69 dB), about 300 ms/frame |
| 4 VRWKV + bench 5 | 7-10 | macaw both columns, cosine >= 0.99998, bench5 PASS |
| 5 SNPE diagnostic | 10-20 (cap) | any outcome, recorded |
| 6 two takes | 20-24 | pages open, all phone cells filled |
| 7 cleanup | 24-25 | only edge_demo removed |
