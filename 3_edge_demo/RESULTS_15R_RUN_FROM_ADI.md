# 15R run results from Aditya (2026-11-17, 17:50 to 17:58 IST)

Reply to `HANDOFF_TO_ADI.md`. Sections 5 (laptop), 6 (phone, `ADITYA_RUN.md`) and 8 (send back)
are done. **Every step passed, no code changes were needed, nothing in the code was edited.**
One item is left for Aditya by hand (phone cleanup, section 5 below).

- Branch: `demo/edge-showcase` @ `70e8be8` (this file is the only new commit on top).
- Results release (private prerelease):
  https://github.com/MagnumSolis/rwkv-edge/releases/tag/edge-demo-15r-run-2026-11-17
- Laptop: Aditya's, native Ubuntu (GNOME 46, Wayland), x86_64, 16 logical CPUs, conda env
  `esrgan` (python 3.11, onnxruntime 1.30.0), native `/usr/bin/adb`.
- Phone: OnePlus 15R `CPH2767` (SM8845), Android 17, runtime `/data/local/tmp/qnn/eval`
  (QAIRT 2.51.0.260929), battery 58 % on USB at the start, battery saver off.

## 1. Message summary (the 6 things you asked for in section 8)

| You asked for | Answer |
|---|---|
| Release URL | https://github.com/MagnumSolis/rwkv-edge/releases/tag/edge-demo-15r-run-2026-11-17 |
| Doctor "timing flags found" line | qnn-net-run: `{'num_inferences': '--num_inferences', 'duration': '--duration', 'keep_num_outputs': '--keep_num_outputs'}`; snpe-net-run: `{'duration': '--duration', 'keep_num_outputs': '--keep_num_outputs'}` (so qnn runs in timing mode `flag`, snpe in mode `list`) |
| ESRGAN qnn ms (kodim23) vs SNPE ms (diagnostic) | **qnn 294.82 ms/frame** vs **snpe 162.95 ms/frame** (both PSNR 69.18 dB). See section 3. |
| VRWKV bench5 | **PASS**, min cosine 0.9999829 (limit 0.99998), phone top-1 = host top-1 on 5/5 |
| Errors verbatim | None. No `STOP`, no traceback, every exit code 0. |
| Eval slot | Still not found on Aditya's side. |

## 2. Section 5: laptop test (no phone)

| Check | Result | Pass |
|---|---|---|
| `fetch_assets.py` | `[OK ]` vrwkv_qnn (26,734,592 B, 9dab75f6...), vrwkv_snpe (26,033,168 B, 402e1a9f...), **esrgan_snpe** (67,748,288 B, f7de2a94...), esrgan_qnn (38,432,768 B, dbb0ca49...); `ALL OK`. The first attempt hit a transient network error on `SHA256SUMS_esrgan_aihub_dlc.txt`; a plain rerun fixed it. | yes |
| D1 `d1_host_bench50.py` | top-1 **33/50** (expected 33/50), mean 17.0 ms/frame, control 33/50 | yes |
| D2 `d2_decode_tarball.py` | fp16_qnn and fp32_snpe: cosine mean **0.999995**, min **0.999980**, top-1 33/50, agree 50/50, control identical | yes |
| Host page (`--engine host --host-repeats 3`) | macaw 87.0 %; VRWKV host 16.2 ms, ESRGAN host 1,194.7 ms (246 GMAC/s); 14 phone cells say "not run (host only)"; no Python errors (`demo_out/20261117_175130`) | yes |
| `run_phone_demo.sh --dry-run` | `host OS = native; adb = /usr/bin/adb`, device dir `/data/local/tmp/qnn/edge_demo`, LIBDIR (assumed) `/data/local/tmp/qnn/eval`, all 3 steps, no error | yes |

## 3. Section 6: phone run (`ADITYA_RUN.md`)

All times are the demo's differential per-frame time, `(T21 - T1) / 20`, R = 20. Host = this
laptop's onnxruntime CPU median of 3.

### Step 2, doctor
`host OS native; device CPH2767 (SM8845); LIBDIR /data/local/tmp/qnn/eval; missing {'qnn': [], 'snpe': []}`,
exit 0. `qnn: complete`, `snpe: complete`. Report: `demo_out/phone_engine/20261117_175213/doctor/doctor.json`.

### Step 3, ESRGAN qnn route (`esrgan_x4_128_htp.SM8845.bin`, timing mode `flag`)

| Image | Run dir | T1 / T21 (ms) | Phone ms/frame | Phone GMAC/s | PSNR vs host | Host CPU ms | Speed-up |
|---|---|---|---|---|---|---|---|
| kodim23 | 20261117_175220 | 735 / 6,631 | **294.82** | 996 | **69.18 dB** | 1,206.7 | 4.1x |
| kodim19 | 20261117_175238 | 621 / 6,564 | **297.16** | 988 | **68.42 dB** | 1,209.0 | 4.1x |
| kodim05 | 20261117_175253 | 773 / 6,825 | **302.62** | 971 | **68.94 dB** (first 15R value; S26 gave 68.88) | 1,838.5 | 6.1x* |

`sr.raw` was accepted by the size check every time (3,145,728 B). The numbers match my smoke run
(qnn-profile-viewer NetRun 302.9 / 303.9 ms) to within 3 %.
*The laptop CPU time varies between runs: most ESRGAN host runs took 1,194 to 1,228 ms, but
this kodim05 run took 1,838.5 ms and the first two take-2 runs 2,091 and 2,144 ms (cause not
checked; other load on the laptop is likely). The phone times stayed within 294 to 303 ms. Each
page shows the live number of its own run.

### Step 4, VRWKV (`vrwkv_cumsum_fp16_htp.SM8845.bin`)

- kodim23 (`20261117_175318`): top-1 **macaw on phone and host** (host 87.0 %), cosine
  **0.9999982**, phone **30.77 ms/frame** (T1 323 / T21 938 ms), host 16.8 ms.
- `p5_vrwkv_bench5.py` (`bench5_20261117_175321/result.json`), R = 5:

| Frame | Label | Phone top-1 = host top-1 | Cosine | ms/frame |
|---|---|---|---|---|
| 0 | 457 | 457 = 457 | 0.9999829 | 27.96 |
| 1 | 463 | 828 = 828 | 0.9999966 | 35.78 |
| 2 | 135 | 135 = 135 | 0.9999946 | 34.90 |
| 3 | 816 | 587 = 587 | 0.9999956 | 29.86 |
| 4 | 973 | 973 = 973 | 0.9999969 | 36.40 |

  Result: **PASS** (min 0.9999829 >= 0.99998; agreement 5/5). The R = 5 times are noisier than
  the R = 20 ones (about 28 to 31 ms); doc 18 NetRun was 26.66 ms.

### Step 5, diagnostic: ESRGAN through SNPE with the AI Hub DLC (`20261117_175337`)

`snpe-net-run --container esrgan_x4_128.dlc --use_dsp --perf_profile high_performance --profiling_level basic`
(HTP via `--use_dsp`), timing mode `list` (no repeat flag, so 21 inputs in one call and each
3.1 MB output is written to phone storage: an upper bound).

| | qnn, our SM8845 bin (step 3) | snpe, AI Hub DLC (this step) |
|---|---|---|
| kodim23 per frame | 294.82 ms | **162.95 ms** (upper bound) |
| PSNR vs host | 69.18 dB | 69.18 dB |
| T1 (one call, 1 input) | 735 ms | **34,689 ms** (SNPE builds the HTP graph on the phone at every start) |
| T21 | 6,631 ms | 37,948 ms |
| Effective GMAC/s | 996 | 1,802 |

**What this means:** with the same chip, the same runtime libs and the same output PSNR, the AI
Hub DLC runs **about 1.8x faster per frame** than our locally compiled context binary, even
though its number also includes writing the outputs. So a large part of the 15R vs S26 gap
(300 ms vs 29.5 ms) is in **how our context binary was compiled**, not in the phone. Still about
5.5x slower than the S26 median, so the phone or the runtime may explain the rest. Next things to
try (semester 2, not tonight): build the context binary from the AI Hub DLC on the laptop with
`qnn-context-binary-generator` and compare; compare AI Hub's compile options (`jpr7xnneg`) with
ours (`fp16_relaxed_precision 1, vtcm_mb 8, O 3, soc_id 97`); read the pulled
`out_21_runtime/` profile with `snpe-diagview` for the per-layer split. The SNPE route is **not**
for the demo: T1 alone is 35 s.

### Step 6, two full takes (`run_phone_demo.sh`), screen-recorded

| Take | Last image | Wall time | Steps 2 and 3 (ESRGAN kodim19 / kodim05) | Final page: VRWKV | Final page: ESRGAN | Page dir |
|---|---|---|---|---|---|---|
| 1 | kodim23 | **51 s** | 294.24 ms, 68.42 dB / 300.62 ms, 68.94 dB | macaw / macaw, cos 0.999998, 28.92 ms (host 15.8 ms) | 300.57 ms, 69.18 dB, **4.0x** vs laptop CPU (1,193.7 ms) | 20261117_175612 |
| 2 | kodim19 | **61 s** | 298.03 ms, 68.42 dB / 294.56 ms, 68.94 dB | **beacon / beacon**, cos 0.999998, 28.13 ms | 301.30 ms, 68.42 dB | 20261117_175722 |

Both exited 0, both pages opened, **0 "not run" cells** on either final page. Both footer blocks
(cloud S26, earlier 15R run) render.
**Take time is about 1 minute, well under your 2-minute line, so we can run it live at the eval.**

About the recording: it was made with GNOME Shell's built-in screencast (Wayland), converted to
MP4 (H.264, 1728x1080, 30 fps, 2:22). The terminal was full screen and the browser opened
behind it, so **the video shows the terminal run only, not the page**. Full-page screenshots of
both final pages are attached to the release instead (`page_take1_kodim23.png`,
`page_take2_kodim19.png`, also inside the tarball as `page_fullpage.png`). If you want the page
scroll on video, Aditya can record 20 s of it before the eval.

### Step 7, cleanup: NOT done yet
The `rm -rf /data/local/tmp/qnn/edge_demo` was not run from the agent (blocked by its safety
rules on deletes on the phone). **Aditya runs it by hand**:

    adb shell "rm -rf /data/local/tmp/qnn/edge_demo"
    adb shell "ls /data/local/tmp/qnn"      # demo, eval and the rest still listed

Nothing outside `edge_demo` was written or deleted tonight. `/data/local/tmp/edge_demo_adi`
(my smoke-test dir from the morning, about 160 MB) is also still there, outside `qnn/`.

## 4. Release contents (`edge-demo-15r-run-2026-11-17`)

| File | Bytes | sha256 |
|---|---|---|
| `edge_demo_15r_run_2026-11-17.tar.gz` (11 `demo_out/<ts>/` runs, `bench5_20261117_175321/`, `phone_engine/` doctor reports; each run has index.html, results.json, the PNGs, and `phone/pull/` with runner logs, profiling data, `out_*_runtime/`) | 39,595,288 | abd29a1b13a542fbd1e9883bfceba99af01452069889e991aad984c67357ebe1 |
| `edge_demo_15r_2026-11-17.mp4` (two takes, terminal) | 3,183,666 | 89f42cfa3414e93e21fdfa8b407b25664663fed8da3795f60ac4cb01c6d2936a |
| `SHA256SUMS_15r_run.txt` | 197 | (the two lines above) |
| `page_take1_kodim23.png`, `page_take2_kodim19.png` | about 1 MB each | full-page screenshots, headless browser 1400 px wide |
| `RESULTS_15R_RUN_FROM_ADI.md` | | this file |

Run dirs in the tarball: 175220 / 175238 / 175253 (step 3), 175318 (step 4), 175337 (step 5,
SNPE), 175539 / 175555 / 175612 (take 1), 175643 / 175702 / 175722 (take 2).

## 5. Go / no-go (section 7)

| Item | State |
|---|---|
| Section 5 green on Aditya's laptop | yes |
| Section 6 steps 1 to 4 and 6 passed; two takes recorded | yes (recording: terminal only) |
| Recording plays, uploaded | yes, in the release (2:22) |
| `qnn/edge_demo` removed, `demo` and `eval` untouched | **pending: Aditya removes `edge_demo` by hand**; `demo` and `eval` untouched |
| `run_phone_demo.sh` under about 2 min | yes, 51 s and 61 s, so **run it live** |
| Message with release URL, timing flags, SNPE ms, errors | this file + the message |

Eval day (Aditya): laptop charged, repo on `demo/edge-showcase`, `conda activate esrgan`, one dry
run in the morning; phone charged above 80 %, USB debugging authorised for this laptop, battery
saver off, `qnn/eval` untouched, no QAIRT update; data cable + spare. Fallback order as in your
section 7: rerun once, `--models vrwkv`, last night's page from `~/rwkv-work/demo_out/20261117_175612/`,
then the recording.

## 6. For your Claude / coding agent

Everything needed to continue is on GitHub: code on `demo/edge-showcase`, models in the releases
`mlee-s1-artifacts-2026-11-14`, `edge-demo-esrgan-sm8845-2026-11-17`,
`edge-demo-esrgan-aihub-dlc-2026-11-17`, tonight's outputs in `edge-demo-15r-run-2026-11-17`.
To redo the numbers from the tarball: `results.json` in each run dir has every value above with
its source (T1, TR, per-frame ms, PSNR, cosine, host times, full adb commands). Suggested P5 text
for PLAN.md section 7: ESRGAN qnn on the 15R 294 to 303 ms/frame (n = 9 runs, R = 20), PSNR
68.42 / 68.94 / 69.18 dB (kodim19 / 05 / 23), about 4x the laptop CPU; VRWKV 28.1 to 30.8 ms/frame,
cosine 0.999998, bench5 PASS; SNPE AI Hub DLC diagnostic 162.95 ms/frame (upper bound).
