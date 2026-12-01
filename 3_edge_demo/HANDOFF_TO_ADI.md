# Handoff from Lakshit to Aditya: the edge demo, everything from 17 Nov

Branch `demo/edge-showcase` (head `293e5db` at the time of writing). Reply to your
HANDOFF_FROM_ADI.md. Read this file top to bottom once; then work through sections 5, 6 and 7
in order. Every number here traces to a file in this repo, a GitHub release, or an AI Hub job
ID; nothing is new or estimated.

---

## 0. TL;DR

- **What we built today:** a one-command laptop demo. The laptop sends an image to your OnePlus
  15R over USB, the phone's NPU runs two models, and a web page opens with the results:
  1. **Our model, Vision-RWKV-Tiny** (the MLEE project): top-5 ImageNet labels, NPU time,
     cosine vs the laptop FP32 run.
  2. **Real-ESRGAN x4** (heavy showcase, about 240x our model's compute): a blurry 128x128
     image comes back as a sharp 512x512, with NPU time vs the laptop CPU.
- **Proven without the phone:** host path reproduces doc 18 (33/50), the phone decoder
  reproduces doc 18 from your Nov 14 phone outputs (cos 0.999995 / 0.999980), dry runs pass in
  both WSL and native-Linux mode. Your P4 binary already ran on the 15R (PSNR about 69 dB, about
  300 ms/frame).
- **What I need from you, in this order (about 1 hour total):**
  1. Section 5: test and debug on **your laptop** (no phone), about 20 to 30 min.
  2. Section 6: the **phone run** with `ADITYA_RUN.md`, about 25 min, screen-recorded.
  3. Section 7: **final checks** for the eval (go / no-go list).
  4. Section 8: send the results back (new private prerelease + a message).
- **At the eval the demo runs live from YOUR laptop + phone** (the proven setup). Please bring
  **both**, plus the USB cable and a charged phone. The screen recording from tonight is the
  backup if anything fails live.
- **MLEE submission changed (Vyas, Nalanda, 14 Nov):** deadline is **Thu 19 Nov 23:59 IST**
  (not 20 Nov), **three separate PDFs: REPORT, PRESENTATION, POSTER**, Nalanda link only.
  Evaluations 20 to 21 Nov in allotted slots, no alternates. **I am handling report,
  presentation, poster print and the upload.** You only need to show up for the eval with the
  laptop + phone.

---

## 1. What I did today (17 Nov), in order

| # | What | Result |
|---|---|---|
| 1 | Caught up on the repo after my break (docs 01 to 19, PRs, release, all branches); built a Notion project hub (explainer, results, viva prep, submission tracker) | Done |
| 2 | Chose the demo: something compute-heavy on top of our pipeline, buildable in under a day, tested with the phone only at the end. Picked Real-ESRGAN x4plus (pure convolutions, the safest op class on HTP) + a live VRWKV panel | Plan in `3_edge_demo/PLAN.md` |
| 3 | **Recon** on my laptop (WSL2): envs, AI Hub token, your ONNX and checkpoint hashes match (`be5a6404...dc26`, `663f966a...f49f`) | PASS |
| 4 | **P1, ESRGAN export + host gates:** RRDBNet re-implemented (`esrgan/rrdbnet.py`, header credits BasicSR Apache-2.0 for the architecture and Real-ESRGAN BSD-3 for the weights) | E1 strict load 0/0, 16,697,987 params; E2 ONNX vs torch cos 1.0, max diff 8.6e-6; E3 **293.7135 GMAC/frame exact**; E4 max activation 30.4 (fp16 safe). Laptop CPU **1,400.8 ms/frame** (20 threads, 209.7 GMAC/s) |
| 5 | **P2, AI Hub Galaxy S26 (SM8850, v81, QAIRT 2.51)**: compile `jpr7xnneg`, profiles `j578o79rp` / `jglqw1x8p`, inference `j560od705` | 1,028/1,028 layers on NPU; **25.74 / 25.81 ms** (min of 100), median about 29.5 ms; PSNR device vs host **68.3 to 69.2 dB**. The 60 adsprpc / option-66 lines in the runtime logs were accepted as benign by differential control vs the doc 17 jobs (decision D6) |
| 6 | **P3, the demo app:** `demo.py`, host engine (onnxruntime), phone engine (adb, doctor, qnn/snpe routes, differential timing, size-checked decoder, dry run), asset manifest + `fetch_assets.py`, static HTML page | D1 host 33/50 (= doc 18); D2 your Nov 14 phone outputs through the new decoder: cos 0.999995 / 0.999980, 33/50, bit-identical to `eval_outputs.py`; D3 page renders (kodim23 = macaw 87.0%); D4 dry run passes |
| 7 | **Merged your PR #13** (P4 SM8845 binary, the LIBDIR fix, the `edge_demo` dir fix: thank you, the old cleanup line would have deleted your `/qnn/demo`) | `demo/edge-showcase` fast-forwarded |
| 8 | Page wording after your 15R numbers: VRWKV panel shows laptop CPU and phone NPU **side by side with no "speed-up" line** (the laptop CPU is faster for this small model, about 15 ms); ESRGAN keeps a live "vs laptop CPU" speed-up; footer has two labelled reference blocks (cloud S26, and your 17 Nov 15R run) | Done |
| 9 | Native-Linux mode for your laptop (auto-detected from `/proc/version`, `--host-os` forces it), `ADITYA_RUN.md`, `run_phone_demo.sh` (the one command we run live), `gates/p5_vrwkv_bench5.py`, `phone_engine.py --doctor` | Dry runs pass in both modes |
| 10 | Published the AI Hub ESRGAN DLC (you did not have it) as private prerelease `edge-demo-esrgan-aihub-dlc-2026-11-17` (sha `f7de2a94...`), so the SNPE diagnostic can run on your laptop | `fetch_assets.py` downloads it only if missing |

Decisions D1 to D8 are recorded in `3_edge_demo/PLAN.md` section 6.

---

## 2. The demo in plain words (what the professor sees)

One command on the laptop: `bash 3_edge_demo/run_phone_demo.sh`. It runs the phone doctor,
then ESRGAN on two Kodak images, then both models on the last image, and opens the page.

**Panel 1, "Our model: Vision-RWKV-Tiny (MLEE project)"**
- Input photo; top-5 labels from the phone and from the laptop, side by side (kodim23 = macaw).
- Per-frame NPU time (differential, see section 4) next to the laptop CPU time; adb round trip
  in a separate column; cosine phone vs laptop FP32 (about 0.99999).

**Panel 2, "Heavy showcase: Real-ESRGAN x4"**
- Three images: the blurry 128x128 input (enlarged), the phone's 512x512 output, the laptop
  output / sharp original.
- 293.7 GMAC per frame, phone NPU ms vs laptop CPU ms, the live speed-up, effective GMAC/s on
  each, PSNR phone vs laptop.

**Footer:** "Cloud reference, different chip: AI Hub Galaxy S26 (SM8850)" and "Earlier 15R run
(Aditya, 17 Nov)". S26 numbers are never shown as 15R numbers.

**The story (about 60 seconds):** "Our project made a recurrent vision model run correctly on
the phone's NPU: same labels as the laptop, cosine 0.99999. The pipeline we built is not a
one-off: we used it to bring a model with about 240x more compute, Real-ESRGAN, onto the same
chip in a day. It turns 294 billion multiply-adds into a sharp image in about 0.3 s on a phone,
faster than a 20-thread laptop CPU, with output identical to the laptop's (about 69 dB)."

**Honesty points (please keep them):**
- Real-ESRGAN is a public model (Xintao Wang et al.); our claim is the deployment, not the model.
- It invents plausible detail; it does not recover lost information.
- For VRWKV the laptop CPU is faster (about 15 ms vs 26.7 ms). If asked: "the laptop is a
  45 W, 20-thread CPU; the point of the NPU is running on a phone battery with no cloud and no
  data leaving the device, and for heavy models it is faster too." We have **not** measured
  power, so no watt numbers.
- The demo adds **no numbers to the report**; the report stays on docs 14 and 18.

---

## 3. Where things live

| What | Where |
|---|---|
| Demo code | `3_edge_demo/` on `demo/edge-showcase` (`demo.py`, `engines/`, `esrgan/`, `gates/`, `run_phone_demo.sh`) |
| Plan, decisions D1 to D8, gate log, AI Hub job log | `3_edge_demo/PLAN.md` |
| Your phone run sheet (step by step, expected values) | `3_edge_demo/ADITYA_RUN.md` |
| Minute-by-minute phone runbook (WSL version) | `3_edge_demo/RUNBOOK_PHONE_HOUR.md` |
| Your handoff to me | `3_edge_demo/HANDOFF_FROM_ADI.md` |
| VRWKV phone binaries | release `mlee-s1-artifacts-2026-11-14` |
| ESRGAN SM8845 binary (yours) | release `edge-demo-esrgan-sm8845-2026-11-17` |
| ESRGAN AI Hub DLC (for the SNPE diagnostic) | release `edge-demo-esrgan-aihub-dlc-2026-11-17` |
| Tonight's results go to | NEW release `edge-demo-15r-run-2026-11-17` (you create it in section 8) |
| Phone: runtime (read-only) | `/data/local/tmp/qnn/eval` |
| Phone: the ONLY dir the demo writes or deletes | `/data/local/tmp/qnn/edge_demo` |

---

## 4. Numbers you will see, and what "normal" looks like

| Quantity | Expected | Source |
|---|---|---|
| VRWKV top-1, kodim23 | macaw (host 87.0%) | measured on my laptop, D3 |
| VRWKV top-1, kodim19 | beacon (host 74.0%) | measured on my laptop |
| VRWKV cosine phone vs host | >= 0.99998 (doc 18 mean 0.999995, min 0.999980) | docs/18 |
| VRWKV NPU time | about 26.7 ms (25.2 ms in run A), a little higher in the demo because the differential time also counts writing the 150 KB output | docs/18 |
| ESRGAN PSNR phone vs host | about 69.2 dB kodim23, 68.4 dB kodim19 (S26 gave 68.9 dB for kodim05); pass >= 35 dB | your smoke run; P2 |
| ESRGAN NPU time | about 300 ms; may read a bit higher with the label "includes writing each 3.1 MB output to phone storage (upper bound)" if the runner has no repeat flag (decision D7) | your smoke run |
| ESRGAN laptop CPU | 1,400 ms on my laptop; yours will differ (your VRWKV host was 43.6 ms vs my 15 ms) | P1 |

**Why "differential" time:** the demo runs the same input once, then 21 times in one call, and
reports (T21 minus T1) / 20. That cancels adb, process start and model load, without needing the
SDK's profile viewer on the presenting laptop. The raw runtime logs and profiles are pulled too,
so the runtime-reported time can be extracted later.

---

## 5. Section A: test and debug on YOUR laptop first (no phone, about 20 to 30 min)

Goal: by the end, everything that does not need the phone is green on your machine. If
something breaks, fix it here, not with the phone plugged in.

### 5.1 Steps

    cd ~/rwkv-edge && git fetch && git switch demo/edge-showcase && git pull
    git log --oneline -1                      # expect 293e5db or newer
    conda activate esrgan                     # your env from P4; if gone: see 5.2
    python 3_edge_demo/fetch_assets.py        # expect [OK ] x4 and ALL OK
    python 3_edge_demo/gates/d1_host_bench50.py      # expect top-1 33/50
    python 3_edge_demo/gates/d2_decode_tarball.py    # expect cos 0.999995 / 0.999980, 33/50
    python 3_edge_demo/demo.py --image ~/rwkv-work/esrgan/images/kodim23_512.png \
        --engine host --host-repeats 3 --open        # page opens: macaw, two panels
    bash 3_edge_demo/run_phone_demo.sh --dry-run     # native mode; prints every adb command

Pass criteria:

| Check | Pass |
|---|---|
| fetch_assets | 4 assets OK, including `esrgan_snpe` (new for you) |
| D1 | 33/50 |
| D2 | cos mean 0.999995, min 0.999980, top-1 33/50 |
| Host page | opens in the browser, kodim23 = macaw, phone cells say "not run (host only)", no Python errors |
| Dry run | says native mode, device dir `/data/local/tmp/qnn/edge_demo`, LIBDIR `/data/local/tmp/qnn/eval`, ends without error |

### 5.2 If something breaks: likely causes and fixes

| Symptom | Likely cause | Fix |
|---|---|---|
| `conda activate esrgan` fails | env missing | `mamba create -n esrgan python=3.11 -y && conda activate esrgan && pip install -r 3_edge_demo/esrgan/requirements-esrgan.lock.txt` (torch CPU wheels may need `--extra-index-url https://download.pytorch.org/whl/cpu`) |
| `fetch_assets.py` cannot download | `gh` not logged in, or GraphQL route | `gh auth status`; the script uses REST, so a logged-in `gh` is enough. Assets are in the three releases listed in section 3 |
| sha mismatch on an asset | partial download | delete that file under `~/rwkv-work/demo_assets/` and rerun `fetch_assets.py` |
| `FileNotFoundError` under `~/rwkv-work/...` | the symlink layout from your HANDOFF section 5 is missing a link | recreate the links: `onnx/vrwkv_tiny_cumsum.onnx`, `ckpt/vrwkv_t_in1k_224.pth`, `frames/real_bench`; images via `python 3_edge_demo/common/fetch_demo_images.py --size 128 --crop 512` |
| D1 not 33/50 | wrong ONNX behind the symlink | `sha256sum` must be `be5a6404...dc26` (= your `vrwkv_tiny_cumsum_static.onnx`) |
| Dry run says WSL mode | detection misfire (should not happen on native Ubuntu) | run `demo.py` directly with `--host-os native` added; for a non-default adb path set `ADB=/path/to/adb` before `run_phone_demo.sh` |
| Page does not open | `xdg-open` has no default browser | open `~/rwkv-work/demo_out/<newest>/index.html` by hand |
| Host ESRGAN feels slow | normal: your CPU took about 3x mine on VRWKV | keep `--host-repeats 1` to 3; it is the laptop reference, not the phone |

### 5.3 Debugging with your coding agent

If a step fails and the table does not cover it, give your agent this (it reads CLAUDE.md /
AGENTS.md automatically):

    Read 3_edge_demo/HANDOFF_TO_ADI.md, 3_edge_demo/PLAN.md and 3_edge_demo/ADITYA_RUN.md.
    Step <X> of HANDOFF_TO_ADI section 5 fails on my native-Ubuntu laptop with: <paste verbatim>.
    Diagnose before changing anything; propose the smallest fix; do not change model files,
    manifests' sha/bytes, the device dir (/data/local/tmp/qnn/edge_demo) or anything that touches
    /data/local/tmp/qnn/demo or /eval. After the fix, rerun the failing gate and the dry run.
    Commit to demo/edge-showcase (never main), push with explicit names, and summarise the change
    in PLAN.md section 6 as a new decision.

---

## 6. Section B: the phone run (about 25 min, follow `ADITYA_RUN.md`)

`3_edge_demo/ADITYA_RUN.md` has the exact copy-paste commands and expected values. Summary:

| Step | Phone min | What | Pass if |
|---|---|---|---|
| 0 | before | Start screen recorder (SimpleScreenRecorder or OBS), terminal left, browser right, 1080p MP4 | recording |
| 1 | 0-2 | `git pull`, `fetch_assets.py` | ALL OK |
| 2 | 2-3 | `adb devices -l`, `phone_engine.py --doctor` | CPH2767 / SM8845, LIBDIR eval, nothing missing; note the "timing flags found" line |
| 3 | 3-7 | ESRGAN qnn on kodim23 / 19 / 05 | `sr.raw` 3,145,728 B, PSNR about 69 dB, about 300 ms |
| 4 | 7-10 | VRWKV kodim23 + `p5_vrwkv_bench5.py` | macaw in both columns, cosine >= 0.99998, bench5 PASS |
| 5 | 10-20 cap | **Diagnostic, not demo:** ESRGAN `--route snpe` (AI Hub DLC) | any outcome, write down its ms next to step 3 |
| 6 | 20-24 | Two full takes: `run_phone_demo.sh`, then with `LAST=...kodim19_512.png` | pages open, every phone cell filled; scroll the page on camera |
| 7 | 24-25 | Cleanup: `adb shell "rm -rf /data/local/tmp/qnn/edge_demo"` | `demo`, `eval` still listed |

### 6.1 Phone problems and fixes

| Symptom | Fix |
|---|---|
| `adb devices` shows `unauthorized` | unlock the phone, accept "Allow USB debugging" (tick "always allow"); if no prompt: `adb kill-server && adb start-server`, replug |
| `no devices` | data cable (not charge-only), USB mode "File transfer", Developer options still on |
| Doctor: something missing in `qnn` or `snpe` | `ls /data/local/tmp/qnn/eval` via adb; if your Nov 14 runtime was moved, point LIBDIR at the dir that has both runners (see your fix in `phone_engine.py`); do not push new libs into `/eval` |
| `[phone] STOP: output size ...` | layout or wrong output name; that is the decoder doing its job. Copy the line + `phone/pull/<model>/out_<model>_1.log`, continue with the other model |
| `skelExecute ... err 1003` or cDSP crash on ESRGAN qnn | should not happen (your smoke test passed); retry once after `adb reboot` is NOT worth it in the window: run `--route snpe` for ESRGAN and note it |
| ESRGAN much slower than 300 ms | check the phone is not in battery saver / thermal throttling (it was 38% this morning: charge it); record the number anyway |
| A step fails | copy the verbatim error, carry on with the next step (`--models vrwkv` keeps the takes alive) |

---

## 7. Section C: final checks, go / no-go for the eval

Tick all of these before you leave tonight:

- [ ] Section 5 all green on your laptop (D1, D2, host page, dry run).
- [ ] Section 6 steps 1 to 4 and 6 passed on the phone; two takes recorded.
- [ ] The screen recording plays back, shows both panels and the numbers, and is uploaded.
- [ ] `/data/local/tmp/qnn/edge_demo` removed; `/demo` and `/eval` untouched.
- [ ] `run_phone_demo.sh` end to end takes under about 2 minutes (note the time; it decides
      whether we run it live or start it before our turn).
- [ ] Message to me with the release URL, the timing-flags line, the SNPE diagnostic ms, and
      any verbatim errors.

For the eval day:

- [ ] Your laptop: charged, `conda activate esrgan` works offline, repo on `demo/edge-showcase`,
      one dry run done that morning.
- [ ] Phone: charged above 80%, USB debugging still authorized for your laptop, battery saver
      off, `/data/local/tmp/qnn/eval` intact.
- [ ] Data USB cable (and a spare if you have one).
- [ ] Do NOT clean `/data/local/tmp/qnn/eval` or update QAIRT before the eval.
- [ ] Fallback order if it fails live: (1) rerun once; (2) `--models vrwkv` only; (3) open last
      night's page from `~/rwkv-work/demo_out/`; (4) play the recording.

---

## 8. Section D: what to send back

1. Create the release exactly as in `ADITYA_RUN.md` step 8:
   `edge-demo-15r-run-2026-11-17` (private prerelease) with the tarball of every
   `~/rwkv-work/demo_out/<ts>/` from the session, the MP4 and `SHA256SUMS_15r_run.txt`.
   **Nothing goes into git** (no binaries, no outputs, no video).
2. If you fixed anything in section 5 or 6: commit to `demo/edge-showcase`, push with explicit
   names, add a decision line in PLAN.md section 6.
3. Message me: release URL; doctor "timing flags found" line; ESRGAN qnn ms (kodim23) vs SNPE ms
   (diagnostic); VRWKV bench5 result; any errors verbatim; and **our eval slot** if you find it.

I will then write the 15R numbers into PLAN.md section 7 (P5) and add one demo slide to the
presentation.

---

## 9. Still open (no action needed tonight)

- **The 15R vs S26 gap:** ESRGAN about 300 ms vs 29.5 ms (about 10x), VRWKV 26.7 vs 4.76 ms
  (about 5.6x), same direction for both models, so likely a compile/runtime setting rather than
  the model. Your quick tries (VTCM 0, burst) changed nothing. Tonight's SNPE diagnostic is the
  first data point. Semester-2 item; not in the report.
- **Eval slot:** neither of us has found it yet (Nalanda post 14 Nov, "MLEE Project (Responses)
  schedule.xlsx"). I am checking.
- **Your doc 19 questions** (team ID, IDs, roles, Vyas = instructor, who does .docx/print, PR #12
  merge, AI Hub 4.76 ms): I am answering these while finishing the report; I will message you
  only if I need something from you.
- **Doc numbering:** my old branches use doc numbers 18 to 21 that clash with main; I will
  renumber before anything merges. Nothing to do on your side.

Thanks for P4 and the two fixes. See you at the eval.
