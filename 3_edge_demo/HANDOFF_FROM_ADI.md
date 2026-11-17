# Handoff from Aditya to Lakshit: 15R state, P4 done, fixes (2026-11-17, IST)

Branch `adi/phone-handoff`, cut from `demo/edge-showcase` @ 7dc6804. Merge it into
`demo/edge-showcase` (PR) or cherry-pick. Nothing here touches `main`.

TL;DR
- **P4 is done.** `esrgan_x4_128_htp.SM8845.bin` (38,432,768 B, sha `dbb0ca49...b6e52c`) is built
  with my local QAIRT 2.51.0.260929 and **already ran on the 15R**: PSNR 69.18 dB (kodim23) and
  68.42 dB (kodim19) vs host ORT FP32, cosine >= 0.999997, about **300 ms/frame** NPU execute.
  It is in the private GitHub release `edge-demo-esrgan-sm8845-2026-11-17`; `fetch_assets.py`
  now downloads it, and with `--route auto` the demo now uses it for ESRGAN.
- **Two phone bugs fixed** (would have broken the phone hour): LIBDIR pick, and the cleanup
  step that would have deleted my existing `/data/local/tmp/qnn/demo` (636 MB).
- **D1 and D2 reproduce on my laptop** (33/50; cos 0.999995 / 0.999980).
- **The QAIRT SDK is not shared** (licence, below). You don't need it any more for the demo.

## 1. Phone state (read-only adb, 2026-11-17 ~11:40 IST)

| Item | Value |
|---|---|
| Device | OnePlus 15R, `CPH2767` (product CPH2767IN), `ro.soc.model` SM8845, Android 17 |
| Runtime (LIBDIR) | `/data/local/tmp/qnn/eval`: `qnn-net-run`, `snpe-net-run`, libQnnHtp, libQnnSystem, libQnnHtpV81{,Stub,Skel}, libQnnHtpPrepare, libSNPE, libSnpeHtpV81{Stub,Skel}, libSnpeHtpPrepare (all from QAIRT 2.51.0.260929, dated 30 Sep), plus the Nov-14 `out_*` dirs |
| Also present (Aditya's, do not touch) | `/data/local/tmp/qnn/demo` (636 MB, 24 Oct: full QAIRT lib set, model.dlc, model_quant.dlc, 50 frames), `cumsum/`, `snpe/`, `deploy7/`, top-level libs + many `*.SM8845.bin` |
| Mine from today | `/data/local/tmp/edge_demo_adi` (outside `qnn/`): ESRGAN bin, inputs, outputs of the smoke tests below (about 160 MB; Aditya removes it himself if wanted) |
| Free space | /data 145 GB free |
| Battery at check | 38 %, USB only: charge before the phone hour |

Nov-14 outputs backed up on Aditya's laptop at `~/rwkv-phone-backup/eval_2026-11-14`
(48 MB); the 50 `fp16_qnn` features.raw are bit-identical to the release tarball.

## 2. Bugs found and fixed in this branch

1. **Doctor picked the wrong LIBDIR.** `doctor()` took the first dir holding `qnn-net-run`; on the
   15R `find` lists `/data/local/tmp/qnn` (top level, QNN libs only, no SNPE) before `.../eval`.
   Result: `snpe: MISSING snpe-net-run, libSNPE.so, libSnpeHtpV81Stub.so, libSnpeHtpV81Skel.so`
   and the ESRGAN SNPE smoke test (runbook min 6-14) would stop. Fix (`engines/phone_engine.py`):
   prefer a dir holding both runners, and keep the assumed LIBDIR (`/data/local/tmp/qnn/eval`)
   when it qualifies. Checked against the real `find /data/local/tmp/qnn -maxdepth 3` inventory:
   LIBDIR = eval, qnn / qnn_optional / snpe / snpe_optional all complete.
2. **Device dir collided with Aditya's existing `/data/local/tmp/qnn/demo`.** Run files never
   collided, but the runbook cleanup `rm -rf /data/local/tmp/qnn/demo` would have deleted his
   636 MB folder. `device_dir` is now `/data/local/tmp/qnn/edge_demo` (manifest, engine
   docstring, runbook incl. the cleanup line).

## 3. P4: ESRGAN SM8845 context binary

Built on Aditya's laptop (Ubuntu, native Linux) on 2026-11-17:

    conda activate esrgan                    # env rebuilt from esrgan/requirements-esrgan.lock.txt
    python 3_edge_demo/common/fetch_demo_images.py --size 128 --crop 512     # Kodak shas match PLAN
    python 3_edge_demo/esrgan/export_esrgan.py --size 128                   # E1-E4 PASS
    conda activate qnn                       # python 3.12, for qairt-converter
    bash 3_edge_demo/esrgan/compile_esrgan_sm8845.sh

| Step | Result |
|---|---|
| Weights | `RealESRGAN_x4plus.pth` 67,040,989 B, sha `4fa0d389...82f1` (= PLAN) |
| Export | `esrgan_x4_128.onnx` sha `a421451a951504432c7490786e351940d65714762b05a188c40b673de4496f20`, **byte-identical to Lakshit's**; E1 0/0, E2 cos 1.0 (max diff <= 4.5e-6), E3 293.7135 GMAC exact, E4 30.383 < 6,550 |
| ONNX -> DLC | `qairt-converter`, 0 error lines; `esrgan_x4_128_fp32.dlc` 67,837,192 B sha `a6b9003d...811c32`; graph `esrgan_x4_128_fp32`; I/O `lr` [1,3,128,128] -> `sr` [1,3,512,512] float32, NCHW at the graph boundary (converter adds the NHWC transposes inside) |
| DLC -> context | `qnn-context-binary-generator`, soc_id 97 (arch overwritten 68 -> 81), fp16 relaxed, VTCM 8 MB, O3; only error line = the benign `unexpected GraphHtpSettings option 66` |
| Binary | `esrgan_x4_128_htp.SM8845.bin` 38,432,768 B, sha `dbb0ca49ed418e7ca8d760f827b79e5174960969b0bec97d20500a4022b6e52c` |

Manifest `esrgan_qnn` is filled in (bytes, sha, graph name). **Output name changed**: the local
DLC names the output `sr` (file `sr.raw`), not AI Hub's `output_0`; the manifest says so.
`decode_outputs()` was run on the real 15R output dir: (11, 3, 512, 512) float32 OK.

## 4. ESRGAN on the 15R (2026-11-17, 11:51 and 11:54 IST)

Run with `esrgan/phone_smoke_linux.sh` (native adb; runtime from `/data/local/tmp/qnn/eval`
read-only; writes only to `/data/local/tmp/edge_demo_adi`; no deletes):

| Image | Output | vs host ORT FP32 | NPU execute (avg of 11, qnn-profile-viewer) |
|---|---|---|---|
| kodim23 | `Result_0/sr.raw` 3,145,728 B, finite | cos 0.9999998, max abs 6.7e-3, **PSNR 69.18 dB** (S26: 69.16) | NetRun 302.9 ms, accelerator 300.0 ms (min 297.3 ms), 6 HVX threads |
| kodim19 | same, image checked by eye (sharp lighthouse) | cos 0.9999971, **PSNR 68.42 dB** (S26: 68.34) | NetRun 303.9 ms, accelerator 300.8 ms |

Context init about 70 ms. All 11 repeated outputs identical.

**Latency finding, not explained yet.** The 15R takes about 300 ms per frame vs AI Hub's S26
median of 29.5 ms (10x). VRWKV shows a gap in the same direction: 26.7 ms on the 15R (doc 18)
vs 4.76 ms on the S26 (doc 17), 5.6x. Tried: VTCM 0 (= max) instead of 8 MB and
`--perf_profile burst`: no change (303.7 ms). Not tried: the AI Hub DLC through SNPE on the 15R
(your runbook step, now the comparison), converter float16 options. For the page:
293.7 GMAC / 0.300 s = about 0.98 TMAC/s effective on the 15R NPU, vs 0.21 TMAC/s on your
20-thread laptop CPU (P1) = about 4.7x faster than the laptop, at PSNR 69 dB.

## 5. Laptop gates on Aditya's laptop (native Ubuntu, env `esrgan`)

The `~/rwkv-work` layout was rebuilt from Aditya's `~/qnn` with symlinks (same shas as recon):
`onnx/vrwkv_tiny_cumsum.onnx -> ~/qnn/vrwkv_tiny_cumsum_static.onnx` (be5a6404...dc26),
`ckpt/vrwkv_t_in1k_224.pth -> ~/qnn/ckpts/` (663f966a...f49f), `frames/real_bench -> ~/qnn/real_bench`.

| Gate | Result |
|---|---|
| fetch_assets | vrwkv_qnn OK, vrwkv_snpe OK, esrgan_qnn OK; esrgan_snpe MISSING (AI Hub DLC is only on your laptop) |
| D1 | top-1 **33/50**, control 33/50: PASS (43.6 ms/frame here) |
| D2 | fp16_qnn and fp32_snpe: cos **0.999995 / 0.999980**, top-1 33/50, agree 50/50, control identical: PASS |
| Phone dry run | not runnable here: `phone_engine.py` needs WSL (`wslpath`, `/mnt/c`, adb.exe). Run it on your laptop. |

## 6. What's on GitHub

- Branch `adi/phone-handoff`: the fixes, `esrgan/compile_esrgan_sm8845.sh`,
  `esrgan/phone_smoke_linux.sh`, the filled manifest, fetch of the new release, this file.
- Private prerelease `edge-demo-esrgan-sm8845-2026-11-17`: `esrgan_x4_128_htp.SM8845.bin`,
  `esrgan_x4_128_fp32.dlc`, `esrgan_sm8845_compile_logs.tar.gz` (convert/compile logs,
  dlc-info, htp configs), `esrgan_15r_smoke_2026-11-17.tar.gz` (runner logs, metadata,
  profiling logs + viewer text, one sr.raw per image, PNGs), `SHA256SUMS_esrgan_sm8845.txt`.
- **Not uploaded:** the QAIRT SDK. Its `LICENSE.pdf` (Qualcomm "AI Stack License") is
  non-transferable and says it gives no licence "to distribute or sublicense the Software on a
  standalone basis"; distribution is allowed only in object code "as incorporated in Your software
  application". If you need the SDK yourself, download QAIRT 2.51.0.260929 with your own Qualcomm
  account. The compiled model binary is our own artefact and is shared. Also not uploaded: the
  Real-ESRGAN weights (public, `fetch` from xinntao) and ImageNet frames (licence).

## 7. Your phone hour, updated

Your runbook still holds, with these changes (already in the branch):

    gh pr checkout <PR> # or: git fetch && git merge origin/adi/phone-handoff
    python 3_edge_demo/fetch_assets.py            # now also pulls the ESRGAN SM8845 bin
    python 3_edge_demo/demo.py --image ~/rwkv-work/esrgan/images/kodim23_512.png --engine phone --dry-run

- ESRGAN `--route auto` now resolves to **qnn** (the new bin; tested on the phone). The SNPE
  smoke test with the AI Hub DLC is now optional: run it as `--route snpe` to compare latency.
- D7 timing: ESRGAN on qnn writes a 3 MB output per inference; expect about 300 ms/frame.
- Doctor should print `LIBDIR /data/local/tmp/qnn/eval`, `qnn: complete`, `snpe: complete`.
- Cleanup removes only `/data/local/tmp/qnn/edge_demo`. Never `qnn/demo`, `qnn/eval` or anything else.
- Aditya unlocks the phone once for "Allow USB debugging"; charge it first.

## 8. Still open

- Eval slot: not found on Aditya's laptop or Drive (PLAN: 20-21 Nov, Prof. Vyas). Please share it.
- The 10x 15R vs S26 latency gap (section 4).
- PLAN.md P4 row updated to DONE; P5 numbers still to be written after the phone hour.
