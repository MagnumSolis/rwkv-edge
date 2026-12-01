# 3_edge_demo: MLEE eval demo plan and live log

Owner: Lakshit Tanwar (with Claude Code). Branch: `demo/edge-showcase` (from
`origin/feat/qnn-route-and-eval` @ 3e2bd67, never pushed to main). Evals: 20-21 Nov 2026,
BITS Pilani, Prof. Vyas. Build time box: about 5 hours total. Phone (Aditya's OnePlus 15R,
SM8845, Hexagon v81, QNN socModel 97, QAIRT 2.51.0.260929 libs) available for about one hour
at the very end only; everything is built and tested without it first.

Standing rules: AGENTS.md (this branch) and the user's rules: plan mode first per phase; never
commit to main; never commit binaries, weights, data or tokens; grep every compile log for
errors; device outputs are the truth for device claims; no invented numbers; never resubmit
finished AI Hub jobs (reuse job IDs); never print the AI Hub token; STOP and report with
verbatim errors and job IDs at any gate failure.

## 1. Scope (FIXED, no additions)

Laptop app, one command: `python 3_edge_demo/demo.py --image X.jpg --engine host|phone [--dry-run]`
writes one static HTML page (images base64-embedded) and opens it with `explorer.exe`.

- Model 1 "our model": Vision-RWKV-Tiny cumsum graph. image -> preprocess (reuse
  `2_qnn_hardware_deployment/build_real_frames.py::preprocess`) -> engine -> 192x14x14 features
  -> reattach head (reuse `scripts/eval_outputs.py::load_head`) -> top-5 labels, NPU time,
  cosine vs host FP32. Phone binary: `vrwkv_cumsum_fp16_htp.SM8845.bin` from the private
  release `mlee-s1-artifacts-2026-11-14` (REST: `gh api` / `gh release download`).
- Model 2 "heavy showcase": Real-ESRGAN x4plus (RRDBNet re-implemented in
  `3_edge_demo/esrgan/rrdbnet.py` with provenance header; weights `RealESRGAN_x4plus.pth`,
  xinntao v0.1.0 release, key `params_ema`), static 1x3x128x128 -> 1x3x512x512 (64x64 fallback):
  input vs output side by side, NPU time, GMAC/frame, effective GMAC/s, laptop-CPU time for the
  same image, PSNR vs host ONNX.
- Engines: `host` (onnxruntime CPU, also the reference) and `phone` (adb.exe from Windows
  platform-tools, files staged under /mnt/c with `wslpath -w`; `qnn-net-run --retrieve_context`;
  runtime-reported NPU time shown SEPARATELY from the adb round-trip). `--dry-run` validates every
  command, file size and input list with no device. NO AI Hub engine, NO replay mode, NO fake-adb.
- AI Hub (Samsung Galaxy S26, QAIRT 2.51, as in doc 17) is used ONLY to validate ESRGAN on a
  v81 NPU before the phone. Budget: at most 8 new jobs.
- Phone kit: decided later (compile the ESRGAN SM8845 context binary locally if Aditya's QAIRT
  2.51.0.260929 folder is available, mirroring `compile_qnn_fp16.sh` without editing it; else a
  script Aditya runs).

Cuts from the earlier (cloud-container) recon plan: no AI Hub engine, no replay mode, no
fake-adb shim, no features beyond the list above.

## 2. Phases and gates

| Phase | What | Gates | Status |
|---|---|---|---|
| 0 | Recon, branch, plan | hashes match, AI Hub lists S26 | DONE 2026-11-17 |
| P1 | ESRGAN export + host gates | E1 strict load 0/0; E2 ONNX vs torch 5 images cos >= 0.99999 and max abs diff <= 1e-4; E3 MACs within 0.1% of analytic; E4 max abs activation < 6,550; static, onnxsim-folded, constant Resize scales | DONE 2026-11-17, all PASS (section 4) |
| P2 | AI Hub validation of ESRGAN (S26, QAIRT 2.51) | H1 compile OK + log grep; H2 every layer on NPU; H3 two profiles within 10%; H4 PSNR device vs host >= 35 dB per image | see section 5 |
| P3 | Demo app (`demo.py`, host + phone engines, `--dry-run`, HTML page) | D1 host top-1 33/50 on the 50 bench frames; D2 decode+score of the release tarball fp16_qnn outputs = doc 18 (cos 0.999995 / 0.999980, 33/50); D3 host pages for kodim23 + arbitrary JPEG; D4 phone dry-run (VRWKV qnn, ESRGAN snpe) | DONE 2026-11-17, D1-D4 PASS (section 7) |
| P4 | Phone kit (ESRGAN SM8845 context binary + device libs, or a script for Aditya) | compile log grep; binary size recorded | DONE 2026-11-17 (Aditya): `esrgan_x4_128_htp.SM8845.bin` 38,432,768 B, compile log = only the benign option-66 line; ran on the 15R, PSNR 69.18 dB, ~300 ms/frame. Device libs already in `/data/local/tmp/qnn/eval`. See HANDOFF_FROM_ADI.md |
| P5 | Phone hour: run both models, record NPU times and outputs | device outputs vs host; numbers into this file | DONE 2026-11-17 (Aditya, remote, native Ubuntu, `ADITYA_RUN.md`): all steps PASS, results in section 7 (P5 results) and release edge-demo-15r-run-2026-11-17 |

## 3. Recon (2026-11-17, Lakshit's laptop, WSL2 Ubuntu)

| Check | Result |
|---|---|
| Source branch | `origin/feat/qnn-route-and-eval` @ 3e2bd67 (PR #12). Local `demo/edge-showcase` created, no upstream, never pushed. |
| Conda envs | `rwkv`: py 3.11.17, onnx 1.16.1, onnxruntime 1.19.2, onnxsim 0.8.1, qai-hub 0.56.0, pillow 11.3.0, numpy 1.26.4. `rwkv-export`: py 3.11.17, torch 2.14.1+cpu, onnx 1.23.2, onnxruntime 1.30.0, onnxscript 0.7.2. New `esrgan`: py 3.11, torch 2.14.1+cpu, onnx 1.23.2, onnxruntime 1.30.0, onnxscript 0.7.2, onnxsim 0.4.36, pillow 13.0.0, numpy 1.26.4 (`3_edge_demo/esrgan/requirements-esrgan.lock.txt`). |
| AI Hub | qai_hub 0.56.0; "Samsung Galaxy S26" listed: chipset sm8850-ad, hexagon v81, soc-model 87, htp fp16 supported (also S26 Ultra, S26+, S26 Family). |
| VRWKV ONNX | `~/rwkv-work/onnx/vrwkv_tiny_cumsum.onnx` sha256 `be5a640479e46b155c5617aeca803b30674933ae02a94cc80e6a46e22603dc26` (expected be5a6404...dc26: MATCH). IR 10, opset 18, 2,288 nodes, `input` [1,3,224,224] -> `features` [1,192,14,14]. |
| Checkpoint | `~/rwkv-work/ckpt/vrwkv_t_in1k_224.pth` sha256 `663f966ab9860e43809d6e9beffc53f090487ac414aaf4ef06c9624f774cf49f` (expected 663f966a...f49f: MATCH). |
| adb.exe | Was absent on 2026-11-17 morning. Lakshit installed platform-tools: found at `C:\platform-tools-latest-windows\platform-tools\adb.exe` (Android Debug Bridge 1.0.41, version 37.0.1-15733141; not under `C:\platform-tools`). Runs from WSL; no device attached. |
| Local QAIRT | none. |
| Disk / RAM / CPU | WSL root 936 GB free; `C:` 30 GB free; RAM 7 GB (4 GB free); Intel i7-13645HX, 20 logical CPUs. |
| Release | `mlee-s1-artifacts-2026-11-14` (prerelease): `vrwkv_cumsum_fp16_htp.SM8845.bin` 26,734,592 B, `vrwkv_cumsum_fp32.dlc`, `vrwkv_cumsum_all_int16.dlc`, `SHA256SUMS.txt`, device runs, PDFs. `gh auth status` OK. |
| Existing AI Hub jobs for VRWKV (doc 17 Phase 2, reused, never resubmitted) | compile `jp2d0zq65`; profile `jp8r0klqg` (4.763 ms, 2,462/2,462 layers NPU); profile `j56me0knp` (4.751 ms); inference `jp37vrymg` (device cosine mean 0.999995, min 0.999981 on 50 frames); QAIRT 2.51.0.260929181845. |
| Helper code | `hub_common.py` and `ten_input_gate.py` brought over from `lakshit/aihub-cloud-track` (same content). |

Demo images (Kodak Lossless True Color Image Suite, released by Eastman Kodak for unrestricted
use, http://r0k.us/graphics/kodak/). Not committed; `3_edge_demo/common/fetch_demo_images.py`
rebuilds them. Each is centre-cropped to 512x512 (the truth shown beside the output) and
bicubic-downsampled to 128x128 (the model input).

| Image | Content | sha256 (original PNG) | Use |
|---|---|---|---|
| kodim23 | two macaws | e3111a2fd4da24af15d6459ef9eacfe54106b38e27b4a21821b75c3f5d2d5baf | demo + gates |
| kodim19 | lighthouse | b7450b264b1b0a411390d8931b112c27905a992520fc90569dc4b920aa32bbdc | demo + gates |
| kodim05 | motorbikes | 10349e963c5c813d327852f82c1795fa4148d69fedffc4c589bee458e3ac3d53 | demo + gates |
| kodim01 | door and brick wall | a56e27cbf5f843c048b6af1d6e090760e9c92fadba88b7dee0205918a37523bd | gates only |
| kodim20 | aircraft | 3b46c71e3b92a563820ba32936be8330c586c41f938efd94be938386aae4328a | gates only |

Weights: `RealESRGAN_x4plus.pth` from https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth,
67,040,989 B, sha256 `4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1`
(BSD-3-Clause, Real-ESRGAN). Architecture code: re-implemented from the BasicSR description
(Apache-2.0); both facts are in the header of `rrdbnet.py`.

## 4. P1 results (2026-11-17, env `esrgan`)

Commands:

    python 3_edge_demo/common/fetch_demo_images.py --size 128 --crop 512
    python 3_edge_demo/esrgan/export_esrgan.py --size 128      # log ~/rwkv-work/esrgan/logs/p1_export_128.log
    python 3_edge_demo/esrgan/host_bench.py --onnx ~/rwkv-work/esrgan/onnx/esrgan_x4_128.onnx --size 128

| Gate | Result |
|---|---|
| E1 strict load | 0 missing, 0 unexpected, 16,697,987 params: PASS |
| Export | legacy exporter (`dynamo=False`), opset 17, ir_version 8, raw 1,187 nodes -> onnxsim 1,093 nodes (Conv 351, LeakyRelu 279, Concat 276, Add 93, Mul 92, Resize 2); input `lr` [1,3,128,128], output `sr` [1,3,512,512]; both Resize nearest with constant scales [1,1,2,2]; `onnx.checker` OK. File `~/rwkv-work/esrgan/onnx/esrgan_x4_128.onnx`, 67,116,016 B, sha256 `a421451a951504432c7490786e351940d65714762b05a188c40b673de4496f20`. |
| E2 ONNX vs torch (5 images) | cosine 1.00000000 on all five; max abs diff 4.68e-6 (kodim23), 5.36e-6 (kodim19), 6.35e-6 (kodim05), 6.38e-6 (kodim01), 8.64e-6 (kodim20): PASS |
| E3 MACs | ONNX 293,713,477,632 MAC = 293.7135 GMAC vs analytic 293.7135 GMAC, rel diff 0.00000%: PASS (first run failed only because the counter summed the two graph constants, the 0.2 residual scalar and the Resize scales, into "params" = 16,697,992; counter fixed to count Conv/MatMul/Gemm inputs only) |
| E4 fp16 headroom | max abs activation over every module output on 5 images = 30.383 (body.22.rdb3.conv5, kodim05), limit 6,550: PASS |
| Host CPU (ORT 1.30.0, 20 logical CPUs, warmup 3, runs 10) | mean 1,400.8 ms, median 1,393.9, min 1,331.3, max 1,479.5 ms per frame; 293.7 GMAC/frame = 209.7 GMAC/s |

Export peak RSS 4.8 GB, 21 s wall (export + 5-image gates).

Analytic MAC formula (128x128 input, x4): RDB per pixel = 9*(64*32 + 96*32 + 128*32 + 160*32 +
192*64) = 239,616; body = 3*23*239,616*16,384 = 270.9 G; conv_first 0.028 G; conv_body 0.604 G;
conv_up1 (256^2) 2.416 G; conv_up2 (512^2) 9.664 G; conv_hr 9.664 G; conv_last 0.453 G;
total 293.7 G. At 64x64: 73.4 G.

## 5. P2: AI Hub job log (budget 8, Samsung Galaxy S26, QAIRT 2.51)

Script: `3_edge_demo/esrgan/aihub_validate.py` (uses `hub_common.py`). Compile options
`--target_runtime qnn_dlc --qairt_version 2.51`; run options
`--qnn_options default_graph_htp_precision=FLOAT16 --qairt_version 2.51`.

Run 1 (2026-11-17, 04:2x-04:3x UTC), `esrgan_x4_128.onnx` sha256 a421451a...496f20, uploaded
model `mqpz304po`, compiled target `mng1gp7lo` (DLC 67,748,288 B), QAIRT reported by the job
2.51.0.260929181845, graph `graph_1m0v8uea`. Outputs: `~/rwkv-work/esrgan/hub_outputs/esrgan_128/`
(summary.json, profile_1/2.json, device_outputs.npz, ort_fp32_outputs.npz, device PNGs, logs).

| # | Date | Job | ID | URL | Result |
|---|---|---|---|---|---|
| 1 | 2026-11-17 | compile qnn_dlc | jpr7xnneg | https://workbench.aihub.qualcomm.com/jobs/jpr7xnneg/ | SUCCESS; compiled I/O `lr` [1,3,128,128] f32 -> `output_0` [1,3,512,512] f32 (same layout as ONNX); compile log: 0 'error' lines |
| 2 | 2026-11-17 | profile 1 (fp16 HTP) | j578o79rp | https://workbench.aihub.qualcomm.com/jobs/j578o79rp/ | SUCCESS; 1,028/1,028 layers NPU; est. 25.740 ms (min), mean 29.67, median 29.93, p90 31.05, max 31.42 ms over 100 iters; peak mem 209.9 MB; first load 8,825 ms |
| 3 | 2026-11-17 | profile 2 (fp16 HTP) | jglqw1x8p | https://workbench.aihub.qualcomm.com/jobs/jglqw1x8p/ | SUCCESS; 1,028/1,028 NPU; est. 25.809 ms (min), mean 29.42, median 29.62, p90 30.95, max 31.25 ms; peak mem 223.7 MB |
| 4 | 2026-11-17 | inference, 3 demo images | j560od705 | https://workbench.aihub.qualcomm.com/jobs/j560od705/ | SUCCESS; vs host ORT FP32: cosine mean 0.9999997 / min 0.9999996, max abs diff 8.24e-3, all finite; PSNR kodim23 69.16 dB, kodim19 68.34 dB, kodim05 68.88 dB |

Jobs used: 4 of 8. No 64x64 attempt needed.

| Gate | Result |
|---|---|
| H1 compile OK + log grep | PASS: compile job SUCCESS, `grep -i error` on `jpr7xnneg.log` = 0 lines. Note below on the runtime logs. |
| H2 every layer on NPU | PASS: 1,028/1,028 on both profiles (compute_units {NPU: 1028}) |
| H3 profiles within 10% | PASS: 25.740 vs 25.809 ms, gap 0.3% |
| H4 PSNR >= 35 dB per image | PASS: min 68.34 dB (kodim19) |

Latency reading (plain language): AI Hub's "estimated_inference_time" is the fastest of 100 runs
(25.7 ms); the typical run is about 29.5 ms (median). Both are far below the laptop CPU's 1,401 ms
for the same 293.7 GMAC frame: about 10 TMAC/s effective on the S26 NPU at the median versus
0.21 TMAC/s on the 20-thread laptop CPU, a 47x speed-up. Per-layer profile: the dense-block convs
dominate (the `conv_token` group is 28% of cycles), then the two LeakyReLU after the upsamples,
the two layout transposes and the two Resizes.

H1 note (recorded, not a gate failure). The first version of `aihub_validate.py` grepped every
downloaded log and stopped because the three device RUNTIME logs (profile1, profile2, inference)
each contain 60 lines matching "error". These are AI Hub's on-device adsprpc messages at
"profiler/info" level and the known benign "QnnDsp <E> unexpected GraphHtpSettings option 66"
(docs/10 compile table). Differential control: the accepted doc 17 VRWKV runs jp8r0klqg,
j56me0knp and jp37vrymg carry exactly the same 60 lines each (18 of them
`fastrpc_get_domains_request failed`), and their compile log is also clean. Distinct lines
(counts per log):

    9  [adsprpc] fastrpc_apps_user.c:1129: Error: 0x14: remote_system_request failed.
    9  [adsprpc] fastrpc_apps_user.c:1101: Error: 0x14: fastrpc_get_domains_request failed. Unable to query available domains
    4  [adsprpc] log_config.c:687:Error : Unable to add watcher for folder /vendor/lib64/rfs/dsp : errno is Permission denied
    4  [adsprpc] log_config.c:687:Error : Unable to add watcher for folder /vendor/lib/rfsa/adsp : errno is Permission denied
    4  [adsprpc] fastrpc_apps_user.c:7196: open_dev : panic error codes sent successfully
    4  [adsprpc] fastrpc_apps_user.c:6192: Error 0xd: open_shell failed for domain 3 ... (errno Permission denied)
    4  [adsprpc] fastrpc_apps_user.c:4366: Error 0xe: remote_handle_control_domain failed for request ID 2 on domain 3 (errno Permission denied)
    4  [adsprpc] apps_std_imp.c:377: Error 0x2: apps_std_fopen_fd failed for .../cdsp/./libQnnHtpV81Skel.so (No such file or directory)
    4  [adsprpc] adspmsgd.c:104::error: 0x8000040d: AEE_SUCCESS == (nErr = adspmsgd_adsp1_wait(handle, &bytesToRead))
    4  [adsprpc] remote_handle_control failed for request ID 2 (3x errno Permission denied, 1x errno Success)
    4  [adsprpc] apps_std_fopen_fd done for .../aarch64-android/./libQnnHtpV81Skel.so (the retry that succeeds)
    4  [adsprpc] adspmsgd.c:114:Error 0x8000040d: adspmsgd_reader thread of domain 3 ... exiting (errno Success)
    2  QnnDsp <E> unexpected GraphHtpSettings option 66

The script now gates on the compile log only and records runtime-log lines as information
(`runtime_log_error_lines`). The run-1 `summary.json` keeps its original verdict string
("STOP: job logs contain 'error' lines") as the raw record; the gate table above is the
assessed result. Lakshit to confirm he accepts this reading.

## 7. P3 results (2026-11-17, env `esrgan`, branch demo/edge-showcase)

App: `python 3_edge_demo/demo.py --image X --engine host|phone [--dry-run] [--models vrwkv,esrgan]
[--route auto|qnn|snpe] [--repeats 20] [--open] [--adb PATH]`. Output `~/rwkv-work/demo_out/<ts>/`
(index.html with base64 images, results.json with a source per number, output PNGs); `--open` copies
the page to `C:\rwkv-demo-stage\pages\` and opens it with explorer.exe. Modules: `common/preprocess.py`,
`engines/host_engine.py`, `engines/phone_engine.py`, `assets/manifest.json`, `fetch_assets.py`,
`gates/d1_host_bench50.py`, `gates/d2_decode_tarball.py`, `RUNBOOK_PHONE_HOUR.md`.

Assets (`~/rwkv-work/demo_assets/`, verified by `fetch_assets.py` against SHA256SUMS.txt and the manifest):
`vrwkv_cumsum_fp16_htp.SM8845.bin` 26,734,592 B sha 9dab75f6...; `vrwkv_cumsum_fp32.dlc` 26,033,168 B
sha 402e1a9f...; `esrgan_x4_128.dlc` 67,748,288 B sha f7de2a94... (AI Hub compile jpr7xnneg, I/O `lr`
[1,3,128,128] -> `output_0` [1,3,512,512] float32 per AI Hub input/output spec); `esrgan_x4_128_htp.SM8845.bin`
MISSING (P4). Release tarball extracted read-only under `demo_assets/release/eval_runs/` (runs
015432, 015513, 020919; `Result_i/features.raw` 150,528 B; `execution_metadata.yaml` confirms input
`input` [1,224,224,3], output `features` [1,192,14,14]; runtime files `qnn-profiling-data_0.log`,
`SNPEDiag_0.log`).

| Gate | Result |
|---|---|
| D1 host engine, 50 bench frames | top-1 **33/50** (doc 18: 33/50); control `scripts/eval_outputs.py` 33/50; 16.6 ms/frame single runs: PASS |
| D2 decode+score of real 15R outputs (tarball run B) | fp16_qnn: cosine mean **0.999995** / min **0.999980**, top-1 33/50, agree 50/50; fp32_snpe identical; arrays bit-identical to `eval_outputs.load_variant`: PASS |
| D3 host pages | kodim23 (512 crop): VRWKV top-1 macaw 87.0% (then lorikeet 0.3%), host VRWKV median 14.6 ms, ESRGAN median 1,355.7 ms = 216.7 GMAC/s; arbitrary non-square JPEG (kodim20 768x512 q90): warplane 69.6% (projectile, wing, missile, airliner), VRWKV 15.2 ms, ESRGAN 1,466.1 ms = 200.3 GMAC/s. Pages: 2 panels, 5 images, no empty cells, phone cells "not run (host only)", footer with S26 jobs. ESRGAN output PNG inspected (sharp aircraft): PASS |
| D4 phone dry run | adb.exe `C:\platform-tools-latest-windows\platform-tools\adb.exe`; VRWKV -> route qnn (bin 26,734,592 B sha OK, input 602,112 B NHWC, lists `# input` + 1 / 21 paths); ESRGAN -> route snpe (dlc 67,748,288 B sha OK, input 196,608 B NCHW, lists 1 / 21 paths, no header); assets staged under `C:\rwkv-demo-stage\assets`; 26 adb commands printed; `--route qnn --models esrgan` reports the missing SM8845 binary cleanly: PASS |

Host timings on this laptop (i7-13645HX, ORT 1.30.0, 20 threads, median of 20): VRWKV 14.6 to 16.2 ms,
ESRGAN 1,356 to 1,518 ms (thermal/background spread).

Timing on the phone (decision D7): doctor saves both runners' `--help`; `--num_inferences` found ->
flag mode (+ `--keep_num_outputs 1` if present), else list mode with the ESRGAN upper-bound label.
Dry run cannot know the flags, so it shows list mode.

### P5 results: OnePlus 15R, remote run by Aditya (2026-11-17, 17:50 to 17:58 IST)

Source: `3_edge_demo/RESULTS_15R_RUN_FROM_ADI.md` (numbers copied verbatim; run dirs are the
`demo_out/<ts>/` folders inside `edge_demo_15r_run_2026-11-17.tar.gz`, private prerelease
edge-demo-15r-run-2026-11-17). Phone: OnePlus 15R CPH2767 (SM8845), runtime
`/data/local/tmp/qnn/eval` (QAIRT 2.51.0.260929). Laptop: Aditya's native Ubuntu, 16 logical
CPUs, onnxruntime 1.30.0. Phone times are the differential per-frame time (T21 - T1) / 20, R = 20,
unless stated. Doctor: qnn-net-run has `--num_inferences`, `--duration`, `--keep_num_outputs`
(timing mode flag); snpe-net-run has `--duration`, `--keep_num_outputs` (timing mode list).
No STOP, no traceback, every exit code 0, no code changes.

ESRGAN x4 on the 15R NPU, qnn route (`esrgan_x4_128_htp.SM8845.bin`), 9 runs:

| Run dir | Image | Phone ms/frame | PSNR vs host | Laptop CPU ms | Speed-up |
|---|---|---|---|---|---|
| 20261117_175220 | kodim23 | 294.82 | 69.18 dB | 1,206.7 | 4.1x |
| 20261117_175238 | kodim19 | 297.16 | 68.42 dB | 1,209.0 | 4.1x |
| 20261117_175253 | kodim05 | 302.62 | 68.94 dB (first 15R value; S26 gave 68.88) | 1,838.5 (outlier) | 6.1x |
| take 1 (20261117_175539 / 175555 / 175612) | kodim19 / kodim05 / kodim23 | 294.24 / 300.62 / 300.57 | 68.42 / 68.94 / 69.18 dB | kodim23: 1,193.7 | kodim23: 4.0x |
| take 2 (20261117_175643 / 175702 / 175722) | kodim19 / kodim05 / kodim19 | 298.03 / 294.56 / 301.30 | 68.42 / 68.94 / 68.42 dB | first two runs: 2,091 and 2,144 (outliers) | - |

- ESRGAN phone time: **294 to 303 ms/frame** over the 9 runs (294.24 to 302.62); `sr.raw` passed the
  3,145,728 B size check every time; matches Aditya's smoke run (NetRun 302.9 / 303.9 ms) within 3%.
- PSNR phone vs host: **69.18 / 68.42 / 68.94 dB** (kodim23 / kodim19 / kodim05).
- Laptop CPU ESRGAN: **1,194 to 1,228 ms** in clean runs, so the NPU is **about 4x** faster
  (4.0x to 4.1x on the pages); outliers **1,838.5 to 2,144 ms** under other load (cause not
  checked). Each page shows the live number of its own run.

VRWKV on the 15R NPU, qnn route (`vrwkv_cumsum_fp16_htp.SM8845.bin`):

| Run dir | Image | Phone top-1 / host top-1 | Cosine phone vs host | Phone ms/frame |
|---|---|---|---|---|
| 20261117_175318 | kodim23 | macaw / macaw (host 87.0%) | 0.9999982 | 30.77 |
| 20261117_175612 (take 1) | kodim23 | macaw / macaw | 0.999998 | 28.92 |
| 20261117_175722 (take 2) | kodim19 | beacon / beacon | 0.999998 | 28.13 |
| bench5_20261117_175321 (R = 5) | bench frames 0 to 4 | agreement 5/5 | min 0.9999829 (0.9999829 to 0.9999969) | 27.96 to 36.40 (R = 5, noisier) |

- VRWKV phone time: **28.1 to 30.8 ms/frame** at R = 20 (doc 18 NetRun: 26.66 ms); cosine
  **0.999998**; bench5 **PASS** (min 0.9999829 >= 0.99998, 5/5 top-1 agreement).

Demo takes (`run_phone_demo.sh`, screen-recorded): take 1 (last image kodim23) **51 s**, take 2
(kodim19) **61 s**, both exit 0, 0 "not run" cells on either final page, both footer blocks
render. Verdict in the source: about 1 minute per take, so it can run live at the eval.

Open items from the source: phone cleanup `rm -rf /data/local/tmp/qnn/edge_demo` was not run by
the agent and is pending for Aditya by hand; the recording (2:22, MP4) shows the terminal only, so
the release carries full-page screenshots of both final pages (`page_take1_kodim23.png`,
`page_take2_kodim19.png`). Diagnostic (SNPE route): decision D9.

## 6. Decisions

- D10 (2026-11-24): video demo on branch `demo/video` (`video_demo.py`, `run_video_demo.sh`,
  `engines/video_phone.py`, `video_page.py`, `make_test_clip.py`, gates `gates/v_video_gates.py`).
  - **One call per clip:** N distinct NHWC raws plus a distinct-entry list go to the phone in ONE
    directory push. One 30 s check confirms that list.txt and N raws landed (A6). Then ONE
    qnn-net-run call and ONE pull follow. The image demo's `validate_list` and `PhoneEngine` are
    unchanged.
  - **adb:** every call uses `-s SERIAL` with a 30 / 60 / 180 s timeout. The binary is pushed only
    if the phone copy's size + sha256 differ, or if that check is unavailable (A4).
  - **Timing rule:** per-frame NPU ms comes from the runtime's own profile
    (`latency_stats.py::qnn` on the qnn-profile-viewer CSV) only when it gives exactly N rows.
    Otherwise it is (call wall time) / N, labelled "wall-clock incl. overhead, runtime timer
    unavailable". The two are never mixed. Frame 0 is the warm-up: it is marked, excluded from
    mean / median / p95, fps and the budget count, and kept as `warmup_ms` (A2).
  - **Dry run:** no device calls. Phone features are host features + 1e-3 relative noise (seed 0).
    NPU times come from the Nov 14 fixture `eval_run_20261114_015513/fp16_qnn_profile.csv`, cycled
    when N > 50 and labelled so (A1). Every section of a dry-run page shows a DRY RUN banner.
  - **Cleanup:** `--cleanup` removes `/data/local/tmp/qnn/edge_demo` only. Each live run removes its
    own `video_<ts>` dir after the pull.
  - **Offline gates on Lakshit's WSL laptop (2026-11-24):** V0 and V6 (image dry run unchanged, 47
    adb commands identical), V1 to V5 all PASS. The live run is not yet done (needs the 15R).

- D9 (2026-11-17): SNPE diagnostic (`RESULTS_15R_RUN_FROM_ADI.md` step 5, run dir
  20261117_175337, kodim23). The AI Hub DLC through `snpe-net-run --use_dsp` runs at
  **162.95 ms/frame** (upper bound: list mode, each 3.1 MB output written to phone storage) vs
  **294.82 ms/frame** for our SM8845 context binary on the qnn route, at equal PSNR (69.18 dB).
  Its single-call time T1 is **34.7 s** (34,689 ms; SNPE builds the HTP graph at every start), so
  the SNPE route is **not used for the demo**. Same chip, same runtime libs, same PSNR: part of the
  15R vs S26 gap (about 300 ms vs 29.5 ms median) is our context-binary compile settings; the
  AI Hub DLC is still about 5.5x slower than the S26 median, so the phone or runtime may explain
  the rest. Semester-2 follow-up: build the context binary from the AI Hub DLC with
  `qnn-context-binary-generator` and compare; compare AI Hub's compile options (job jpr7xnneg) with
  ours (fp16_relaxed_precision 1, vtcm_mb 8, O 3, soc_id 97); read the pulled `out_21_runtime/`
  profile with `snpe-diagview` for the per-layer split.
- D8 (2026-11-17): the phone engine auto-detects WSL (`/proc/version` mentions microsoft) vs native
  Linux. Native uses `adb` from PATH, Linux paths, staging inside `demo_out/<ts>/phone`, `xdg-open`;
  WSL behaviour unchanged. The AI Hub ESRGAN DLC is shared as private prerelease
  edge-demo-esrgan-aihub-dlc-2026-11-17 so the SNPE diagnostic runs on Aditya's laptop.

- D6 (2026-11-17, Lakshit): ACCEPTED the reading of the AI Hub runtime logs: the 60 adsprpc /
  option-66 lines per runtime log are benign by differential control against doc 17 jobs
  jp8r0klqg, j56me0knp, jp37vrymg; H1 gates on the compile log. Licence header naming BasicSR
  (Apache-2.0) + Real-ESRGAN (BSD-3) accepted.
- D7 (2026-11-17, Lakshit): phone timing. The doctor saves `qnn-net-run --help` and
  `snpe-net-run --help` from the phone. If a runner offers a repeat / limit-output flag
  (num_inferences, duration, keep_num_outputs or similar), the timing run uses it and a separate
  1-input run supplies the output to pull; otherwise the list method (1 vs R+1 inputs, same
  frame) is used and the ESRGAN number is labelled "includes writing each 3 MB output to phone
  storage (upper bound)". VRWKV (150 KB output) needs no label.
- D5 (2026-11-17): H1 is the compile log. AI Hub device runtime logs always carry the
  adsprpc 'Error' lines above (same in the accepted doc 17 runs); they are recorded, not gated.

- D1 (2026-11-17): demo images = Kodak set (unrestricted licence), 512 crop -> 128 input; three
  for the page, five for the gates.
- D2 (2026-11-17): RRDBNet is re-implemented with a provenance header naming BasicSR
  (Apache-2.0) for the architecture and Real-ESRGAN (BSD-3-Clause) for the weights, instead of
  a BSD-3-only header, because the reference architecture code is Apache-licensed.
- D3 (2026-11-17): AI Hub helpers reused by copying `hub_common.py` + `ten_input_gate.py` from
  `lakshit/aihub-cloud-track` rather than rewriting job logic.
- D4 (2026-11-17): the legacy TorchScript exporter is used for ESRGAN (constant Resize scales,
  IR 8, opset 17); the dynamo exporter is the coded fallback only.
