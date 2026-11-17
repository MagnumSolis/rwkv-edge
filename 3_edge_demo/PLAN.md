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
| P3 | Demo app (`demo.py`, host + phone engines, `--dry-run`, HTML page) | dry-run validates all commands/sizes/lists; host engine reproduces doc 18 cosine on the 50 frames for VRWKV; page opens | TODO (needs adb.exe: install platform-tools to `C:\platform-tools`) |
| P4 | Phone kit (ESRGAN SM8845 context binary + device libs, or a script for Aditya) | compile log grep; binary size recorded | TODO, decided later |
| P5 | Phone hour: run both models, record NPU times and outputs | device outputs vs host; numbers into this file | TODO |

## 3. Recon (2026-11-17, Lakshit's laptop, WSL2 Ubuntu)

| Check | Result |
|---|---|
| Source branch | `origin/feat/qnn-route-and-eval` @ 3e2bd67 (PR #12). Local `demo/edge-showcase` created, no upstream, never pushed. |
| Conda envs | `rwkv`: py 3.11.17, onnx 1.16.1, onnxruntime 1.19.2, onnxsim 0.8.1, qai-hub 0.56.0, pillow 11.3.0, numpy 1.26.4. `rwkv-export`: py 3.11.17, torch 2.14.1+cpu, onnx 1.23.2, onnxruntime 1.30.0, onnxscript 0.7.2. New `esrgan`: py 3.11, torch 2.14.1+cpu, onnx 1.23.2, onnxruntime 1.30.0, onnxscript 0.7.2, onnxsim 0.4.36, pillow 13.0.0, numpy 1.26.4 (`3_edge_demo/esrgan/requirements-esrgan.lock.txt`). |
| AI Hub | qai_hub 0.56.0; "Samsung Galaxy S26" listed: chipset sm8850-ad, hexagon v81, soc-model 87, htp fp16 supported (also S26 Ultra, S26+, S26 Family). |
| VRWKV ONNX | `~/rwkv-work/onnx/vrwkv_tiny_cumsum.onnx` sha256 `be5a640479e46b155c5617aeca803b30674933ae02a94cc80e6a46e22603dc26` (expected be5a6404...dc26: MATCH). IR 10, opset 18, 2,288 nodes, `input` [1,3,224,224] -> `features` [1,192,14,14]. |
| Checkpoint | `~/rwkv-work/ckpt/vrwkv_t_in1k_224.pth` sha256 `663f966ab9860e43809d6e9beffc53f090487ac414aaf4ef06c9624f774cf49f` (expected 663f966a...f49f: MATCH). |
| adb.exe | NOT FOUND: not on the Windows PATH, not at `C:\platform-tools`, nowhere under `C:\Users\Lenovo` (depth 5), no Android SDK. P3 installs platform-tools. |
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
| E3 MACs | ONNX 293,713,5xx MAC = 293.7135 GMAC vs analytic 293.7135 GMAC, rel diff 0.00000%: PASS (first run failed only because the counter summed the two graph constants, the 0.2 residual scalar and the Resize scales, into "params" = 16,697,992; counter fixed to count Conv/MatMul/Gemm inputs only) |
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

| # | Date | Job | ID | URL | Result |
|---|---|---|---|---|---|
(filled in as jobs are created)

## 6. Decisions

- D1 (2026-11-17): demo images = Kodak set (unrestricted licence), 512 crop -> 128 input; three
  for the page, five for the gates.
- D2 (2026-11-17): RRDBNet is re-implemented with a provenance header naming BasicSR
  (Apache-2.0) for the architecture and Real-ESRGAN (BSD-3-Clause) for the weights, instead of
  a BSD-3-only header, because the reference architecture code is Apache-licensed.
- D3 (2026-11-17): AI Hub helpers reused by copying `hub_common.py` + `ten_input_gate.py` from
  `lakshit/aihub-cloud-track` rather than rewriting job logic.
- D4 (2026-11-17): the legacy TorchScript exporter is used for ESRGAN (constant Resize scales,
  IR 8, opset 17); the dynamo exporter is the coded fallback only.
