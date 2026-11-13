# rwkv-edge: Mixed-Precision Vision-RWKV on a Smartphone NPU

MLEE course project, BITS Pilani (Semester I, 2026-27).
Aditya Pradhan, Lakshit Tanwar. Supervisor: Prof. Ritesh Vyas.

We quantized Vision-RWKV-Tiny (arXiv:2403.02308) and ran it bare-metal on the Hexagon v81
NPU of a OnePlus 15R (Snapdragon 8 Gen 5, SM8845), measured headless over ADB.

| Result (on the phone, 50 held-out ImageNet-val frames) | Value |
|---|---|
| Naive INT8 cosine vs FP32 | 0.283 (unrolled graph), 0.063 (cumsum graph): collapsed |
| Mixed INT16 activations / INT8 weights cosine vs FP32 | **0.9968** (gate ≥ 0.98) |
| Model size | **7.78 MB** vs 52.4 MB FP32 (−85%) |
| Latency, FP32 cumsum graph, SNPE runtime | 64.5 ms/frame (8.1× faster than the 521.0 ms unrolled graph) |
| Latency, same graph as a QNN fp16 context binary | **26.7 ms/frame**, outputs byte-identical to SNPE (target 25 ms) |
| ImageNet top-1 on the device (FP32, mixed, QNN) | 33/50 each, same class as host FP32 on 50/50 frames |

Full table and findings: [docs/14-final-results.md](docs/14-final-results.md); the Nov 14 QNN
runtime test: [docs/18-qnn-fp16-device-results.md](docs/18-qnn-fp16-device-results.md).
Submission material: [poster/poster.tex](poster/poster.tex),
[report/report-draft.md](report/report-draft.md), figures in [figs/](figs/).

## Repository map

| Path | Contents |
|---|---|
| `1_mlee_quantization/` | ONNX export (`export_onnx.py`), pure-torch and cumsum Bi-WKV (`bi_wkv_torch.py`, `bi_wkv_cumsum.py`), graph rewrites, SQNR profiling, synthetic toolchain gates |
| `2_qnn_hardware_deployment/` | real-frame builder, golden-pipeline compile (`compile_and_deploy.sh`), QNN fp16 context binary (`compile_qnn_fp16.sh`) |
| `scripts/` | phone demo + evaluation (`demo_device.sh`), scoring (`eval_outputs.py`, `latency_stats.py`), figures (`pareto_plot.py`, `method_figs.py`) |
| `docs/` | engineering record 01-16 (submitted, frozen) and 18 (QNN runtime test); start with 14, 12, 13 |
| `poster/`, `report/`, `figs/` | MLEE submission material |

Model binaries (`*.onnx`, `*.dlc`, `*.bin`), the Qualcomm SDK and the ImageNet frames are not
in git: they are large, licensed (QAIRT SDK, ImageNet Terms of Access), or rebuilt by the steps
below.

## Reproduce

Host: Ubuntu 24.04, Qualcomm QAIRT 2.51.0.260929 at `~/qnn/qairt/2.51.0.260929`, conda envs
`torch` (PyTorch, onnxruntime, matplotlib) and `qnn` (onnx 1.16.1, onnxruntime 1.19.2,
onnxsim 0.8.1). Environment details and the 15-item pitfall catalog: [AGENTS.md](AGENTS.md).

1. **Export** (pretrained `vrwkv_t_in1k_224.pth`, head stripped, static 224×224×3; gate:
   torch vs ONNX cosine 1.000000):

       python 1_mlee_quantization/export_onnx.py --wkv cumsum --out vrwkv_tiny_cumsum.onnx

2. **Simplify and clean** (onnxsim, then remove the 24 no-op ScatterNDs bit-exact):

       onnxsim vrwkv_tiny_cumsum.onnx vrwkv_tiny_cumsum_sim.onnx
       python 1_mlee_quantization/rewrite_static_qshift.py vrwkv_tiny_cumsum_sim.onnx vrwkv_tiny_cumsum_static.onnx

3. **Frames** (ImageNet-1k val: 200 calibration, 50 held-out benchmark, disjoint):

       python 2_qnn_hardware_deployment/build_real_frames.py --num 200 --stride 250 --out ~/qnn/real_calib
       python 2_qnn_hardware_deployment/build_real_frames.py --num 50 --base_offset 125 --stride 1000 --out ~/qnn/real_bench

   The cumsum DLC reads raw NHWC input (pitfall 12), so write NHWC copies for the phone:

       python -c "import numpy as np, glob, os; os.makedirs(os.path.expanduser('~/qnn/real_bench_nhwc'), exist_ok=True); [np.load(f).transpose(0,2,3,1).tofile(os.path.expanduser('~/qnn/real_bench_nhwc/input_%s.bin' % f[-7:-4])) for f in sorted(glob.glob(os.path.expanduser('~/qnn/real_bench/frame_*.npy')))]"

4. **Convert and quantize** (converter embeds 16-bit activation overrides, quantizer
   calibrates; docs/10 "Step 1" and the cumsum quantization step):

       snpe-onnx-to-dlc --input_network vrwkv_tiny_cumsum_static.onnx -o vrwkv_cumsum_fp32.dlc
       snpe-onnx-to-dlc --input_network vrwkv_tiny_cumsum_static.onnx \
           --quantization_overrides cumsum_all_int16_overrides.json -o vrwkv_cumsum_fp32_ovr.dlc
       qairt-quantizer --input_dlc vrwkv_cumsum_fp32_ovr.dlc --input_list calib_list.txt \
           --output_dlc vrwkv_cumsum_all_int16.dlc --bias_bitwidth 32 --target_backend HTP

5. **QNN fp16 context binary** for the whole-graph runtime:

       bash 2_qnn_hardware_deployment/compile_qnn_fp16.sh ~/qnn/vrwkv_cumsum_fp32.dlc ~/qnn/qnn_route

6. **Run on the phone and score** (USB debugging on; pushes runtimes, runs FP32-SNPE,
   mixed-SNPE and fp16-QNN on the 50 benchmark frames, pulls every output, prints cosine,
   ImageNet top-1 and per-frame latency):

       bash scripts/demo_device.sh

   The script reads the phone's SoC and also supports a Galaxy S23 (SM8550, Hexagon v73) as a
   second device: compile its binary first with
   `SOC=SM8550 bash 2_qnn_hardware_deployment/compile_qnn_fp16.sh`, and with two phones on USB
   pick one with `ANDROID_SERIAL=<serial>` (from `adb devices`).

7. **Figures**:

       python scripts/pareto_plot.py && python scripts/method_figs.py

Exact flags, logs and every measured number are in [docs/10](docs/10-device-results.md);
the reasoning behind each step is in [docs/13](docs/13-decision-index.md).
