# 9. Laptop Runbook — QNN Quantization & Device Deployment

Everything in docs 1–8 runs anywhere.

> **CORRIGENDUM (2026-10-22, from live execution — see doc 10):** in QAIRT
> 2.51 the `snpe-dlc-quantize` wrapper is broken (bash getopt bug) and
> `snpe-dlc-quant` has **no** `--quantize_overrides` flag. Use
> `qairt-quantizer` instead; overrides are supplied as an encodings JSON
> (dump with `--dump_encoding_json`, or embed via the converter's
> `--quantization_overrides`). The step-3 commands below are kept for
> historical context; the current authoritative procedure is
> **docs/11-execution-brief.md** (phases Q1–Q7). This doc is the exact sequence to run
**on the Ubuntu host ("wheel-of-fortune")** with the QAIRT SDK at
`~/qnn/qairt/2.51.0.260929` and the OnePlus 15R attached. It also implements
the decision from doc 8 §8.6: quantization happens in *Qualcomm's* toolchain
(per-node dtype control), not in onnxruntime.

## What to bring from the sandbox/export machine

```
vrwkv_tiny.onnx        (34.9 MB)   ┐ must travel together
vrwkv_tiny.onnx.data  (105 MB)    ┘ (external tensors)
```
Reproduce them anytime with:
`python 1_mlee_quantization/export_onnx.py --vrwkv_repo <clone> --ckpt vrwkv_t_in1k_224.pth --out vrwkv_tiny.onnx`
(gate: cosine ≥ 0.9999 vs torch — measured 1.000000).

## Step 0 — environment sanity (host)

```bash
conda activate qnn   # onnx 1.16.1, onnxruntime 1.19.2, onnxsim 0.8.1
export QAIRT_SDK_ROOT=~/qnn/qairt/2.51.0.260929
adb devices          # OnePlus 15R must show up, USB debugging on
```

## Step 1 — (optional but wise) simplify the graph first

```bash
python -m onnxsim vrwkv_tiny.onnx vrwkv_tiny_sim.onnx
```
The WKV subgraph is ~30k elementwise ops; constant-folding the decay
exponentials may shrink it a lot and ease the DLC converter. If
`snpe-onnx-to-dlc` fails on an op, capture the exact op error — do NOT
silently modify the model.

## Step 2 — ONNX → DLC (FP32 baseline first)

```bash
$QAIRT_SDK_ROOT/bin/x86_64-linux-clang/snpe-onnx-to-dlc \
    --input_network vrwkv_tiny.onnx -o vrwkv_tiny_fp32.dlc
```
SDK checker version warnings are benign (pitfall 2, doc 6). If it fails on
our opset-18 graph (the dynamo exporter cannot emit 17 — doc 4), first try
onnxsim output, then record the exact op error for follow-up.

## Step 3 — mixed-precision quantization with per-node control

The collapse evidence (docs 5, 8) says: bulk GEMMs INT8, the WKV elementwise
dataflow stays float. In the QNN/SNPE toolchain:

```bash
# calibration reader: raw float32 frames, same preprocessing as export
# (100–200 frames per the methodology)
$QAIRT_SDK_ROOT/bin/x86_64-linux-clang/snpe-dlc-quantize \
    --input_dlc vrwkv_tiny_fp32.dlc \
    --input_list raw_frames_list.txt \
    --output_dlc vrwkv_tiny_int8_mixed.dlc \
    --quantize_overrides overrides.json
```

`overrides.json` — the encoding of doc 8's finding. The WKV subgraph nodes
are the elementwise chains; their outputs must NOT be quantized:

```json
{
  "activation": {
    "default": "int8",
    "overrides": { "<wkv_node_or_output_names>": "float16" }
  },
  "param":    { "default": "int8" }
}
```

How to enumerate `<wkv_node_or_output_names>`: the same backward-slice logic
as `wkv_sensitive_matmuls()` in `mixed_precision_ptq.py` — any tensor
produced by an elementwise chain of depth ≥ 10 upstream, plus the outputs of
the 72 WKV-adjacent MatMuls. Run on any machine with onnx installed:

```bash
python - <<'EOF'
from importlib.machinery import SourceFileLoader
import onnx, sys
sys.path.insert(0, "1_mlee_quantization")
from mixed_precision_ptq import wkv_sensitive_matmuls
m = onnx.load("vrwkv_tiny.onnx")
print("\n".join(wkv_sensitive_matmuls(m)))
EOF
```
Then follow each excluded MatMul's *consumers* in Netron to list the
elementwise outputs that need the float16 override. **Success criterion:**
cosine ≥ 0.98 between the mixed-precision DLC and the FP32 DLC outputs on the
same frames (evaluate via `snpe-dlc-quantize --quant_dump` debug outputs or
run both DLCs with `qnn-net-run` on host x86 first).

## Step 4 — HTP context binary (SM8845 / v81 — NOT v68)

```bash
$QAIRT_SDK_ROOT/bin/x86_64-linux-clang/qnn-context-binary-generator \
    --dlc_path vrwkv_tiny_int8_mixed.dlc \
    --backend $QAIRT_SDK_ROOT/lib/x86_64-linux-clang/libQnnHtp.so \
    --backend_extensions_lib_path $QAIRT_SDK_ROOT/lib/x86_64-linux-clang/libQnnHtpNetRunExtensions.so \
    --binary_file vrwkv_mixed_htp.bin --htp_socs sm8845 \
    --output_dir ctx --log_level info
```

**Mandatory check in the log:** `v81` and `soc sm8845` must appear
(pitfall 4). `UNKNOWN_SDM` / v68 = the silent-wrong-arch failure.

`2_qnn_hardware_deployment/compile_and_deploy.sh` wraps steps 2–5.

## Step 5 — device run + latency

```bash
python 2_qnn_hardware_deployment/generate_raw_tensors.py \
    --onnx vrwkv_tiny.onnx --num 50 --out_dir deploy
# push ctx/vrwkv_mixed_htp.bin.SM8845.bin + deploy/* to /data/local/tmp/qnn
# qnn-net-run --retrieve_context ... --input_list input_list.txt \
#   --profiling_level detailed   (golden commands: doc 6 step C)
```

Record: per-frame latency mean/p50/p99 over 20–50 frames, model sizes
(FP32 vs mixed), and output cosine (pull `Result_0/*.raw`, compare to FP32
outputs). Targets: **16–25 ms/frame, cosine ≥ 0.98, ~110→~28 MB** (doc 7).

## Fallbacks (decision tree)

- DLC conversion fails on an op → onnxsim first; then exact-op error to the
  repo; worst case the Termux ORT-Mobile comparative study (doc 7).
- Mixed-precision DLC cosine < 0.98 → widen the float16 override set (SQNR
  ranking decides which nodes move next, `sqnr_profile.py`).
- FP16 dtype friction in the converter → INT16 activations for the WKV
  dataflow (pre-approved fallback in the Oct 12 decisions).

## What to report back (so the docs stay the source of truth)

1. Exact console lines of each step (esp. any error, verbatim).
2. The v81/sm8845 confirmation line from step 4.
3. Latency table + cosine + file sizes.
They go into `docs/10-device-results.md` and update `docs/README.md` status.
