# 11. Execution Brief — QNN Quantization + SM8845 Deploy (for an autonomous agent)

Self-contained instructions for an agent running ON the Ubuntu laptop
("wheel-of-fortune") with the QAIRT SDK and the OnePlus 15R attached.
Everything the agent needs is here; background is in docs 1–10.
**Report every number back verbatim; append results to
docs/10-device-results.md as you go.**

## Environment

- conda env `qnn` (onnx 1.16.1, onnxruntime 1.19.2, onnxsim 0.8.1)
- `QAIRT_SDK_ROOT=~/qnn/qairt/2.51.0.260929`, `SNPE_ROOT=$QAIRT_SDK_ROOT`,
  `PYTHONPATH=$SNPE_ROOT/lib/python:$PYTHONPATH`, and
  `PATH=$QAIRT_SDK_ROOT/bin/x86_64-linux-clang:$PATH` — export ALL of these
  in every shell (the wrappers silently break without them).
- Working dir `~/qnn` containing: `vrwkv_tiny.onnx`, `vrwkv_tiny.onnx.data`,
  `vrwkv_tiny_sim.onnx`, `vrwkv_tiny_fp32.dlc` (28 MB, conversion verified).
- Toolchain pitfalls already hit — see docs/10 §"Toolchain discoveries".
  Do NOT use `snpe-dlc-info` (broken) or the `snpe-dlc-quantize` wrapper
  (broken). Use `qairt-quantizer` / `snpe-dlc-quant`.
- Device: OnePlus 15R, serial `3C167P001DX00000`, deploy dir
  `/data/local/tmp/qnn` (already contains qnn-net-run + HTP stub/skel libs
  from the earlier verified golden-pipeline run). Verify with `adb devices`.

## The model's tensor names

ONNX input name is `input` (fixed by export_onnx.py), shape (1,3,224,224),
float32. Output name `features`, shape (1,192,14,14), float32. DLC names may
differ (converter renames slices etc.) — enumerate via
`qairt-quantizer --dump_encoding_json` before writing overrides.

## Phase Q1 — calibration data

Generate 150 calibration frames + 50 benchmark frames (raw float32,
little-endian, extent exactly 1×3×224×224×4 = 602112 bytes each):

```bash
cd ~/qnn
python <repo>/2_qnn_hardware_deployment/generate_raw_tensors.py \
    --onnx vrwkv_tiny_sim.onnx --num 150 --out_dir calib
python <repo>/2_qnn_hardware_deployment/generate_raw_tensors.py \
    --onnx vrwkv_tiny_sim.onnx --num 50 --out_dir deploy
```

Calibration input_list file for the quantizer (absolute paths, one per
line, plain text — quantizer flavor takes raw file paths, NOT the
`# tensor_name` header that qnn-net-run uses; if the tool complains about
format, switch to the header format):

```bash
ls -d ~/qnn/calib/*.bin | awk '{print $0" "$0}' > /dev/null  # placeholder: single-input
find ~/qnn/calib -name "*.bin" | sort > ~/qnn/calib_list.txt
```

## Resume note (2026-10-22 PM — read before running Q2)

Phases Q1 ran successfully (150 calib + 50 benchmark frames; caveat: both
sets used seed 42, so regenerate the benchmark set with a different seed
before the final numbers — e.g. --seed 7). Phase Q2 then hit the QNN DLC
deserializer bug: the FP32 DLC cannot be read by ANY SDK tool. Root cause
proven by bisect (details in docs/10 §"Phase Q2"): 24 no-op ScatterND
branches from the Q-shift's empty rolls produce zero-extent tensors that
the SDK serializer writes but its deserializer cannot repopulate.

**APPROVED FIX (decision recorded in docs/10):** apply the staged
zero-extent fix (remove the 24 no-op ScatterND branches / empty-roll
tensors). Before proceeding, MUST pass the fix gate:
1. Fixed ONNX vs vrwkv_tiny_sim.onnx outputs: cosine ≥ 0.99999 on ≥ 10
   diverse inputs (onnxruntime).
2. Re-converted DLC readable by qairt-quantizer, snpe-net-run (one host
   frame), AND snpe-dlc-info (which must now work — use it to enumerate
   tensor names for the Q4 overrides).
3. Record before/after op counts + file size in docs/10.
Then resume Q2 below with the FIXED dlc as --input_dlc, and regenerate
input bins from the fixed ONNX only if its input name/shape changed
(it should not).

## Phase Q2 — naive full-INT8 (the collapse data point, QNN flavor)

Run FIRST regardless of accuracy, to reproduce the doc-8 collapse in the
QNN toolchain (ORT gave cosine 0.26):

```bash
qairt-quantizer --input_dlc vrwkv_tiny_fp32.dlc \
    --input_list ~/qnn/calib_list.txt \
    --output_dlc vrwkv_tiny_int8_naive.dlc \
    --bias_bitwidth 32 --use_per_row_quantization --target_backend HTP \
    --dump_encoding_json
```

If `--dump_encoding_json` writes a JSON (find `*.json` in cwd /
`encodings/`), SAVE it — it enumerates every tensor name and is the basis
for the overrides file.

## Phase Q3 — evaluate FP32 vs INT8-naive on host (cosine gate)

Run both DLCs on host CPU via `snpe-net-run` (or `qairt-net-run` if 2.51
renamed it) with the SAME raw input bins, compare `Result_0` outputs:

```bash
mkdir -p out_fp32 out_int8
snpe-net-run --container vrwkv_tiny_fp32.dlc --input_list deploy_list.txt  # output dir flag may be --output_dir
snpe-net-run --container vrwkv_tiny_int8_naive.dlc --input_list deploy_list.txt
python - <<'EOF'
import numpy as np, glob, os
def load(d):
    return [np.fromfile(f, np.float32) for f in sorted(glob.glob(d+"/**/Result_0/*.raw", recursive=True))]
a, b = load("out_fp32"), load("out_int8")
cos = [float(np.dot(x,y)/(np.linalg.norm(x)*np.linalg.norm(y))) for x,y in zip(a,b)]
print("frames:", len(cos), "mean cosine:", np.mean(cos), "min:", np.min(cos))
EOF
```

Record the number in docs/10. Expect it LOW (~0.2–0.5) — that is the
motivating data point, not a failure.

## Phase Q4 — mixed precision: INT8 GEMMs + FP16 WKV

1. From the dumped encoding JSON (phase Q2), identify WKV-subgraph tensors:
   run the repo's slice logic on the ONNX and map to DLC names:
   ```bash
   cd <repo>/1_mlee_quantization && python - <<'EOF'
   import onnx, sys; sys.path.insert(0, ".")
   from mixed_precision_ptq import wkv_sensitive_matmuls
   m = onnx.load("~/qnn/vrwkv_tiny_sim.onnx")
   names = wkv_sensitive_matmuls(m)
   open("/tmp/wkv_matmuls.txt","w").write("\n".join(names))
   print(len(names), "sensitive matmuls")
   EOF
   ```
2. Build the overrides JSON in the schema the converter expects — FIRST
   check `snpe-onnx-to-dlc --help | grep -A15 quantization_overrides` for
   the documented format (QAIRT docs describe a
   `{"activation_encodings": {...}, "param_encodings": {...}}` structure
   where entries look like
   `"tensor": [{"dtype": "float", "bitwidth": 16}]`). Every tensor in the
   WKV chains AND the outputs of the ~72 sensitive MatMuls gets
   float/16; everything else stays default INT8. For tensors whose DLC
   name you can't map from ONNX names, error on the side of float16 —
   extra FP16 costs memory, wrong INT8 costs the recurrence.
3. Convert + quantize:
   ```bash
   snpe-onnx-to-dlc --input_network vrwkv_tiny_sim.onnx \
       -o vrwkv_tiny_base.dlc   # (re-convert only if overrides must be embedded at conversion)
   qairt-quantizer --input_dlc <base.dlc> --input_list ~/qnn/calib_list.txt \
       --output_dlc vrwkv_tiny_int8_mixed.dlc --bias_bitwidth 32 \
       --use_per_row_quantization --target_backend HTP
   ```
4. Evaluate cosine vs FP32 exactly as phase Q3. **Gate: mean cosine ≥ 0.98.**
   If < 0.98: widen the FP16 set using the SQNR ranking
   (`1_mlee_quantization/sqnr_profile.py` logic; `qairt-quantizer` also has
   `--act_quantizer_calibration sqnr`). If FP16 dtype is rejected by the
   converter, fall back to INT16 activations for the WKV dataflow
   (pre-approved). Do NOT silently modify the model; capture exact errors.

## Phase Q5 — HTP context binary (SM8845 / v81 — the critical gate)

```bash
qnn-context-binary-generator \
    --dlc_path vrwkv_tiny_int8_mixed.dlc \
    --backend $QAIRT_SDK_ROOT/lib/x86_64-linux-clang/libQnnHtp.so \
    --backend_extensions_lib_path $QAIRT_SDK_ROOT/lib/x86_64-linux-clang/libQnnHtpNetRunExtensions.so \
    --binary_file vrwkv_mixed_htp.bin --htp_socs sm8845 \
    --output_dir ctx --log_level info 2>&1 | tee htp_compile.log
```

**MANDATORY gate:** `htp_compile.log` must contain `v81` and `sm8845`.
`v68` or `UNKNOWN_SDM` = silent wrong-arch failure (pitfall 4, doc 6).
Also compile the FP32 DLC the same way into `vrwkv_fp32_htp.bin` for an
FP32-device latency comparison point. Capture the DDR-bandwidth summary
lines from the log (WKV memory-boundedness evidence, doc 10 §step 1).
If compilation fails on ScatterND, capture the verbatim error and STOP for
review — do not modify the graph.

## Phase Q6 — device benchmark

```bash
DEVICE_DIR=/data/local/tmp/qnn
adb devices   # must show 3C167P001DX00000 device
adb push ctx/vrwkv_mixed_htp.bin.SM8845.bin $DEVICE_DIR/
adb push deploy/input_*.bin deploy/input_list.txt $DEVICE_DIR/
adb shell "cd $DEVICE_DIR && \
  export LD_LIBRARY_PATH=$DEVICE_DIR && \
  export ADSP_LIBRARY_PATH=\"$DEVICE_DIR;/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp;/dsp\" && \
  ./qnn-net-run --backend libQnnHtp.so \
    --retrieve_context vrwkv_mixed_htp.bin.SM8845.bin \
    --input_list input_list.txt \
    --profiling_level detailed --log_level verbose" 2>&1 | tee device_run.log
```

(If device runtime libs were cleaned, first push from
`$QAIRT_SDK_ROOT/lib/aarch64-android/`: qnn-net-run, libQnnSystem.so,
libQnnHtp.so, libQnnHtpV81Stub.so, libQnnHtpV81Skel.so.)

Gates: run completes with per-inference timing lines; **mean latency
16–25 ms/frame over 50 frames**; pull `Result_0/*.raw` from device
(`adb pull`) and compute cosine vs the host FP32 outputs (phase Q3
method). Record model sizes: mixed DLC vs 28 MB FP32 DLC vs ~136 MB ONNX.

## Phase Q7 — report

Append everything to docs/10-device-results.md: commands, verbatim key log
lines (v81/sm8845 line!), latency mean/p50/p99, cosine values, file sizes,
DDR-bandwidth summary. Then update docs/README.md status. Commit source and
docs only (never model binaries — gitignored by policy) and push to
branch `vibe/vrwkv-onnx-export-fe1cca`.

## Decision tree on failures

- Converter/quantizer flag mismatch → dump `--help`, adapt, record in doc 10.
- Overrides JSON schema rejected → paste verbatim error back for schema fix.
- Cosine < 0.98 → widen FP16 set (SQNR-ranked), re-quantize, re-evaluate.
- FP16 rejected for activations → INT16 WKV fallback (pre-approved).
- HTP compile fails on ScatterND → verbatim error, STOP, review together.
- Device run hangs → check ADSP_LIBRARY_PATH and stub/skel versions (v81!).
