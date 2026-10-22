# 10. QNN Toolchain Results Log (laptop "wheel-of-fortune", QAIRT 2.51)

Running log of the doc 9 / doc 11 laptop phase. Every measured number and
every toolchain surprise goes here verbatim-summarized. All commands were
run on the Ubuntu host in the `qnn` conda env with
`QAIRT_SDK_ROOT=~/qnn/qairt/2.51.0.260929`.

## Step 0 — environment sanity (2026-10-22)

- SDK root set; converter / quantizer / context-binary-generator present.
- Device: OnePlus 15R, serial `3C167P001DX00000`, state `device` (USB debug
  authorized). First attempt showed no devices (daemon cold start); fixed by
  replug + USB-mode check.

## Step 1 — onnxsim (2026-10-22)

`python -m onnxsim vrwkv_tiny.onnx vrwkv_tiny_sim.onnx`

| Metric | Original | Simplified |
|---|---|---|
| Model size | 134.8 MiB | **44.0 MiB** |
| Initializers | 3359 | 1272 |
| Sub | 5904 | 3588 |
| Exp | 3192 | 2424 |
| Identity | 24 | 0 |
| MACs | 1.2G | 1.2G (unchanged — math identical) |
| FLOPs | 2.3G | 2.3G |
| Memory footprint | 101.8 MiB | 43.2 MiB |
| Compute density | 1.16 FLOP/Byte | 1.31 FLOP/Byte |

Key insight: compute density ~1 FLOP/Byte is extremely low — quantitative
confirmation that the WKV recurrence is **memory-bound** (docs 2, 3). This
predicts the HTP DDR-bandwidth summary (phase Q5) will be the number to
watch for latency.

## Step 2 — ONNX → DLC FP32 (2026-10-22)

Command (note: `PYTHONPATH=$QAIRT_SDK_ROOT/lib/python` and
`SNPE_ROOT=$QAIRT_SDK_ROOT` are REQUIRED or the wrapper dies with
`No module named 'qti'`):

```bash
export SNPE_ROOT=$QAIRT_SDK_ROOT
export PYTHONPATH=$SNPE_ROOT/lib/python:$PYTHONPATH
$QAIRT_SDK_ROOT/bin/x86_64-linux-clang/snpe-onnx-to-dlc \
    --input_network vrwkv_tiny_sim.onnx -o vrwkv_tiny_fp32.dlc
```

Result: `INFO_CONVERSION_SUCCESS`, **vrwkv_tiny_fp32.dlc = 28 MB**.
Post-optimization stats from the converter: **Total MACs 143,768,844,
Total Params 5,898,432**. (The SDK's IR optimizer fused the elementwise WKV
chains so its MAC count is the true GEMM cost, far below onnxsim's
elementwise-inclusive 1.2G.)

Warnings observed — all benign:
- `WARNING_OP_VERSION_NOT_SUPPORTED: ScatterND ... expected [11,13,16] got [18]`
  (~216 occurrences — one per block's Q-shift scatter).
- `WARNING_OP_VERSION_NOT_SUPPORTED: Clip ... expected [1,6,11,12] got [13]`
  (12 — one per block).
- `INFO_STATIC_RESHAPE` lines: converter converting dynamic slices to static
  (0,1,14,14) — 24 slices = 12 blocks × 2 Q-shifts, dims check out
  (224/16 = 14).

## Toolchain discoveries (QAIRT 2.51, supersedes doc 9 §3)

1. **`snpe-dlc-info` crashes** (`AttributeError: 'NoneType' ... get_ops` in
   `snpe_dlc_utils.py:1132`). ~~Initially judged "SDK pretty-printer bug,
   not a model problem"~~ — **CORRECTION (Oct 22 PM): this is the same DLC
   deserializer failure as below.** The DLC was never readable by any SDK
   tool.
2. **`snpe-dlc-quantize` wrapper is broken**: bash getopt error at line
   224, then `snpe-dlc-quant: command not found`. Use `snpe-dlc-quant`
   (bin dir on PATH) or `qairt-quantizer`.
3. **`snpe-dlc-quant` has NO `--quantize_overrides` flag.** Overrides in
   2.51 go through the encodings-JSON route (`qairt-quantizer
   --dump_encoding_json`, or embedded at conversion via the converter's
   `--quantization_overrides` knob).
4. **`qairt-quantizer` is the modern entry point**; useful extras:
   `--act_quantizer_calibration` (min-max/sqnr/entropy/mse/percentile),
   `--bias_bitwidth 32`, `--use_per_row_quantization`, `--float_bitwidth`,
   `--target_backend` / `--target_soc_model`.
5. DLC stores weights packed: FP32 DLC is 28 MB vs ~136 MB ONNX+.data.
   Size gate reported against BOTH baselines.
6. **The context-binary-generator's trailing "Cache binary for SM8845
   copied to..." line is misleading** — it prints even when graph compose
   failed and the output dir is empty. Always grep for ERROR lines, not
   success lines.

## Phase Q1 — calibration data (2026-10-22): DONE

## Step 3 — Phase Q1: calibration + benchmark frames (2026-10-22)

```bash
python <repo>/2_qnn_hardware_deployment/generate_raw_tensors.py \
    --onnx vrwkv_tiny_sim.onnx --num 150 --out_dir calib
python <repo>/2_qnn_hardware_deployment/generate_raw_tensors.py \
    --onnx vrwkv_tiny_sim.onnx --num 50 --out_dir deploy
find ~/qnn/calib -name "*.bin" | sort > ~/qnn/calib_list.txt
```

Result: 150 `calib/input_*.bin` + 50 `deploy/input_*.bin`, each exactly
**602112 bytes** (1×3×224×224 float32), size-verified by the script;
`calib_list.txt` = 150 absolute paths (quantizer flavor, no header).

Caveat noted: the script's default `--seed 42` was used for BOTH sets, so
the 50 benchmark frames are identical to the first 50 calibration frames.
Benign for synthetic-gaussian validation, but for the real run calib and
benchmark frames should use different seeds (or real video frames).

Host gotcha: the laptop shell inherits a VSCode-extension
`LD_LIBRARY_PATH` that breaks the system `adb` (`GLIBCXX_3.4.2x not found`).
Workaround: `LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu adb ...`.
Also `snpe-net-run` needs
`LD_LIBRARY_PATH=$SNPE_ROOT/lib/x86_64-linux-clang:$SNPE_ROOT/lib/x86_64-linux-clang/dsp/lib`.

## Step 4 — Phase Q2 BLOCKED: the FP32 DLC cannot be deserialized by ANY SDK reader (2026-10-22)

`qairt-quantizer` (doc 11 Q2 command) fails:

```
ERROR - Encountered Error: Failed to deserialize the network from 'vrwkv_tiny_fp32.dlc'.
  File ".../qti/aisw/converters/common/dlc_quantizer.py", line 473, in __init__
    raise Exception("Failed to deserialize the network from '{}'.".format(input_dlc))
```

`snpe-net-run` fails the same way:

```
error_code=331; error_message=Graph population failed during DeSerialization.
Reader failed to retrieve graph data; error_component=Dnn DeSerialization; line_no=437
```

`qnn-context-binary-generator` (Q5 tool) also fails, and its trailing
"Cache binary for SM8845 copied to ..." line is misleading — the output dir
stays EMPTY:

```
[ ERROR ] Failed to retrieve IR graph: [vrwkv_tiny_fp32_v2]
[ INFO ] Found 1 IR graphs in DLC (raw ptrs)
[ ERROR ] QnnSystemDlc_getIrGraphs failed with code 0
[ ERROR ] ComposeGraphs Failed with error = 1
Graph Compose failure
```

Fresh re-conversion (`vrwkv_tiny_fp32_v2.dlc`, 28,400,080 bytes,
`INFO_CONVERSION_SUCCESS`, identical 143,768,844 MACs / 5,898,432 params)
fails identically — the converter emits a DLC its own readers reject.
Doc 10's earlier note "all other tools read the DLC fine" was WRONG:
`snpe-dlc-info`'s `AttributeError: 'NoneType' object has no attribute
'get_ops'` is the same underlying reader failure.

### Isolation tests (all on host, conda qnn, SDK 2.51)

- `hello/hello.dlc` (hand-built MatMul): deserializes fine (fails later
  only on wrong output-layer name, error 204) — toolchain and env sane.
- Synthetic opset-18 ScatterND+MatMul model: converts AND quantizes fine
  — ScatterND alone is NOT the cause.
- Prefix bisect (backward slice `input` → `layer_norm_k`, 6/2089/4172/
  10421/16670/22919/25002 nodes): stem (6 nodes) OK; everything from one
  block up FAILED-None. Finer bisect inside block 0's Q-shift region
  localized the failure to the Slice→Transpose→ScatterND chain at graph
  nodes 37–39.
- One bisect cut that ENDED on a zero-dim tensor even crashed the
  converter with a native SIGFPE:
  `snpe-onnx-to-dlc: line ... Floating point exception (core dumped)`
  (in `op_adapter.py infer_shape`).

### Root cause (proven)

The onnxsim'd model contains **48 tensors with a zero-sized dimension**
(24 `Slice` ops producing `[1,0,14,14]`, 24 `Transpose` producing
`[0,1,14,14]`) feeding **24 `ScatterND` ops whose `updates` input is
empty — the empty rolls of the Q-shift. Scattering zero updates is a
mathematical no-op, but the SDK's IR serializer writes a record its own
DLC readers cannot repopulate. 192 of the 216 ScatterNDs (non-empty
updates) are unaffected.

Proof by minimal repair (scratch copy, not the deliverable): replacing
only the no-op ScatterNDs with `Identity` (data input passthrough) makes
the DLC readable:

- n040 subgraph (49 nodes): reader FAILED-None → after 1-node rewire: **OK**.
- Full model copy `vrwkv_tiny_sim_clean.onnx` (24 rewires + onnxsim pass to
  drop the dead empty-slice chains; model 44.0 MiB unchanged, MACs/FLOPs
  unchanged): **ORT-verified bit-exact vs original — max abs diff 0.0,
  mean cosine 1.0000001 over 5 frames.** Converts + reader OK (see
  step 5).

No converter flag avoids the bug (`snpe-onnx-to-dlc --help` has no
optimizer/fusion disable; `--keep_disconnected_nodes` etc. don't apply).

### Clean-graph full-model proof (scratch, 2026-10-22)

`vrwkv_tiny_sim_clean.onnx` → `vrwkv_tiny_clean_fp32.dlc`:

```
reEvalMacsParams: Total MACs: 143768844
reEvalMacsParams: Total Params Count: 5898432
INFO_CONVERSION_SUCCESS
CLEAN READER: OK          (IrDlcReader.get_ir_graph() non-None)
```

Note: clean DLC is 52,321,968 bytes vs 28,400,080 for the blocked one
(same MACs/params — the rewire+onnxsim pass changed how weights pack;
the quantized DLC size is the metric that matters, TBD in Q2).

### Status

STOPPED per doc 11 decision tree (ScatterND-branch: verbatim error, stop,
review together — "do not modify the graph"). The validated remediation
(no-op ScatterND → Identity, bit-exact) is ready but requires approval
before Q2–Q7 are run on the cleaned graph.

## Next steps (see docs/11-execution-brief.md)

- APPROVE or reject the no-op-ScatterND elimination (step 4), then:
- Naive full-INT8 quantize FIRST (collapse data point on the QNN toolchain,
  comparable to ORT's 0.26).
- Mixed-precision (INT8 GEMMs + FP16 WKV), cosine ≥ 0.98 gate.
- HTP compile: verify `v81` + `soc sm8845` in the log.
- Device benchmark: 50 frames, detailed profiling, 16–25 ms target.

### Decision (Oct 22 PM, repo-side review): APPROVED — apply the staged graph fix

Removing the 24 no-op ScatterND branches changes no math (scatter of an
empty update set is identity; Q-shift output equals its `data` input when
the roll count is zero). This is a validated no-op removal to route
around a proven SDK bug — not a silent model modification — and is fully
documented here. The minimal-repair proof above (bit-exact vs ORT over 5
frames, cosine 1.0000001) already satisfies fix-gate criterion 1 in
spirit; re-verify on ≥10 diverse inputs for the record.

**Fix gate (mandatory before continuing):**
1. Fixed ONNX vs `vrwkv_tiny_sim.onnx`: cosine ≥ 0.99999 on ≥ 10 diverse
   inputs (onnxruntime).
2. Re-converted DLC readable by ALL readers: `qairt-quantizer`,
   `snpe-net-run` (one host CPU frame), `snpe-dlc-info` (which must now
   work — it doubles as our tensor-name enumerator for the Q4 overrides).
3. Record before/after op counts + file sizes here.

## Next steps

1. Apply fix gate → re-convert FP32 DLC (`vrwkv_tiny_sim_clean.onnx`) →
   verify all readers.
2. Resume doc 11 phases Q2–Q7 unchanged (naive INT8 collapse point →
   mixed-precision cosine ≥ 0.98 → v81/sm8845 HTP compile → device
   benchmark → report). Use the fixed ONNX/DLC as the base everywhere.
3. Regenerate the 50 benchmark frames with a different seed (or real
   frames) before final numbers (Q1 shared-seed caveat).
4. Keep the SDK bug evidence (SIGFPE + zero-extent deserializer failure)
   for the Prof. Vyas report — a legitimate toolchain-maturity finding.
