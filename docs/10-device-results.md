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

---

# Resume run (2026-10-22 PM, post-approval): fix gate + phases Q2–Q6

All commands run on wheel-of-fortune, conda `qnn`, QAIRT 2.51, with
`QAIRT_SDK_ROOT=SNPE_ROOT=QNN_SDK_ROOT=~/qnn/qairt/2.51.0.260929`.
Working artifacts in `~/qnn`. The stale "Next steps" above was executed in
this run.

## Step 5 — Fix gate: PASSED (all three criteria)

**Gate 1 — ORT equivalence, 10 diverse inputs** (script
`~/qnn/gate/fix_gate_cosine.py`: gaussian, uniform, wide/narrow gaussian,
half-normal, U[0,1], constant, structured-halfplane, gradient ramp, mixture;
rng seed 123): `vrwkv_tiny_sim_clean.onnx` vs `vrwkv_tiny_sim.onnx` is
**bit-exact — max abs diff 0.0 on all 10 inputs**; mean cosine 1.00000004,
min 0.99999988 → **PASS** (≥ 0.99999).

**Gate 2 — all readers accept the re-converted DLC.** Fresh conversion of
`vrwkv_tiny_sim_clean.onnx` → `vrwkv_tiny_clean_fp32.dlc`
(`INFO_CONVERSION_SUCCESS`, log `~/qnn/convert_gate.log`):

| Metric | Blocked DLC (step 4) | Clean DLC (this run) |
|---|---|---|
| File size | 28,400,080 B | **52,321,968 B** |
| MACs | 143,768,844 | 143,768,844 (identical) |
| Params | 5,898,432 | 5,898,432 (identical) |
| `qairt-quantizer` | FAIL (deserialize) | **OK** (quantized through Q2) |
| `snpe-net-run` (1 host frame) | error 331 | **OK** → `features.raw` 150,528 B |
| `snpe-dlc-info` | AttributeError crash | **OK**, exit 0 |

Full tensor list saved at `~/qnn/dlc_info_clean.log` (22,761 ops) — used as
the Q4 tensor-name enumerator. Toolchain gotcha discovered: **snpe-net-run's
input_list takes plain ABSOLUTE paths with NO `# tensor` header** (the
qnn-net-run header form gives `error_code=204; One or more specified output
layers don't exist`); relative paths give `Failed to open input file`.

**Gate 3 — op counts / sizes before → after** (ONNX level; the blocked DLC's
internal counts are unreadable by definition):

| Op | `vrwkv_tiny_sim.onnx` | `vrwkv_tiny_sim_clean.onnx` |
|---|---|---|
| Total nodes | 25,004 | **24,932** (−72) |
| ScatterND | 216 | **192** (−24 no-op branches) |
| Slice | 204 | 180 (−24) |
| Transpose | 998 | 974 (−24) |
| all other ops | unchanged | unchanged |

ONNX size 46,101,884 → 46,093,571 B. Post-optimization DLC graph (clean):
22,761 ops — Eltwise_Binary 12,097, Eltwise_Ternary 3,252, Eltwise_Unary
2,400, Gather 2,436, Reshape 674, Transpose 1,023, ElementWiseNeuron 48,
ScatterNd 192, StridedSlice 180, GatherElements 312, FullyConnected 84,
LayerNorm 26, Pad 24, Concat 12, Conv2d 1.

Note on DLC size: the clean FP32 DLC is 52.3 MB vs the blocked one's 28.4 MB
(same MACs/params) — the rewire+onnxsim pass changed how the converter packs
weights. Both baselines are reported below; the quantized DLC/binary sizes
are the gates that matter.

## Step 6 — Phase Q1 amendment: seed-7 benchmark frames (caveat resolved)

`generate_raw_tensors.py --onnx vrwkv_tiny_sim_clean.onnx --num 50 --seed 7
--out_dir deploy7` → 50 × 602,112 B. The seed-42 calib/benchmark overlap no
longer applies: all numbers below use the seed-7 set (`~/qnn/deploy7/`).

## Phase Q2 — naive full-INT8 (the collapse data point, QNN flavor)

The doc-11 command (`--use_per_row_quantization`) quantizes
(21,392,872 B) but the resulting DLC **cannot run on the host CPU runtime**:

```
error_code=202; error_message=Invalid fixed point parameter. Dequantization
of axis-quant tensor is not supported for FullyConnected; error_component=Dl System; line_no=157
```

Per the decision tree, adapted: all quantized DLCs use **per-tensor**
(`--bias_bitwidth 32 --target_backend HTP` without per-row; per-tensor FC
weights are fully HTP-supported). Naive per-tensor DLC:
`~/qnn/q2_naive/vrwkv_tiny_int8_naive_pertensor.dlc`, **20,748,408 B**, and
its dumped encoding JSON (the Q4 name/encoding source).

## Phase Q3 — host cosine, FP32 vs naive INT8 (50 seed-7 frames)

**Mean cosine 0.994256 (min 0.990287, max 0.996443).** The ORT-style collapse
(0.26) does NOT reproduce in the QNN toolchain on host: the QNN quantizer
emits per-tensor asymmetric encodings without QDQ activation round-trips,
and the SNPE CPU runtime executes the quantized DLC with dequantized weights.
Caveat recorded: host-CPU execution of a quantized DLC is not a faithful
INT8 activation simulation — the **HTP device run is the authoritative
accuracy test** (see Q6: blocked). The naive number stands as the
toolchain-comparable collapse measurement.

## Phase Q4 — mixed precision: FP16 blocked by the SDK; INT16 fallback PASSES after widening

WKV slice (repo `wkv_sensitive_matmuls` on the clean ONNX): **72 of 84**
MatMuls sensitive; backward slice → 11,568 chain tensors, **10,752 present
in the DLC** (+96 `_fc`/`.nfc` converter variants) + 72 weights.

### FP16 (dtype float) — blocked in QAIRT 2.51, verbatim evidence

1. Chains+weights+constants float (AIMET 0.6.1 via converter
   `--quantization_overrides`): quantizer fails at finalization —
   `RuntimeError: updateConvertQInfo: Encoding for the tensor full doesn't
   exist. There are no overrides as well as no generated encodings for this
   tensor.` (the `full` [32,1,192] static mask constant is consumed only by
   float-marked eltwise ops → no generated encoding; param overrides are
   provably ignored by the finalizer: an embedded valid INT8 override for
   `full` also fails).
2. Naive-dump full-override file (every tensor encoded, WKV flipped to
   float16): same `full` failure.
3. Partial override, activations only, empty param section: same failure.
4. `snpe-dlc-quant --override_params` (legacy route): same failure.
5. V2 flow (`--use_quantize_v2`, requires `QNN_SDK_ROOT`): on 0.6.1-embedded
   data → `RuntimeError: getRescaledQInfo: Unkown rescaling case. Original:
   u8; Converted: und`; on a v2.0.0-schema file → converter rejects float
   entirely: `ValueError: Unsupported datatype found in overrides: float16`
   (the converter's v2.0.0 dtype table has only uint2..int32 + microscaling).

**Conclusion: an FP16 elementwise WKV chain that consumes static constants
cannot be finalized by this SDK version.** Documented as a toolchain
limitation; no graph was modified.

### INT16 fallback (pre-approved) — first attempt FAILS

WKV chains INT16 (`{"bitwidth": 16, "dtype": "int"}`), GEMMs INT8 →
quantizes OK (24,240,152 B; 16,707 activations end up 16-bit via
propagation, 9,681 8-bit). Host cosine **0.950834 (min 0.900760) — FAIL**,
worse than naive. Per-layer diagnosis via `snpe-net-run --debug` (all 22,761
layer outputs, mixed vs FP32, frame 0): corruption concentrated in WKV
eltwise tensors (e.g. `sub_4420` cosine −0.243686, FP32 mean −0.41 vs mixed
+3.86; `exp_1139` 0.9326; full ranking `~/qnn/gate/sqnr_ranking_mixed.txt`).
Cause: the **3,759 auto-inserted dtype-convert ops at int16↔int8 activation
boundaries**.

### Widening iteration 1 (SQNR-informed): ALL activations INT16 — PASSES

Removing every activation-precision boundary (22,629 activations INT16,
weights INT8) → `~/qnn/q4_widen1/vrwkv_tiny_all_int16.dlc`
(25,491,568 B). Host cosine **mean 0.995137 (min 0.991942, max 0.996863)
→ GATE ≥ 0.98 PASS** (one widening iteration used of two allowed).

### Mask-encoding clip (device-enabling encoding fix, not a model change)

The model's WKV masks use −1e38 sentinels (`torch.full`): 3,192 activations
calibrate to [−1e38, 0] + the `full` constant + 12 `exp_*` tensors spanning
36 orders (max 5.5e34 from `exp(+1e38·k)`). Proof of clip safety: in the
FP32 debug dump those tensors contain ONLY exact −1e38 sentinels (or
−5.5e34 derivatives) and real data in (−1e4, 0] — nothing between, so
clipping the encoding min to −1e4 (and the exp max to 100) alters only
masked sentinels, never data. Overrides pin those encodings
(`~/qnn/all_int16_clip_overrides.json`) → `~/qnn/q4_widen1c/
vrwkv_tiny_all_int16_clip.dlc` (25,517,552 B), zero extreme scales remain.
Host cosine unchanged: **0.995137 (min 0.991942, max 0.996863) — PASS**.

## Phase Q5 — HTP context binary (sm8845): gate PASS for quantized; FP32 FAILS

**Mandatory gate lines (verbatim, clip-model compile):**
```
os_linux.cc:253:Setting libnative architecture to v85 (requested arch is v81)
cacheGenerationCommand platform option: ... htp_socs=sm8845 ...
Cache binary for SM8845 copied to ctx_clip/vrwkv_clip_htp.bin.SM8845
```

| DLC | Binary | Compile errors |
|---|---|---|
| naive INT8 (per-tensor) | 24,514,560 B | **4,080×** `q_elementwise.h:1198::ERROR:scale too large for requant` |
| mixed INT16-WKV | 34,762,752 B | **4,129×** same |
| mixed INT16 + mask clip | **59,625,472 B** | **0** (clean) |
| FP32 (comparison point) | — | **FAILED, exit 15, empty dir** |

The requant errors are model-intrinsic (identical in naive INT8): the −1e38
mask constants produce fixed-point requant scales ~1e37 that the HTP
elementwise engine cannot represent. The compiler still emits a binary —
and per pitfall 6 the "copied" line proves nothing: those binaries CRASH the
cDSP at runtime (Q6). The mask-encoding clip removes every requant error.

**FP32 compile failure (verbatim):**
```
[ ERROR ] graph_prepare.cc:211::ERROR:could not create op: q::ScatterNd.tcm
[ ERROR ] graph_prepare.cc:213::ERROR:Op creation failure, op id=0xb986b0000003b (q::ScatterNd.tcm) total_inputs=4
[ ERROR ] graph_prepare.cc:199:  Input 0: id=[0x39] op=[Const] ...
```
No DDR-bandwidth summary line was emitted by the generator for any model.

## Phase Q6 — BLOCKED: ScatterNd does not execute on the HTP v81 skel

Every quantized vrwkv binary fails identically on device (OnePlus 15R,
deploy dir /data/local/tmp/qnn, v81 stub/skel confirmed working via hello):

```
Executing Graphs
Graph Execution failure
Context Free failure
```

For the requant-broken binaries the cDSP crashes (logcat):
```
CDSP0:[R]: ############################### Process on cDSP0 CRASHED!!!!!!! ###
Process "/frpc/f0574ca0 qnn-net-run" crashed in thread ... libQnnHtpV81Skel.so
... because Application called qurt_exit()
```
For the clean-compile clip binary (no crash, silent failure):
```
Error 0x27: remote_handle64_invoke failed for handle ..., interface libQnnHtpV81Skel.so method 3 on domain 100000
```

**Isolation (same device, same libs, same input-list format):**

| Model | ScatterNd ops | Device result |
|---|---|---|
| hello (MatMul) | 0 | **runs** (verified again this run) |
| ctrl18 FP32 control (synthetic) | 0 | **runs** |
| scat18 INT8 (synthetic ScatterNd+MatMul) | 1 | **Graph Execution failure** |
| vrwkv naive / mixed / clip | 192 | **Graph Execution failure** |
| vrwkv FP32 | 192 | compile fails (`ScatterNd.tcm`, above) |

Root cause: **the 192 non-empty Q-shift ScatterNd ops do not execute on the
HTP v81 runtime** (compile emits them, skel aborts at execute). Latency gate
(16–25 ms/frame) UNMEASURABLE. Device cosines unobtainable.

**STOP per doc 11's decision tree (ScatterND branch): verbatim errors above;
no graph modification applied without review.** Candidate remediations for
the review: (a) rewrite the Q-shift rolls as static Gather/Slice+Concat
(graph change → needs the same bit-exact + all-readers gate as the approved
ScatterND fix); (b) check a newer QAIRT for HTP ScatterNd support;
(c) QairtGpu/cDSP-float comparison route (would not meet the NPU latency
contract).

## Model inventory (sizes)

| Artifact | Size | vs FP32 DLC (52,321,968 B) |
|---|---|---|
| clean FP32 DLC | 52,321,968 B | — |
| naive INT8 DLC | 20,748,408 B | −60.4% |
| mixed INT16 (all-act, gate-passing) DLC | 25,491,568 B | −51.3% |
| naive INT8 HTP binary | 24,514,560 B | −53.1% |
| mixed INT16+clip HTP binary | 59,625,472 B | +13.9% (int16 act buffers) |
| ONNX sim / sim_clean | 46,101,884 / 46,093,571 B | — |
| original ONNX + .data | ~141.7 MB | −82% to the naive DLC |

---

# Review decision (Oct 22 night, repo-side): option (a) APPROVED — static Q-shift rewrite, plus (b) as a parallel check

## Reasoning

- **(a) is the right engineering move.** The Q-shift roll is a *static
  permutation*: for a fixed shift s over the 196-patch axis, the output is
  `x[:, perm_s, :]` with `perm_s` a constant index tensor computable once.
  ScatterNd is only one possible implementation of a permutation — and it
  is now PROVEN un-executable on the HTP v81 runtime (synthetic 1-op
  isolation). A **Gather with constant indices** (or Slice+Concat) computes
  the identical permutation with ops the HTP demonstrably runs (2,436
  Gather ops already compile clean in our DLC). This is the same class of
  fix as the approved no-op-ScatterND removal: math-preserving graph
  surgery to route around a proven toolchain limitation, gated on
  bit-exactness.
- **(b) check a newer QAIRT** is worth 15 minutes in parallel (release
  notes / HTP OpDef supplement for ScatterNd support) but must not block
  (a): SDK upgrades risk re-breaking the working parts, and the rewrite is
  needed anyway if ScatterNd remains unsupported in the field SDK.
- **(c) QairtGpu is rejected** for the deliverable — it cannot meet the
  NPU latency contract; at most a fallback comparison row in the report.

## Remediation spec — Q-shift static rewrite

For each of the 192 remaining ScatterNd ops (the non-empty rolls of the
Q-shift, 16 per block × 12 blocks):
1. Identify the roll: `ScatterNd(data, indices_const, updates)` where the
   permutation is static. Compute the equivalent as **Gather(data_axis,
   const_index_tensor)** on the rolled axis (single op, constant indices
   initializer). If Gather-with-constant-indices hits any converter/HTP
   friction, fall back to **Slice+Concat** (two static slices
   concatenated in swapped order) — both are primitive HTP ops.
2. Perform the rewrite at the ONNX level with a script (pattern-match the
   Slice→ScatterNd chains in `vrwkv_tiny_sim_clean.onnx`), then onnxsim.
3. Emit `vrwkv_tiny_static.onnx`.

**Rewrite gate (all mandatory, same rigor as the approved fix):**
1. `vrwkv_tiny_static.onnx` vs `vrwkv_tiny_sim_clean.onnx`: bit-exact
   (max abs diff 0.0 or cosine ≥ 0.99999) on the same 10-input gate
   script (`~/qnn/gate/fix_gate_cosine.py`).
2. ScatterNd count in the rewritten ONNX = **0**. Op counts recorded.
3. Convert → DLC: all readers OK (`qairt-quantizer`, `snpe-net-run`,
   `snpe-dlc-info`).
4. **FP32 HTP compile must now succeed** (the ScatterNd.tcm failure is
   expected to disappear) — v81/sm8845 gate lines, zero requant errors.

## Post-rewrite execution (finishes the deliverable)

1. Regenerate the encoding dump from the NEW DLC; rebuild the overrides
   (tensor names change with the rewrite): all-INT16 activations + INT8
   weights + the mask-encoding clip (−1e4 / exp-clip, re-verified on the
   new dump).
2. Re-run the accuracy ladder on host (naive INT8, mixed INT16) —
   confirm ≥ 0.98 holds on the rewritten graph.
3. HTP compile all three variants (FP32 / naive INT8 / mixed+clip):
   v81/sm8845 lines, zero compile errors, record binary sizes.
4. **Q6 device run** (the real gates): hello-style success, then 50
   seed-7 frames, `--profiling_level detailed`. **Latency gate 16–25
   ms/frame**; pull device outputs → device cosine vs host FP32.
5. **Q7 report**: Pareto frontier (FP32 / naive INT8 / mixed), latency
   table mean/p50/p99, size table, the ORT-vs-QNN collapse comparison
   (0.26 vs 0.9943 host — the ORT collapse was QDQ-round-trip-specific,
   a major finding for the report), toolchain findings (zero-dim
   deserializer bug, ScatterNd-on-HTP gap, FP16 finalizer limitation,
   −1e38 requant scales), all in doc 10 + README + report for Prof. Vyas.

## Standing notes for the final report

- The all-INT16+clip HTP binary (59.6 MB) is LARGER than the FP32 DLC
  (52.3 MB) — int16 activation buffers dominate; report it honestly and
  note the size metric that meets the ~75% goal is the quantized DLC
  (20.7–25.5 MB) vs FP32 DLC / vs ONNX+.data. If the binary size matters
  for the product, a future iteration can narrow INT16 to the WKV chains
  once FP16 support lands in a newer SDK.
- Host-CPU quantized-DLC cosine is NOT authoritative INT8 behavior; the
  device run is. All host numbers get re-validated on-device.

---

# Static-rewrite run (2026-10-23) + waiver decision on gate (d)

## Rewrite executed (option a, per prior decision)

Each of the 192 ScatterNDs (verified: all reduction='none', contiguous
constant indices) became `Concat(data[0:s], updates, data[e:L])` — the
approved per-element Slice+Concat fallback (for these contiguous-block
overwrites, a single Gather would need the same two slices plus a
permutation Gather — strictly more ops). Script:
`1_mlee_quantization/rewrite_static_qshift.py`.

| Op | sim_clean | static |
|---|---|---|
| total nodes | 24,932 | 25,124 |
| ScatterND | 192 | **0** |
| Slice | 180 | 372 |
| Concat | 12 | 204 |
| Transpose | 974 | 974 |

ONNX 46,093,571 → 46,049,376 B.

## Rewrite gate results

- **(a) PASS** — bit-exact vs sim_clean on the 10-input gate script
  (seed 123): max abs diff 0.0, min cosine 0.99999988.
- **(b) PASS** — ScatterND = 0.
- **(c) PASS** — DLC 52,404,104 B (MACs/params identical);
  qairt-quantizer OK (naive INT8 20,891,504 B + fresh encoding dump at
  `~/qnn/static/`), snpe-net-run OK, snpe-dlc-info exit 0.
- **(d) PARTIAL — WAIVED by review (see below).** ScatterNd.tcm error
  **GONE** (zero ScatterNd lines in the FP32 compile log), but the FP32
  float-TCM compile now fails one op later:

```
[ ERROR ] tcm_migration.cc:2207::ERROR:no properties registered for q::QNN_GatherElements
[ ERROR ] graph_prepare.cc:211::ERROR:could not create op: q::QNN_GatherElements
...
[ ERROR ] Finalize Graph for Idx = 0 failed with error = 1002
```

## Waiver decision (Oct 23, repo review)

**Criterion (d) is WAIVED for the FP32 comparison compile.** Its purpose
was to verify the ScatterNd removal unblocked compilation — verified
(ScatterNd error absent). The blocker is now `QNN_GatherElements` (312
pre-existing ops, untouched by the rewrite; the old compile died at
ScatterNd before reaching them). Critically, **all three quantized HTP
compiles in Q5 succeeded with these exact 312 GatherElements present** —
the failure is specific to the FP32 float-TCM path. The FP32 binary is a
comparison point, not the deliverable.

**Caveat carried forward:** Q5 taught us compile-success ≠
runtime-success (ScatterNd compiled clean, then failed on device). If the
**Q6 device run** fails and the evidence implicates GatherElements at
runtime, that becomes a SECOND rewrite review: GatherElements with static
indices is rewritable as Gather (same math-preserving surgery class,
same bit-exact gate). Do not pre-emptively rewrite it.

**Resume at step 3 of the post-rewrite plan** (doc 10 §Review decision):
re-quantize from the static encoding dump (all-INT16 activations + INT8
weights + mask clip, re-verified on the new dump) → accuracy ladder
(≥ 0.98) → HTP compiles of the quantized variants (v81/sm8845 lines,
zero requant errors) → **Q6 device run** (the authoritative test for both
ScatterNd-free execution AND GatherElements runtime behavior) → Q7
report.

---

# Post-rewrite completion run (2026-10-22 PM, post-waiver): steps 1–3 PASS; Q6 device run FAILS on the ScatterNd-free graph → second rewrite review

All commands on wheel-of-fortune, conda `qnn`, QAIRT 2.51, working dir
`~/qnn/static/` (artifacts), model `vrwkv_tiny_static.onnx`. Gate (d) waiver
per §Waiver decision applied — FP32 HTP compile skipped.

## Step 1 — re-quantize from the static dump (all-INT16 act + INT8-style weights + mask clip)

Encoding dump regenerated by the gate-(c) naive quantization
(`vrwkv_tiny_static_int8_naive_encoding.json`: 22,821 activations,
version 0.6.1). Clip rule re-derived and re-verified on the NEW dump
(identical counts to the pre-rewrite dump): min < −1e30 → pin
{16, int, −1e4, 0} (3,180 tensors); max > 1e30 → pin {16, int, 0, 100}
(12 `exp_*`); all other activations {16, int}; param `full` pinned
{16, int, −1e4, 0}. Overrides: `~/qnn/static/static_all_int16_clip_overrides.json`.

Two-stage proven route: converter embeds, quantizer calibrates:

```bash
snpe-onnx-to-dlc --input_network vrwkv_tiny_static.onnx \
    --quantization_overrides static_all_int16_clip_overrides.json \
    -o static/vrwkv_tiny_static_fp32_ovr.dlc          # INFO_CONVERSION_SUCCESS; NOTE: zero ScatterND op-version warnings now (was 192)
qairt-quantizer --input_dlc vrwkv_tiny_static_fp32_ovr.dlc \
    --input_list ~/qnn/calib_list.txt \
    --output_dlc vrwkv_tiny_static_all_int16_clip.dlc \
    --bias_bitwidth 32 --target_backend HTP --dump_encoding_json
```

Clip verification on the resulting dump
(`vrwkv_tiny_static_all_int16_clip_encoding.json`): **all 22,823
activations 16-bit; 3,180 min-clips + 12 exp-clips applied; ZERO extreme
scales (min < −1e30 or max > 1e30) remain in activations AND params**;
`full` = 16-bit [−1e4, 0]. Param bitwidth histogram {16: 976, 32: 27,
8: 113} — identical to the pre-rewrite gate-passing clip DLC (the 16-bit
params are the `detach_*` constants, 8-bit the `layers.*` weights).

## Step 2 — host accuracy ladder, 50 seed-7 frames (gate ≥ 0.98): PASS

snpe-net-run host CPU, `~/qnn/deploy7/`, FP32 vs quantized
(`output/Result_N/features.raw`, 37,632 floats each):

| Variant | Mean cosine | Min | Max | Gate |
|---|---|---|---|---|
| naive INT8 (per-tensor) | **0.994256** | 0.990287 | 0.996443 | PASS |
| mixed INT16 + clip | **0.995138** | 0.991942 | 0.996863 | PASS |

Both identical to the pre-rewrite numbers (0.994256 / 0.995137) — expected:
the rewrite is bit-exact at FP32, so calibration sees identical tensors.

## Step 3 — HTP compile of the quantized variants (v81/sm8845 gate): PASS

Mandatory gate lines present verbatim in BOTH compile logs:

```
os_linux.cc:253:Setting libnative architecture to v85 (requested arch is v81)
Cache binary for SM8845 copied to ctx_int8_naive/vrwkv_static_int8_naive_htp.bin.SM8845
Cache binary for SM8845 copied to ctx_all_int16_clip/vrwkv_static_all_int16_clip_htp.bin.SM8845
```

| DLC | Binary | Requant errors |
|---|---|---|
| naive INT8 | 22,691,840 B | 4,080× `q_elementwise.h::ERROR:scale too large for requant` (model-intrinsic −1e38 masks, same count as pre-rewrite) + 1 benign `unexpected GraphHtpSettings option 66` |
| mixed INT16 + clip | **56,635,392 B** | **0 requant errors** (only the benign GraphHtpSettings line) |

## Step 4 — Q6 device run on the ScatterNd-free graph: FAILED (err 1003)

Phone connected: `adb devices` → `3C167P001DX00000  device`. Pushed both
static binaries (56,635,392 / 22,691,840 B) to `/data/local/tmp/qnn/`; the
50 seed-7 frames were already on-device and verified (50 × 602,112 B,
md5 spot-check vs `~/qnn/deploy7/`). Input list
`static_list.txt` = `# input` + 50 relative paths.

Hello smoke test PASSED first (same libs, same session):
`Executing Graphs` → `Finished Executing Graphs`.

Deliverable run (mixed+clip binary):

```bash
cd /data/local/tmp/qnn && export LD_LIBRARY_PATH=/data/local/tmp/qnn && \
export ADSP_LIBRARY_PATH="/data/local/tmp/qnn;/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp;/dsp" && \
./qnn-net-run --backend libQnnHtp.so \
  --retrieve_context vrwkv_static_all_int16_clip_htp.bin.SM8845.bin \
  --input_list static_list.txt \
  --profiling_level detailed --perf_profile high_performance --log_level verbose
```

**Verbatim failure (app log, `~/qnn/static/device_run_clip.log`):**

```
Creating context from binary file: vrwkv_static_all_int16_clip_htp.bin.SM8845
Executing Graphs
Graph Execution failure
Context Free failure
```

**Verbatim failure (logcat, the execute call):**

```
QnnDsp <V> transport execute dmahandles [status = -2147482611]
QnnDsp <E> DspTransport call failed, error 0x00000010
QnnDsp <E> skelExecute call failed with err 1003
QnnDsp <V> Graph vrwkv_tiny_static_fp32_ovr execution finished with result 1003
QnnDsp <V> SSR not encountered
QnnDsp <E> Graph vrwkv_tiny_static_fp32_ovr failed in execution with err 1003
qnn-net-run: Error 0x27: remote_handle64_invoke failed for handle 0xb40000791a12cc00, interface libQnnHtpV81Skel.so method 4 on domain 100000 (sc 0x4040300)
qnn-net-run: Error 0x27: remote_handle64_invoke failed for handle 0xb40000791a12cc00, interface libQnnHtpV81Skel.so method 3 on domain 100000 (sc 0x3000100)
QnnDsp <E> Skel side context cleanup failed with error 1007
```

Failure at the FIRST execute (frame 0); no `Result_0` produced; profiling
log only contains binary-load timing. **No cDSP process crash** (unlike
the requant-broken binaries in Q6: `qurt_exit()` / `Process on cDSP0
CRASHED`); this is the same *silent* failure class as the old
ScatterNd-era clip binary (Error 0x27 + err 1003).

### Signature analysis — does it implicate GatherElements?

- The runtime error names NO op (QNN runtime gives no op-level
  diagnostics), so runtime implication is by elimination, not direct
  evidence.
- ScatterNd is provably absent from this graph (0 in the ONNX, 0 in the
  compile logs) — yet the failure signature is *identical in class* to
  the old ScatterNd-era failure. ScatterNd was therefore not the only
  un-executable op.
- The toolchain's own compile evidence flags exactly one op as
  un-creatable on this HTP path: `q::QNN_GatherElements` (312 ops,
  pre-existing — the old FP32 compile died at ScatterNd before reaching
  them). `GatherElements` compiled silently into all quantized binaries
  but has NEVER been runtime-validated on the v81 skel; hello and
  ctrl18 (which contain neither ScatterNd nor GatherElements) run.
- Secondary suspect for the review: `q::Select.exe` (the converter's
  rendering of the 3,324 `Where` ops) — it drew the same
  `tcm_migration.cc:2207 WARNING:no properties registered` line as
  GatherElements in BOTH eras' FP32 compiles (and was tiled
  successfully there), so the warnings alone do not discriminate; but
  unlike GatherElements it never escalated to a hard op-creation error.

**Conclusion: strong circumstantial case that GatherElements does not
execute on the HTP v81 skel (same silent-error class, ScatterNd
eliminated, only remaining hard-flagged op), but no op-level proof.
Latency gate (16–25 ms) UNMEASURABLE; device cosines unobtainable.**

The naive static binary was NOT device-run: it carries the identical
4,080 model-intrinsic requant errors whose Q6 signature was a cDSP
crash; no new information was expected.

## STOP — second rewrite review required (per the §Waiver caveat)

Per the waiver decision's carried caveat, a runtime GatherElements
implication triggers the second rewrite review. Candidate (same
math-preserving surgery class, same bit-exact + all-readers gate):
GatherElements with static indices is rewritable as Gather (or
Slice/Concat); the review should also decide whether the 3,324 Where /
`q::Select.exe` ops are in scope. No graph modification applied
without review.

## Inventory additions (static artifacts)

| Artifact | Size |
|---|---|
| `vrwkv_tiny_static.onnx` | 46,049,376 B |
| static FP32 DLC | 52,404,104 B |
| static naive INT8 DLC | 20,891,504 B |
| static mixed INT16+clip DLC | 25,660,696 B |
| static naive INT8 HTP binary | 22,691,840 B |
| static mixed+clip HTP binary | 56,635,392 B |

---

# Second rewrite review decision (Oct 23, repo review): isolate on-device FIRST, then rewrite only the proven offender

## Decision

**Do NOT rewrite GatherElements speculatively.** The runtime error (skelExecute
err 1003) names no op; the implication is by elimination only. Before any
graph surgery on the 312 GatherElements (or the 3,252 Where ops), run the
cheap, decisive on-device synthetic isolation that proved the ScatterNd
diagnosis:

## Isolation protocol (mandatory, ~15 min, before any rewrite)

1. **synthetic GatherElements model**: 1 GatherElements op (static indices,
   same shapes/rank as the model's usage, e.g. [1,196,192] with an indices
   constant) + 1 MatMul, converted → quantized INT8 per-tensor → HTP
   compiled → device run. If it fails with the same signature →
   GatherElements is the offender; if it runs → exonerated.
2. **synthetic Where model**: ~3,300 Where ops chained (or a smaller chain
   if the skel fails differently) + MatMul, same pipeline. Tests the
   q::Select.exe warning class at runtime.
3. **synthetic combined model** only if needed for interaction effects.
4. Optionally also: a 1-op **Gather**-heavy synthetic (2,400 Gathers) — the
   static rewrite added Slice/Concat; those are also worth one smoke test
   if (1) and (2) both run clean, since the rewritten graph differs from
   the pre-rewrite graph in exactly {Slice+Concat added, ScatterNd removed}.

Controls: hello and ctrl18 must still run (stack sanity). Deploy format and
env per doc 11 Q6 (input_list with `# tensor` header for qnn-net-run, raw
602,112 B inputs, ADSP_LIBRARY_PATH set).

## Then, per outcome

- **GatherElements implicated** → APPROVED in advance: rewrite
  GatherElements→Gather (static indices make them Gather-equivalent;
  same math-preserving class, same bit-exact + all-readers gate as the
  ScatterND rewrite). Gate (d) FP32 compile is WAIVED (prior decision).
- **Where implicated** → new review required (Where is 3,252 ops and
  semantically load-bearing in the WKV masks; rewrite options are less
  trivial — e.g. arithmetic mask elimination). Do NOT touch without
  review.
- **Both run clean** → the failure is an interaction or a different op
  class entirely; capture profiling logs, escalate to review with the
  isolation matrix.
- Whatever runs: record the full matrix in doc 10.

## Cost rules unchanged

20-minute block per synthetic → STOP with verbatim error. One synthetic
pipeline (convert→quantize→compile→push→run) is well under that budget.

---

# On-device synthetic isolation (Oct 22 night, per the second-review decision): op-class conclusions OVERTURNED — the discriminator is QUANTIZATION, not op class

Synthetics built by `1_mlee_quantization/synthetic_isolation.py`
(artifacts `~/qnn/iso/`), each through the FULL pipeline: snpe-onnx-to-dlc
→ qairt-quantizer (naive INT8 per-tensor, `--bias_bitwidth 32
--target_backend HTP`, 8 gaussian calib frames) → qnn-context-binary-
generator (v81/sm8845 gate lines verified in every compile log) → push →
qnn-net-run (OnePlus 15R, serial 3C167P001DX00000, deploy dir
/data/local/tmp/qnn, `# tensor` input lists, ADSP_LIBRARY_PATH set).
Model-faithful shapes: ge18's GatherElements copies the model's WKV
usage exactly (data [1,32,7,192], static int64 indices [1,32,1,192]
axis=2 → [1,32,1,192]); wh18/wh18b use the model's Where pattern
(static bool cond, dynamic X, zeros false-branch).

## Isolation matrix

| Model | Ops | Dtype | Device result |
|---|---|---|---|
| hello (control) | MatMul | FP32 | **RUNS** (same session, same batch) |
| ctrl18 (Q6 control) | MatMul | FP32 | RUNS |
| **mul18-FP32** | 100 Mul + MatMul | FP32 | **RUNS** — `Finished Executing Graphs`, Result_0 produced |
| **mul18-INT8** | 100 Mul + MatMul | INT8 | **FAILS** — `Graph Execution failure` |
| ge18 | GatherElements + Reshape + MatMul | INT8 | **FAILS** — silent: `skelExecute call failed with err 1003`, `Graph ge18 failed in execution with err 1003` |
| wh18 | 100 Where + MatMul | INT8 | **FAILS** — cDSP crash (`Process on cDSP0 CRASHED ... qurt_exit()`) + err 1003 |
| wh18b (non-degenerate) | 100 Where + MatMul | INT8 | **FAILS** — same crash + err 1003 |
| scat18 (Q6) | ScatterND + MatMul | INT8 | FAILS |
| vrwkv static (mixed+clip) | full model | INT16/INT8 | FAILS — silent err 1003 |

wh18's first build degenerated to all-zero activations after 2 ops
(complementary cond patterns × zeros); wh18b fixed that (verified
non-zero end-to-end in ORT) and STILL fails — the zero-range-encoding
artifact hypothesis is excluded.

## The confound: no quantized binary has EVER executed on this device

The mul18 differential is decisive: the SAME graph (100 chained elementwise
ops + MatMul, tiny [1,16] tensors) RUNS as FP32 and FAILS as INT8. Across
the whole project, every model that has ever executed on-device is FP32
(hello, ctrl18, mul18-FP32 — MatMul AND elementwise chains); every
INT8/INT16-quantized model fails, regardless of op content:

- The Q6 conclusion "ScatterNd does not execute on the HTP v81 skel" was
  drawn from scat18-INT8 vs ctrl18-FP32 — a comparison confounded by
  dtype. It is now UNSUPPORTED.
- The GatherElements implication (ge18) and the Where implication
  (wh18/wh18b) are equally confounded: a pure Mul chain fails the same
  way when quantized.
- The static-rewrite (ScatterND removal) is still valid work — it fixed
  the real FP32 DLC deserialize bug and unblocked the toolchain — but it
  did not and could not fix the device failure: the failure follows the
  quantized dtype, not the op classes.

Both compile cleanly (v81/sm8845 lines, zero requant errors for the clip
class), so this is a RUNTIME failure of quantized context binaries on
this stack. Mixed runtime signatures (silent err 1003 for ge18/real-clip
vs cDSP qurt_exit crash for wh18/wh18b) suggest the skel aborts at
different points while loading/executing quantized graphs.

## STOP per the decision tree (escalate to review)

Per the instruction matrix: Where failed → STOP; and the control failing
means neither op class can be honestly implicated. No rewrite was
performed (GatherElements→Gather was pre-approved but its premise —
that GatherElements is the offender — is now disproven as an op-class
claim). Candidate directions for the review (NOT executed):

1. Deploy-stack audit for the quantized path: hello/ctrl18/mul18-FP32
   all ran with the same pushed libs (qnn-net-run, libQnnSystem,
   libQnnHtp, libQnnHtpV81Stub/Skel), so the FP32 path works; quantized
   graphs may need an additional runtime component, a different backend
   flag, or a newer skel for weight-format handling.
2. A quantized hello-scale minimal model (MatMul-only, INT8) would
   isolate "quantized execution broken at any size" vs "quantized +
   elementwise".
3. FP32 real-model route: with GatherElements→Gather (pre-approved
   rewrite) the FP32 HTP compile should succeed (the only FP32 blocker
   was GatherElements), and mul18-FP32 proves elementwise chains
   execute at FP32 — an FP32 device latency datapoint may be reachable
   even while the quantized path is under repair.
4. The older QAIRT-release-notes check (dropped earlier for budget)
   now has a concrete question to answer: HTP quantized-DLC runtime
   requirements in 2.51.

---

# Third review decision (Oct 23, repo review): the blocker is QUANTIZED-GRAPH EXECUTION, not any op class

## What the isolation proved

The mul18 differential control is decisive: the SAME graph (100 Mul +
MatMul) RUNS as FP32 and FAILS as INT8 on this device/skel. Across the
entire project, every model that has ever executed on the device is FP32;
every quantized model has failed, regardless of op content.

**Retraction:** the doc-10 §Q6 conclusion "ScatterNd does not execute on
the HTP v81 skel" was dtype-confounded (scat18-INT8 vs ctrl18-FP32) and
is UNSUPPORTED. Likewise the GatherElements/Where implications from the
post-rewrite Q6 failure. The static Q-shift rewrite remains valid and
necessary (it fixed the proven zero-dim deserializer bug) — but no op
class has been shown to be a device blocker.

## Approved plan (two parallel tracks)

### Track 1 — FP32 real-model device run (near-term win, APPROVED)

The FP32 runtime path is proven working (mul18-FP32 ran a 100-op elementwise
chain — exactly the WKV regime). The only thing between us and a full
FP32 vrwkv device run is the FP32 compile's `QNN_GatherElements` failure.
**The pre-approved GatherElements→Gather rewrite is now executed under
Track 1** (purpose changed — no longer "fix quantized execution" but
"unblock the FP32 compile"), with the same gate: bit-exact 10-input script,
all readers, then **FP32 HTP compile must SUCCEED** (this time it is the
gate — the whole point), then FP32 device run of the real model:
50 seed-7 frames, detailed profiling, latency + device cosine. This
delivers the FP32 row of the benchmark table and validates the ENTIRE graph
(including all 3,252 Where + 2,436 Gather + rewritten Slice/Concat chains)
on real silicon.

### Track 2 — why quantized graphs fail at runtime (investigative, bounded)

Leading hypothesis (check FIRST, cheap): the bypassed `snpe-dlc-quantize`
wrapper contained an "Use Offline Prepare" branch invoking
**`snpe-dlc-graph-prepare`** for HTP (`enable_htp`). We bypassed the
wrapper (it was broken) and never ran graph-prepare on the quantized
DLCs. HTP offline preparation may be REQUIRED for quantized graphs before
context-binary generation. Test: run `snpe-dlc-graph-prepare --help`,
then prepare the naive-INT8 DLC, re-compile, device-run the smallest
quantized cell first (matq18: 1 MatMul, INT8) — if graph-prepare fixes
matq18, redo the real quantized compiles through the same route.

Secondary checks if graph-prepare is not it:
- quantized-MatMul-only synthetic (matq18) both with and without prepare
  — narrows whether even a single INT8 GEMM fails;
- device runtime lib set (v81 stub/skel versions, any additional quantized-
  runtime .so required by 2.51);
- newer QAIRT release notes for quantized-HTP-v81 requirements (this was
  previously dropped for budget; now it has a concrete subject — 15 min).

### Gates unchanged

v81/sm8845 lines in every compile; latency gate 16–25 ms applies to the
quantized deliverable (the FP32 run is a comparison row and a fallback
deliverable-if-necessary); cosine ≥ 0.98 for quantized vs FP32.

## Cost rules

20-minute block → STOP with verbatim error. Track 1 first (deterministic,
pre-approved), Track 2 second (investigative — STOP at the first
graph-prepare result either way if budget is tight; a clean failure report
of matq18-with-prepare is a valid stopping point).

---

# Two-track run (Oct 22 night, per the third review decision): Track 1 rewrite bit-exact but FP32 compile hits a THIRD blocker (Where/Select.exe, review-gated); Track 2 graph-prepare hypothesis DISPROVEN — a 1-op INT8 MatMul fails on device

Artifacts: `~/qnn/static_v2/` (Track 1), `~/qnn/iso/` (probes + matq18).
Rewrite script: `1_mlee_quantization/rewrite_gatherelements_to_gather.py`
(formulation 2). All compiles carry the mandatory
`os_linux.cc:253:Setting libnative architecture to v85 (requested arch is
v81)` + `Cache binary for SM8845 copied ...` lines.

## Track 1 — GatherElements rewrite: bit-exact gate PASS; FP32-compile gate FAILS on q::Select.exe

**Formulation 1 (flat 1-D Gather)** — GatherElements → Reshape(data,[-1]) +
Gather(flat, flat_idx const [6144], axis=0) + Reshape. Bit-exact, but the
FP32 compile fails at op creation. Probe synthetics (gp1/gp3/gp5/gp6,
`~/qnn/iso/gp*.onnx`) isolated the rule: **float-mode q::Gather accepts
ONLY scalar (rank-0) indices** — 1-D index tensors of 6144, 192 and even 4
elements all fail with the same error, while the model's 2,304 scalar-index
Gathers pass:

```
graph_prepare.cc:211::ERROR:could not create op: q::Gather
graph_prepare.cc:213::ERROR:Op creation failure, op id=... (q::Gather) total_inputs=4
```

**Formulation 2 (per family, all 312 GatherElements have constant
indices):**
- Family A (168 ops, axis=2, idx values ∈ {0} or {0,v}): all-zero →
  `Slice(data, 0:1, axis=2)`; two-valued → `Where(idx!=0 mask,
  Slice(data, v:v+1), Slice(data, 0:1))`.
- Family B (144 ops, axis=1, idx verified CONSTANT along the last axis →
  pure row selection): `Reshape(P[32,196] one-hot 0/1 const @
  Reshape(data, [196,192]), [1,32,192])` — exact for finite data, MatMul
  is the proven HTP class.

**Gate results:**
- Bit-exact: PASS — 10-input gate (`~/qnn/gate/v2_gate_cosine.py`,
  A=`vrwkv_tiny_static.onnx`, B=`vrwkv_tiny_static_v2.onnx`): **max abs
  diff 0.0 on all 10 inputs**, mean cosine 1.00000004, min 0.99999988.
  (The raw pre-onnxsim model passes identically; an early Slice
  starts-bug was caught by this gate and fixed.)
- Readers: PASS — DLC 52,472,000 B (`INFO_CONVERSION_SUCCESS`; only the
  12 benign Clip warnings, zero ScatterND/GatherElements warnings);
  snpe-net-run OK; snpe-dlc-info exit 0 (params 5,898,432 identical; MACs
  143M → 318M — the 144 one-hot MatMuls add ~175M exact-copy MACs);
  qairt-quantizer OK.
- **FP32 HTP compile: FAIL — new blocker.** After GatherElements is
  eliminated, the compile now aborts at the FIRST Where op:

```
tcm_migration.cc:2207::ERROR:no properties registered for q::Select.exe
graph_prepare.cc:211::ERROR:could not create op: q::Select.exe
graph_prepare.cc:213::ERROR:Op creation failure, op id=0x5c18600000138 (q::Select.exe) total_inputs=3
  <E> "node_gather_where" generated: could not create op
  <E> Finalize Graph for Idx = 0 failed with error = 1002   (exit 15, empty ctx dir)
```

**Conclusion:** the HTP FLOAT-mode op set is far smaller than the
quantized-mode set. `q::Select.exe` (Where) has no float properties — and
the model contains 3,324 ORIGINAL Where ops (WKV masks), which would block
the FP32 compile regardless of the GatherElements rewrite. The FP32 device
row is unreachable without a Where rewrite — the op class the review
explicitly placed behind a new review ("Where implicated → do NOT touch
without review"). **Track 1 STOPPED at the gate; no Where rewrite
performed.** Recorded for that review: every Where in this model has a
STATIC bool cond (verified: `Where(cond_init, X_dyn, zeros_init)`), so an
exact arithmetic rewrite `maskf*X + (1-maskf)*Y` is mechanical (~10k
nodes, exact for finite values modulo ±0), and family A could drop its
Wheres the same way. Op counts static → v2: GatherElements 312 → 0,
MatMul 84 → 228, Where 3,324 → 3,468, Slice 372 → 684, Reshape 86 → 374;
ONNX 46,049,376 → 45,609,898 B.

## Track 2 — snpe-dlc-graph-prepare: runs fine, does NOT fix quantized execution; matq18 (1 INT8 MatMul) still fails

```bash
snpe-dlc-graph-prepare --input_dlc matq18_int8.dlc --htp_socs sm8845 \
    --output_dlc matq18_int8_prepared.dlc
# [INFO]   SM8845 :  Success        (prepared DLC 67,772 B, offline cache embedded)
```

matq18 = ONE MatMul ([1,16]→[1,8]), INT8 per-tensor, 8 gaussian calib
frames. Both variants compile clean (49,152 B binaries, v85/v81 +
`Cache binary for SM8845 copied` lines, 1 benign GraphHtpSettings error
each). Device (OnePlus 15R, same deploy/env as all runs):

| Cell | Device result |
|---|---|
| matq18 INT8 (unprepared) | **FAIL** — `Graph Execution failure / Context Free failure` |
| matq18 INT8 (graph-prepared) | **FAIL** — same; logcat: `Process on cDSP0 CRASHED ... libQnnHtpV81Skel.so ... qurt_exit()`, `skelExecute call failed with err 1003`, `Graph matq18 failed in execution with err 1003` |

**Even a single INT8 MatMul fails at runtime.** The quantized execution
path is broken at the most basic level on this stack — independent of op
content (Mul/Where/GatherElements/MatMul), graph size (1 op to 25k ops),
offline cache, and requant cleanliness.

**15-min release-notes check (per instruction):** QAIRT 2.51
release notes contain NO documented runtime requirement for quantized
HTP v81 execution (no missing-library or config note). The
`htp_backend.html` library-layout guidance (stub/prepare/skel colocation;
"one copy of each library") is satisfied by the deploy dir, and
**deploy-stack provenance verified by md5**: device skel ==
`lib/hexagon-v81/unsigned/libQnnHtpV81Skel.so` (2.51), qnn-net-run ==
`bin/aarch64-android`, libQnnHtp/System/V81Stub/HtpPrepare ==
`lib/aarch64-android` — all MATCH. No further documented remediation
exists in this SDK version.

## STOP — both tracks at their decision-tree endpoints; escalated for review

Per the decision tree: Track 1 → Where implicated → new review required
(no rewrite performed). Track 2 → matq18 fails after prepare → release
notes checked → STOP. Candidate directions (NOT executed):

1. **Where→arithmetic rewrite** (review-gated): unblocks the FP32
   compile → FP32 device row. All 3,324 model Wheres have static bool
   conds → mechanical exact rewrite.
2. **Quantized path**: with even a 1-op INT8 repro failing on a
   provenance-verified 2.51 stack, next candidates are the signed-sk
   variant (`lib-safe/hexagon-v81/unsigned/`), qnn-net-run with an HTP
   backend-extensions JSON config (documented route for perf/runtime
   options), or a newer QAIRT SDK.
3. **Minimal reproducible case for Qualcomm support**: the matq18 pair
   (1-MatMul INT8 context binary, clean compile, skelExecute err 1003 /
   cDSP qurt_exit on SM8845) is a self-contained bug report.

## Inventory additions

| Artifact | Size |
|---|---|
| `vrwkv_tiny_static_v2.onnx` (GatherElements-free, bit-exact) | 45,609,898 B |
| v2 FP32 DLC (readable by all readers; HTP-compile blocked by Where) | 52,472,000 B |
| matq18_int8.dlc / _prepared.dlc | 9,600 / 67,772 B |
| matq18 INT8 HTP binaries (both variants) | 49,152 B each |

---

# Fourth review decision (Oct 23, repo review): test the SNPE on-device HTP runtime; Where rewrite conditionally approved

## Analysis

Track 2 disproved the graph-prepare hypothesis AND narrowed the quantized
failure to its floor: one INT8 MatMul crashes the cDSP on an md5-verified
QAIRT 2.51 deploy stack. With graph content, graph size, op class, offline
cache, and requant cleanliness all excluded, the remaining suspects are
the RUNTIME PATH itself:

1. **The QNN context-binary route may be broken for quantized HTP v81
   graphs in 2.51** (skel bug or skel-vs-cDSP-firmware mismatch — the
   FP32 path works on the same skel, so it is specifically the quantized
   execution path).
2. The DLC→context conversion may be the wrong route for quantized
   models in this SDK.

There is a decisive, cheap differential: **SNPE's on-device runtime**
(`snpe-net-run` aarch64-android + SNPE's HTP backend libs) consumes the
same quantized DLCs through a DIFFERENT runtime stack. If SNPE-HTP runs
matq18-INT8 where QNN's qnn-net-run crashes it, the fault is in the QNN
context route and the SNPE route is our deliverable path. If SNPE-HTP also
crashes, the fault is in the shared skel/firmware layer, and we package
the matq18 pair as a minimal Qualcomm support repro.

## Approved next steps (ordered)

### Track 2c — SNPE on-device HTP route (PRIMARY, cheap, decisive)

1. Locate SNPE aarch64-android artifacts in the SDK:
   `$QAIRT_SDK_ROOT/bin/aarch64-android/snpe-net-run` and
   `$QAIRT_SDK_ROOT/lib/aarch64-android/` (SNPE HTP backend:
   libSnpeHtp.so (or libsnpe-htp*.so), plus htp/v81 stub+skel
   subdirectories). Check `ls` first and record what exists.
2. Push them to /data/local/tmp/qnn (separate subdir, e.g. snpe/).
3. Run **matq18-INT8** first (the minimal repro DLC): if SNPE-HTP
   executes it, immediately run the REAL mixed+clip quantized DLC
   (~/qnn/static/, 50 seed-7 frames, SNPE's raw input_list format —
   absolute paths, no header, as used on host). Record latency + outputs.
4. Also run the FP32 real-model DLC via SNPE-HTP as a bonus comparison
   row (independent of the Where/FP32-compile blocker!).

### Track 1b — Where→arithmetic rewrite (SECONDARY, approved but only after 2c)

Every Where has a STATIC bool cond, so `Where(c,x,y) = mask*x + (1-mask)*y`
with a constant float mask is bit-exact for x,y finite (caveat: check the
sentinel tensors — –1e38 * 0.0 arithmetic is fine; but verify no NaN/Inf
inputs to masked branches on the 10-input gate). This unblocks the FP32
compile → FP32 device latency row. **Approved**, but run it ONLY if Track
2c resolves the quantized path first (the deliverable outranks the
comparison row) or if 2c fails and budget remains.

### Package the repro (free, regardless)

matq18 (1 INT8 MatMul) unprepared + prepared DLCs, the exact compile/
push/run commands, and the verbatim skel crash: a ready-to-post minimal
repro for Qualcomm's AI Engine support forum. Do not post without team
review; just assemble the files list in doc 10.

## Gates unchanged

v81/sm8845 (or SNPE's equivalent arch report) in every compile; quantized
deliverable latency 16–25 ms/frame; device cosine ≥ 0.98 vs host FP32.

## Cost rules unchanged

20-minute block → STOP with verbatim error. Track 2c step 3 is the
highest-value cell of the entire remaining plan — protect budget for it.

---

# Track 2c — SNPE on-device HTP route (Oct 22 night, fourth review decision): BREAKTHROUGH — real-model NPU execution working for FP32 AND quantized; the INT8 collapse is CONFIRMED on silicon; latency ~0.5 s/frame (gate miss, cause identified)

## SNPE stack located and deployed

`$QAIRT_SDK_ROOT/bin/aarch64-android/snpe-net-run`,
`lib/aarch64-android/{libSNPE.so, libSnpeHtpV81Stub.so,
libSnpeHtpPrepare.so}`, and
`lib/hexagon-v81/unsigned/{libSnpeHtpV81Skel.so, libsnpehtpv81.cat}`
pushed to `/data/local/tmp/qnn/snpe/`. Run pattern:

```bash
cd /data/local/tmp/qnn/snpe && \
export LD_LIBRARY_PATH=/data/local/tmp/qnn/snpe && \
export ADSP_LIBRARY_PATH="/data/local/tmp/qnn/snpe;/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp;/dsp" && \
./snpe-net-run --container <model>.dlc --use_dsp --input_list <list>   # SNPE list: absolute paths, no header
```

## Step 1 — matq18-INT8 (the 1-MatMul repro): RUNS AND CORRECT

`Successfully executed graph matq18`; output cosine vs ORT FP32
**0.99998**. **The QNN context-binary route (qnn-net-run +
--retrieve_context) was the broken piece for quantized graphs; SNPE's
DSP runtime executes the SAME quantized DLC correctly on the same
device, skel family, and cDSP.**

## Step 2 — the REAL quantized model on the NPU: executes 50/50; the collapse is REAL

50 seed-7 frames, both quantized DLCs, `--use_dsp`:

| DLC | Device result | Device cosine vs host FP32 |
|---|---|---|
| naive INT8 (per-tensor) | 50/50 executed | **0.282585 (min 0.1898)** — COLLAPSED |
| mixed INT16+clip | 50/50 executed | **0.316385 (min 0.2404)** — COLLAPSED |

Control: mul18-INT8 (100-op elementwise chain) on device = cosine
**0.99998** vs ORT FP32 → the SNPE quantized path is faithful on
shallow chains; the real-model collapse is **genuine depth/recurrence
numerics, not a runtime artifact**.

**This is the project's core thesis confirmed on real silicon:**
uniform INT8 PTQ collapses the RWKV recurrent state on the NPU
(0.283 ≈ the ORT collapse class of 0.26). The earlier host-CPU cosines
of 0.994/0.995 are confirmed artifacts of dequantized-float execution
(doc 10 Q3's caveat, now proven): host quantized-DLC numbers do NOT
predict NPU behavior.

**Mixed-INT16 caveat:** `--use_dsp` is the `dsp_fixed8_tf` flavor
("8bit fixed point Tensorflow style"). The INT16-activation model
collapses almost identically to naive INT8 (0.316 vs 0.283) —
consistent with the runtime squashing 16-bit encodings to 8-bit. On
THIS route the INT16-mixed result is INCONCLUSIVE for the
mixed-precision thesis; a 16-bit-capable runtime flavor (or the fixed
QNN route) is needed to test INT16 on the NPU.

## Step 3 — FP32 real model on the NPU: RUNS AND ACCURATE (no Where rewrite needed)

`vrwkv_tiny_static_fp32.dlc` via SNPE `--use_dsp`: 50/50 executed,
device cosine vs host FP32 **0.999993 (min 0.999981)**. The ENTIRE
graph — all 3,324 Where, 2,472 Gather, the rewritten Slice/Concat
chains, LayerNorms — executes correctly on the Hexagon NPU at float.
**Track 1b (Where→arithmetic rewrite) is MOOT**: its purpose was to
unblock the QNN FP32 compile for the FP32 device row, and the SNPE
route delivers that row with zero graph surgery. Not executed.

## Latency (50 frames, SNPE AVG_TOTAL_INFERENCE_TIME; default perf profile)

| Variant | mean | p50 | p99 |
|---|---|---|---|
| naive INT8 | **476.9 ms** | 477.1 ms | 494.9 ms |
| mixed INT16+clip | **526.9 ms** | 527.0 ms | 533.9 ms |
| FP32 | **521.0 ms** | 519.5 ms | 539.2 ms |

Wall-clock: clip 66.1 s, naive 63.9 s for 50 frames (incl. DLC load +
per-frame file I/O). **Latency gate 16–25 ms: MISSED by ~20×.**
Cause identified from the diag per-layer data: NO layer exceeds 0.1%
of runtime — the 23,007 tiny layers average ~7.7k diag units (~21 µs)
each; the graph is per-op launch/overhead-bound, exactly the predicted
cost of unrolling the WKV into ~25k primitive ops. Quantization does
not help latency here (INT8 477 vs FP32 521 ms — only 9%): the
bottleneck is op count, not arithmetic. The path to the 16–25 ms gate
is op fusion (SNPE converter fusion passes / a fused WKV custom op),
not precision.

## Status of the deliverable gates (measured on silicon, finally)

| Gate | Result |
|---|---|
| Real-model NPU execution | **ACHIEVED** (SNPE-HTP route; FP32 + both quantized variants) |
| Device cosine ≥ 0.98 vs FP32 | **FAIL for both quantized variants** (0.283 / 0.316) — the collapse is real; FP32 row = 0.999993 |
| Latency 16–25 ms/frame | **MISS** (~0.5 s/frame; cause = per-op overhead of the unrolled graph) |
| ~75% memory reduction | quantized DLC 20.9 MB / 25.7 MB vs FP32 DLC 52.4 MB = −60% / −51% (unchanged) |

## STOP — review requested on the two open fronts

1. **Accuracy:** the on-silicon INT8 collapse (0.283) now matches the
   ORT prediction. The mixed-INT16 mitigation could NOT be evaluated on
   the NPU (8-bit runtime flavor). Options: find a 16-bit-capable
   SNPE/QNN runtime flavor, or fix the QNN context route (the matq18
   repro package stands), or re-scope the accuracy target (the FP32 NPU
   row at 0.999993 is deployable as-is if the product can live with
   52 MB FP32 + 521 ms/frame).
2. **Latency:** ~20× over budget, cause proven to be op-count overhead.
   Next candidates: SNPE converter fusion options (--onnx... fusion
   flags / HTA?), a fused WKV op (the SDK's word_rnn example), or
   accepting the un-optimized academic-phase number and documenting the
   fusion roadmap for Semester 2.

---

# Fifth review decision (Oct 23, repo review): what Track 2c proved, and the two remaining fronts

## State of the deliverable (measured on silicon, SNPE-HTP route)

| Gate | Status | Evidence |
|---|---|---|
| Execution on NPU | **ACHIEVED** | matq18/mul18-INT8 correct (0.99998); FP32 real model correct (0.999993); 50-frame runs complete |
| Cosine ≥ 0.98 (quantized) | **OPEN** | naive INT8 0.283 — genuine on-silicon collapse (mul18 control rules out runtime artifact); mixed INT16 0.316 **INVALID** — the `--use_dsp` flavor is 8-bit (`dsp_fixed8_tf`) and squashed INT16 encodings |
| Latency 16–25 ms | **MISSED ~20×, cause proven** | 477–527 ms; per-layer diag: 23,007 ops at ~21 µs floor, no layer >0.1% — the unrolled graph is per-op overhead-bound; precision buys only 9% |
| Memory | **Largely achieved** | quantized DLCs −60%/−51% vs FP32 DLC (final table in Q7) |

## Interpretation (for the report — this is the thesis payoff)

1. **The RWKV INT8 collapse is REAL on silicon** (0.283, matching ORT's 0.26).
   Host-CPU quantized-DLC cosines (0.994) were dequantized-float artifacts.
   The project's central claim is now NPU-validated.
2. **The mixed-precision mitigation is UNTESTED, not disproven.** The 0.316
   is an artifact of the 8-bit runtime flavor. The accuracy question is now:
   does a 16-bit-capable HTP runtime flavor execute the INT16 model
   faithfully?
3. **Latency is an op-count problem, not a precision problem.** 23k ops
   × 21 µs dispatch floor dominates. Fusion is the only path to 16–25 ms.

## Approved next steps

### Front A — 16-bit-capable runtime flavor (accuracy cell, PRIMARY)

1. Enumerate SNPE HTP runtime flavors: `snpe-net-run --help` platform_options
   / use_dsp values; check for fp16/16-bit fixed flavors in 2.51 (look for
   `unsignedPD`, `fp16`, or `use_qaic`-style options and the SDK's
   "HTP precision" docs). Record what exists.
2. If a 16-bit flavor exists: run the mixed INT16+clip DLC, 50 seed-7
   frames, device cosine vs host FP32. **This is the last accuracy cell.**
3. If NO 16-bit flavor exists in 2.51: mixed precision on HTP is
   SDK-blocked; record as toolchain limitation (with the FP16 finalizer
   evidence from Q4) — the accuracy story for the report becomes:
   collapse confirmed (0.283), mitigation requires FP16/INT16 HTP support
   pending in a newer SDK (concrete, evidence-backed).

### Front B — fusion/latency (big lever, secondary, bounded)

1. Check `snpe-dlc-graph-prepare` / converter fusion options and the
   SDK's HTP fusion documentation for elementwise-chain fusion.
2. The candidate big lever: a FUSED WKV op (custom op package, the route
   doc 9 originally deferred) or a chunked-fewer-ops re-export of the
   Bi-WKV (fewer, larger ops). This is Semester-2-scale work — for now,
   BUDGET-BOXED: document the plan + measure any cheap fusion flags on
   the FP32 model only. Do not start a custom-op build this semester.

### Standing items

- matq18 Qualcomm repro package (assembled, unposted).
- Q7 report: assemble the full results table (doc 10 now has every
  measured number; Pareto plot = FP32 / naive INT8 / mixed rows).

---

# Sixth decision (Oct 23, repo review): Tier-1 WKV graph reformulation — the cumsum export

## Motivation

The latency diagnosis (23,007 ops × ~21 µs dispatch floor) makes op COUNT the
only lever that matters. The current Bi-WKV export unrolls the sequential
scan per timestep (~10 small elementwise ops × 196 steps × 2 directions ×
12 blocks). But the WKV recurrence is structurally a **weighted prefix
sum** and admits a closed-form vectorized formulation with ~100× fewer ops.

## The math

Forward WKV state (per channel, decay w fixed after training):

  a_t = Σ_{i≤t} w^(t-i) · k_i        b_t = Σ_{i≤t} w^(t-i) · (k_i v_i)

Both are exponentially-weighted prefix sums. Scale trick:

  b_t = w^t · Σ_{i≤t} (k_i v_i) / w^i = w^t · cumsum( (k_i v_i) · w^(-i) )

Same for a_t with k_i · w^(-i). So per block+direction the entire scan
becomes: two elementwise scales, two CumSum ops, one elementwise
re-scale, one divide (b_t/a_t), plus the existing per-timestep outputs.
~10 vectorized ops per (block, direction) instead of ~2,000 → total graph
in the low hundreds of ops.

## Stability caveats (MUST be handled, in order)

1. w^(-i) grows as i→196 — if w < 1 the scale factor spans up to
   w^(-196) ≈ e^196·|↽w| → inf risk. Mitigation: **chunked cumsum**
   (compute the scan in chunks of ~16–32 steps, re-normalizing the
   accumulator at each chunk boundary) — the standard RWKV trick; keeps
   dynamic range bounded. Chunk size is a tunable; start with 16.
2. The model's −1e38 mask sentinels interact with the scales — re-check
   the mask clip rule on the new encoding dump.
3. Float32 cumsum over 196 steps is associativity-different from the
   sequential scan → NOT bit-exact. Gate: torch-reference cosine ≥ 0.999
   vs the current model on the 10-input gate script, max abs diff
   recorded.

## Toolchain prerequisites (10-minute checks FIRST, cheap)

- Synthetic ONNX with 1 CumSum (+MatMul) → convert → DLC readers →
  SNPE-HTP device run. If CumSum doesn't survive the converter/HTP,
  STOP and report (fallback: Tier-2 semi-fused vectorized export).
- If the converter lowers CumSum into something huge, check the DLC op
  census before proceeding.

## Execution plan

1. CumSum synthetic toolchain check (above).
2. Rewrite `bi_wkv_torch.py` forward as the chunked-cumsum formulation
   (new file `bi_wkv_cumsum.py`; keep the original for reference).
3. Torch-level gate vs the current model: 10-input script, cosine
   ≥ 0.999 (expect ~1e-6 float noise; record max abs diff).
4. Re-export via export_onnx.py with the new kernel → vrwkv_tiny_cumsum.onnx
   → onnxsim → op census (expect hundreds of ops, not 23k).
5. Convert → all readers → FP32 SNPE-HTP device run FIRST (accuracy
   cosine + latency — this alone may hit the latency gate).
6. Quantize (all-INT16 + mask clip, re-verified) → device run → the
   accuracy cell (with whatever runtime flavor Front A found).
7. Record the full comparison table: ops, latency, cosine, size —
   current vs cumsum, FP32 and quantized.

## Gates

- Toolchain: CumSum survives to HTP execution (synthetic).
- Math: torch cosine ≥ 0.999 vs current model.
- Device FP32: cosine ≥ 0.99 vs host FP32; latency target: as low as
  measurable — success is < 50 ms, stretch is the original 16–25 ms.
- Device quantized: cosine ≥ 0.98 (with a 16-bit flavor if available).

## Cost rules

CumSum synthetic check + torch rewrite are the budget-critical cells;
STOP with verbatim errors on any toolchain rejection. Do NOT attempt
Tier-3 (custom op package) — that is Semester-2 work.

---

# Seventh decision (Oct 23, repo review): the combined program — accuracy AND latency to product-acceptable

## Objective

Current on-silicon state (naive INT8: 0.283 cosine, 477 ms) is unacceptable
for the product. Target end state: **≤ 50 ms/frame (stretch 16–25) at
cosine ≥ 0.98, −60% memory**. The two numbers have independent, proven
causes and therefore independent, composable fixes:

- Accuracy cause: INT8 encodings squeeze the recurrent state (collapse,
  proven). Fix: precision + honest calibration.
- Latency cause: 23,007 ops × 21 µs dispatch floor (proven by per-layer
  profiling). Fix: op count. Precision is NOT a latency lever (9%).

## Front C (NEW) — real-frame calibration data

Current encodings were calibrated on GAUSSIAN NOISE (rng seed 42/7). Real
image frames give the quantizer honest activation ranges — typically
tighter encodings, direct accuracy recovery, and required for the report's
credibility regardless.

1. Source 150–200 frames: ImageNet-1k validation images (same domain as
   the pretrained vrwkv_t_in1k weights; academically sourced) OR frames
   from real face video (product-relevant; note provenance in doc 10).
   Decide by availability; record the choice + license.
2. Preprocess EXACTLY as export_onnx.py did (resize 224, center-crop,
   normalize) → .npy (1,3,224,224) float32 → generate_raw_tensors.py
   --real_frames → calib bins + list.
3. Keep a held-out 50-frame real benchmark set (distinct from calib!).

## The combined program (execution order)

1. **Front A** — enumerate SNPE-HTP runtime flavors (fp16/16-bit fixed)
   in QAIRT 2.51 (~15 min). If a 16-bit flavor exists: run the CURRENT
   mixed INT16+clip DLC on device, 50 seed-7 frames → the accuracy cell
   NOW, before any rewrite (baseline with real meaning). If none:
   record SDK-blocked; accuracy then rides on Front C calibration alone.
2. **Front C** — build the real-frame calibration + held-out benchmark
   sets (~30–60 min including sourcing).
3. **Tier-1 gate** — CumSum synthetic toolchain check (~10 min). FAIL →
   STOP, report (Tier-2 is a separate review).
4. **Tier-1** — chunked-cumsum Bi-WKV rewrite (`bi_wkv_cumsum.py`),
   torch gate ≥ 0.999 vs current model on the 10-input script (~2–3 h).
5. Re-export → onnxsim → op census (expect hundreds, not 23k) → convert
   → all readers → **FP32 device run** (real benchmark frames): cosine
   ≥ 0.99 + latency. Success < 50 ms; stretch 16–25. High-performance
   power profile on ALL device runs from here on.
6. Quantize the CUMSUM graph with REAL-frame calibration (all-INT16 +
   mask clip, re-verified on the new encoding dump) → device run on the
   best flavor from Front A → accuracy gate ≥ 0.98 + latency + size.
7. If accuracy < 0.98 after all composable fixes: SQNR-guided per-tensor
   widening (one iteration, `sqnr_profile.py` ranking) — bounded to one
   iteration before review.
8. **Final table** (doc 10): FP32/naive/mixed × current/cumsum graphs —
   ops, latency mean/p50/p99, cosine (noise + real frames), sizes.
   README status; deck numbers updated from THIS table only.

## Why this composes

cumsum: latency −~10× and structurally less error compounding;
real-frame calibration: honest encodings (accuracy up); 16-bit flavor:
WKV headroom (accuracy up); HTP high-performance profile: extra
latency headroom. No lever trades accuracy against latency.

## Cost rules

Steps 1–3 are the budget-critical checks (≈ 1 hour combined) — run them
FIRST; any failure there redirects cheaply. Steps 4–6 are the main
build. STOP with verbatim errors on any 20-minute block. Tier-3 custom
op remains Semester-2 scope. No new graph surgery beyond the specified
rewrites without review.

---

# Combined program run (Oct 23, per the seventh decision): Front A + Front C + Tier-1 cumsum — ALL GATES PASS, collapse defeated on silicon

Working dirs: `~/qnn/cumsum_gate/` (synthetic), `~/qnn/real_calib/` + `~/qnn/real_bench/`
(Front C), `~/qnn/cumsum_ptq/` (quantized DLCs), device `/data/local/tmp/qnn/cumsum/`.
All device runs: SNPE `--use_dsp --perf_profile high_performance` (per the cost rule).
Source changes: `1_mlee_quantization/bi_wkv_cumsum.py` (new), `export_onnx.py`
(`--wkv cumsum`), `rewrite_static_qshift.py` (no-op-ScatterND handling + argv paths),
`1_mlee_quantization/synthetic_cumsum_gate.py` (new),
`2_qnn_hardware_deployment/build_real_frames.py` (new, Front C).

## Step 1 / Front A — SNPE-HTP runtime flavor enumeration: NO 16-bit flavor, SDK-blocked

- `snpe-net-run --help` (host AND device binary, identical): the ONLY DSP flavor is
  `--use_dsp` = `dsp_fixed8_tf` ("Data & Math: 8bit fixed point Tensorflow style").
  `--platform_options` accepts only `HtaDLBC:ON/OFF`, `unsignedPD:ON/OFF` — no
  precision knobs. fp16 math exists only on Adreno (`--use_gpu_fp16` / `gpu_mode=float16`).
- `snpe-dlc-quant --help`: `--act_bitwidth 16` exists but states "8w/16a is only
  supported by the HTA currently" (HTA ≠ HTP; not on 8 Gen 5).
  `docs/SNPE/general/quantized_models.html`: 16a "supported from SD865/765 onwards on
  certain runtimes and currently not enable for all ops"; with float I/O "16-bit integer
  inference" still applies internally ("less efficient quantization applied internally").
  `--userbuffer_tfN 16` is an I/O buffer format, not a runtime flavor.
- HTP backend opdef supplement: `QNN_DATATYPE_UFIXED_POINT_16` configs exist for 114/130
  ops (the hardware CAN do 16-bit fixed) — but SNPE 2.51 exposes no runtime flavor that
  selects it.
- The mixed INT16+clip DLC has already been measured on the only available flavor
  (Track 2c: 0.316 on 50 seed-7 frames). No new flavor exists to try → mixed-precision
  via a 16-bit SNPE flavor is **SDK-blocked in 2.51**; accuracy rides on Front C (which
  is what then worked).

## Step 2 / Front C — real-frame calibration + held-out benchmark: DONE

- **Source**: HF dataset `benjamin-paine/imagenet-1k-256x256`, split `validation`
  (a 256x256 repack of the official ImageNet-1k val set; ungated; **license: ImageNet
  Terms of Access, non-commercial research use** — same domain as the vrwkv_t_in1k
  weights). Fetched via the HF datasets-server rows API (~30 KB/image, no bulk
  download). Provenance per frame in `manifest.json` (row offset, label, md5).
- **Sampling** (val is class-sorted, 50/class): calibration = 200 frames at stride 250
  (181 distinct classes); held-out benchmark = 50 frames at offset 125 stride 1000
  (48 classes; offsets disjoint from the calibration set — never multiples of 250).
- **Preprocessing = exactly the mmcls test_pipeline of the pretrained config**
  (`imagenet_bs64_swin_224.py`): Resize(short edge 256, bicubic) → CenterCrop(224) →
  Normalize(RGB mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375]) →
  float32 CHW (1,3,224,224). (256x256 source makes the resize a no-op.)
- Artifacts: `~/qnn/real_calib/` (200 x 602,112 B .bin + .npy + lists + manifest),
  `~/qnn/real_bench/` (50, held out), NHWC copies `~/qnn/real_calib_nhwc/`,
  `~/qnn/real_bench_nhwc/` (see the I/O-layout note below — required for the cumsum DLC).

## Step 3 / Tier-1 gate — CumSum synthetic toolchain check: PASS

`cs18` (X[1,196,64] → CumSum(axis=1) → MatMul → Y[1,196,8], opset 17/ir 8):
- Converts to the native DLC op `CumulativeSum` (runtimes A D G C = DSP OK);
  `snpe-dlc-info` + `qairt-dlc-info` both deserialize it.
- **Converter finding**: the converter TRANSPOSES CumSum graphs — the DLC input is
  [1,64,196] (= ONNX input transpose(0,2,1)), CumulativeSum axis=2, and the output
  Y.raw is [1,8,196] = golden.transpose(0,2,1). Feeding ONNX-layout input produces
  silent garbage (cos 0.15). Always check DLC input dims before device runs.
- Device (OnePlus 15R, SNPE --use_dsp): FP32 DLC cosine **0.999993** vs ORT golden;
  naive INT8 DLC cosine **0.991262**. GATE PASS.

## Step 4 / Tier-1 — chunked-cumsum Bi-WKV rewrite: PASS at every level

### The exact math (extracted empirically, then verified)

Impulse-response extraction on `bi_wkv_forward` (v = e_g probes, linearity in v,
plus v=ones → y == 1 identically) proves the kernel computes:

    y_p = [ S(p) + e^{u+k_p} v_p ] / [ S_den(p) + e^{u+k_p} + 1e-6 ]
    S(p) = sum_{g!=p} e^{k_g - w*(|p-g|-1)} * v_g

a bidirectional decayed attention with **gap decay (|p-g| - 1)** — adjacent tokens carry
no decay. (The sixth decision's one-directional sketch was directionally right but the
"-1" and the bidirectional split only fell out of the extraction. Trust but verify.)

### Implementation (`bi_wkv_cumsum.py`, v8)

Scale trick, split at chunk boundaries (CH=16, 12 full + 1 partial chunk of 4):

    R_p = e^{-w(p-1)} * sum_{g<p} e^{k_g + w g} v_g     (reverse prefix)
    F_p = e^{+w(p+1)} * sum_{g>p} e^{k_g - w g} v_g     (forward suffix)

- per-chunk max renormalization m_c = max_j(k ± w j): within-chunk operands in (0,1],
  chunk sums <= 16*|v|max;
- cross-chunk state as a weighted cumsum over per-chunk totals renormalized by the
  per-channel anchor O_all = max_c(m_c ± 16 w c) (measured spread 4.02 on real frames);
- per-position anchors O_R/O_F and the final normalizer no = max(O_R, O_F, u+k_p)
  (the CUDA kernel's max-stabilization, chunk-granularity analog);
- **numerator and denominator FUSED along the channel axis** (vcat = [v | 1], 2C wide):
  every op applies identically to both, halving the op count (48 CumSums total).
- fp16-safety audited by construction (every materialized tensor <= ~6e3 << 65504).

### The HTP fp16 discovery (root cause of two failed device attempts)

The SNPE DSP runtime executes float32 DLCs with **fp16 math** (QNN HTP docs: "float32
math is not supported by QNN HTP"), and **the device's fp16 exp(-inf) returns e^-1 =
0.3679 instead of 0** — verified by `snpe-net-run --debug` per-layer dumps compared
name-by-name against ORT intermediates. The v6 rewrite padded k with the model's -1e38
sentinel; -1e38 → -inf in fp16; exp(-inf) = 0.368 silently poisoned every DENOMINATOR
sum (v_pad = 0 keeps numerators clean) → a systematic, reverse-side-distance-dependent
output shrink (device cos 0.9964/0.974 worst-case; host-CPU DLC exact; correctly-rounded
fp16 simulation exact — only the real device showed it). The old unrolled graph never
exp's its sentinels — which is why it was immune.

**Fix**: pad with a finite sentinel `PAD_VALUE = -30` (exp(-30 - m) underflows to EXACT
0 in fp16, ~1e-13 in fp32). The old "mask clip" rule is thereby obsolete for this graph.

### Gates

- Torch self-test (vs `bi_wkv_forward`, realistic + extreme ranges): worst cosine
  **0.99997** (realistic case 1.000001).
- ORT gate, 10 diverse inputs (`~/qnn/gate/cumsum_gate_cosine.py`, current static model
  vs cumsum model): min cosine **0.99999988**, max abs diff 7.4e-3. TIER1_GATE PASS.
- Graph: 2,288 ONNX nodes vs 23,007 (10.1x fewer); ~2,559 DLC layers.

## Step 5 — FP32 device run (50 REAL benchmark frames): ACCURACY PASS

| Metric | Value |
|---|---|
| Device cosine vs host FP32 | **mean 0.999995, min 0.999980, max 0.999998** — GATE PASS (>= 0.99) |
| Latency (SNPEDiag TOTAL_INFERENCE_TIME) | **mean 64.5 ms, p50 65.4, p99 88.3** (min 38.9, max 105.3) |
| Wall-clock, 50 frames incl. DLC load | 6.7 s (old graph: 66 s) |
| FP32 DLC size | 26.0 MB |

- 8.1x faster than the old graph's FP32 row (521 ms). Still per-op-overhead-bound:
  ~2.5k ops x ~21 us dispatch floor ~ 54 ms; the residual bulk is the q-shift's
  410 Transposes + 492 Slices. The < 50 ms "success" bar is a near-miss (p50 65);
  the 16-25 ms stretch needs the fusion work explicitly deferred to Semester 2.
- **I/O layout note**: this DLC's input is read by snpe-net-run as RAW NHWC
  [1,224,224,3] bytes (unlike the old model's DLC, which carried the NCHW logical
  layout and transformed internally). Device input files must be written HWC-ordered
  (`~/qnn/real_bench_nhwc/`); outputs are ONNX-layout [1,192,14,14] directly.

## Step 6 — Quantized cumsum graph, REAL-frame calibration: ACCURACY GATE PASS

Two-stage proven route (converter embeds, quantizer calibrates), calibration on the
200 real frames (NHWC copies):

1. Naive 8-bit dump for the clip rule: `vrwkv_cumsum_int8_naive_encoding.json`
   (2,373 activations). **ZERO extreme scales** (no min < -1e30, no max > 1e30;
   widest range 1065.5) — the old graph's 3,180+12 sentinel clips are OBSOLETE on this
   graph (verified on the new dump, as mandated). Overrides =
   all activations {16, int}, no clips.
2. `snpe-onnx-to-dlc --quantization_overrides` → `qairt-quantizer --bias_bitwidth 32
   --target_backend HTP`: `vrwkv_cumsum_all_int16.dlc`. Dump check: all 2,376
   activations 16-bit, 0 extremes; params {16: 182, 8: 114, 32: 27}.

Device results (50 real benchmark frames, --use_dsp, high_performance):

| Variant (cumsum graph) | Device cosine vs host FP32 | Latency mean/p50/p99 | DLC size |
|---|---|---|---|
| FP32 (fp16 math) | **0.999995** (min 0.99998) | 64.5 / 65.4 / 88.3 ms | 26.0 MB |
| naive INT8 (real calib) | **0.063** — TOTAL COLLAPSE | 56.8 / 59.9 / 81.4 ms | 7.57 MB |
| **mixed INT16 act / INT8 w** | **0.9968** (min 0.9865) — **GATE PASS (>= 0.98)** | 118.2 / 118.4 / 150.5 ms | **7.78 MB** |

Step 7 (SQNR widening iteration) NOT required — the gate passed without it.

## Final comparison table (deck numbers come from THIS table)

| Row | Graph | Calib/Bench data | Ops (ONNX) | Cosine vs host FP32 | Latency mean/p50/p99 (ms) | DLC size |
|---|---|---|---|---|---|---|
| FP32 | current (unrolled) | seed-7 noise | 23,007 | 0.999993 (noise) | 521.0 / 519.5 / 539.2 | 52.4 MB |
| naive INT8 | current | noise | 23,007 | **0.283 — COLLAPSED** (noise) | 476.9 / 477.1 / 494.9 | 20.9 MB |
| mixed INT16+clip | current | noise | 23,007 | 0.316 (noise; 8-bit flavor — invalid) | 526.9 / 527.0 / 533.9 | 25.7 MB |
| FP32 | **cumsum** | **real frames** | **2,288** | **0.999995** (min 0.99998) | **64.5 / 65.4 / 88.3** | 26.0 MB |
| naive INT8 | cumsum | real frames | 2,288 | **0.063 — COLLAPSED** | 56.8 / 59.9 / 81.4 | 7.57 MB |
| mixed INT16/INT8 | cumsum | real frames | 2,288 | **0.9968 (min 0.9865) — GATE PASS** | 118.2 / 118.4 / 150.5 | **7.78 MB** |

## Deliverable gates (measured on silicon, real ImageNet-val frames, high-performance profile)

| Gate | Result |
|---|---|
| Real-model NPU execution | **ACHIEVED** (all six rows above) |
| Device cosine >= 0.98 (quantized) | **PASS** — 0.9968 mean / 0.9865 min (mixed INT16 cumsum, real calibration) |
| Latency 16-25 ms/frame | **MISS** — best 64.5 ms FP32 (8.1x over the old graph; dispatch-floor-bound at 2.5k ops; fusion = Semester 2) |
| ~75% memory reduction | **EXCEEDED** — 7.78 MB vs 52.4 MB old FP32 DLC = **-85%** (-70% vs the cumsum FP32 DLC) |

## Interpretation for the report

1. **The collapse is precision-driven and now has both halves proven on silicon**:
   naive INT8 collapses (0.283 old / 0.063 cumsum), INT16 activations with honest
   real-frame calibration hold (0.9968). The cumsum graph is MORE 8-bit-fragile (the
   prefix sums amplify 8-bit step size) but MORE 16-bit-robust — the chunked
   renormalization keeps every tensor's range tight, which is exactly what INT16
   per-tensor encodings need.
2. **On this runtime the FP32/fp16-math row dominates the quantized row on BOTH
   accuracy and latency** (0.999995 @ 64.5 ms vs 0.9968 @ 118 ms): SNPE's 16a path on
   the dsp_fixed8_tf-labeled flavor applies "less efficient quantization internally"
   (docs) — visible as 1.8x latency. The INT16 model is the memory-optimal deployment
   (7.78 MB); the FP32 model is the speed-optimal one (26 MB). Both are deployable.
3. **Two toolchain findings are portable lessons**: (a) the converter silently
   transposes CumSum graphs' I/O; (b) the HTP's fp16 exp(-inf) = e^-1, not 0 — never
   feed -inf-range sentinels into exp on this target (finite -30 pad instead).
4. Remaining latency headroom is op-count fusion (q-shift Slice/Transpose chains) and
   the Tier-2/Tier-3 fused-WKV work — Semester 2 scope per the standing decisions.

## Some extra things
## Oct 23, 2026 — Explainer session: dispatch-bound diagnosis consolidated, quantization role redefined

- **Dispatch-bound framing locked:** 64.5 ms = 2,288 ops × ~21 µs/op ≈ 48 ms dispatch
  toll + compute. The model is waitering-bound, not cooking-bound. Cure = fusion, not
  precision reduction.
- **Quantization role redefined (Pareto framing):** mixed INT8/INT16 owns the MEMORY
  deliverable (7.78 MB, −85%, cosine 0.9968), NOT latency (1.8× slower on QAIRT 2.51,
  no 16-bit HTP flavor). FP32 = speed-optimal profile; quantized = memory-optimal
  profile. Same model, two deployment points. Re-benchmark both flavors after fusion.
- **Fusion mechanics agreed (ties to Tier-2 spec):** Q-shift chains ≈ 900 ops of pure
  data movement ≈ 19 ms of toll. Option A = flattened single-Gather (index table).
  Option B = exact weight fold, W_folded = W_shifted + (1−μ)·W, zero runtime ops.
  Fusion of linear ops is algebraically exact: G0–G7 are correctness gates, not
  accuracy gates. Expected landing zone after Q-shift fusion alone: mid-40s ms;
  WKV primitive chains are the next fusion target for the 16–25 ms gate.
- **Always-on rationale (product):** threat is continuous + trajectory math needs
  dense consecutive frames + verdict must exist at capture time. Keep session-continuous
  (KYC) vs truly always-on (dashcam/elder-care) as separate pitch claims.
- Full say-aloud explainers (VRWKV note-passing, HOFAR generation→verification
  inversion, GPU/heterogeneous reasoning, 60-sec elevator version) saved to the
  project Knowledge topic, Oct 23, 2026.
