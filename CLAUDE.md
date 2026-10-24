# CLAUDE.md — Lakshit's independent cloud track (branch `lakshit/aihub-cloud-track`)

You are assisting **Lakshit Tanwar** (teammate of Aditya Pradhan) on Vision-RWKV-Tiny
edge quantization. Lakshit is **deliberately redoing the quantization independently**
with Claude, on his own laptop (Windows + WSL2 Ubuntu), measuring on **Qualcomm AI Hub
cloud devices** instead of Aditya's laptop/phone. Aditya's Semester-1 work (docs 01–16)
is the knowledge base; this branch must not depend on his machine.

## Read before doing anything (every new session)

1. `docs/17-aihub-cloud-track.md` — THIS track's plan, gates, and live log (source of truth
   for this branch; find the current phase in its status table).
2. `docs/16-teammate-handoff.md` — project facts, the 10 solved toolchain bugs, the protocol.
3. `AGENTS.md` — Aditya's operating manual. Its "you are assisting Aditya" line and its
   laptop paths (`~/qnn/...`, QAIRT 2.51, adb, phone) do NOT apply here; its project facts
   and pitfalls DO.
4. `docs/14-final-results.md` — the numbers we are trying to reproduce and beat.

## How this track differs from Aditya's

| | Aditya (S1) | This track |
|---|---|---|
| Machine | his Ubuntu laptop, QAIRT 2.51 local | Lakshit's laptop, WSL2 Ubuntu, no local QAIRT |
| Device | OnePlus 15R (SM8845, Hexagon v81) via adb | AI Hub hosted device (Galaxy S26 family, SM8850, verify v81 with `hub.get_devices()`) |
| Runtime | SNPE `--use_dsp` (8-bit flavor only) | QNN via AI Hub (`qnn_dlc` / ONNX QNN EP), native w8a16 |
| Quantizer | converter overrides → qairt-quantizer | `hub.submit_quantize_job` (QDQ ONNX), weights INT8, activations INT8/INT16 |
| Artifacts | `~/qnn/` | `~/rwkv-work/` (outside the repo, never committed) |

Absolute ms on the S26 are NOT comparable to Aditya's OnePlus 15R numbers. Compare variants
only against each other on the SAME AI Hub device. Aditya runs ONE confirmation on his
OnePlus at the very end (Phase 6) — plan everything else without him.

## Working rules (non-negotiable — inherited from doc 16 §7)

1. **Gates before progress.** Every graph change: 10-input ORT cosine ≥ 0.99999 vs the
   previous model (script in `1_mlee_quantization/gates/`), plus an op-count census, all
   recorded in doc 17. No graph surgery without a written spec approved by Lakshit first.
2. **STOP-and-report.** On any failed gate, crashed job, or surprising number: capture the
   verbatim error / job ID / job URL, write it into doc 17, and STOP for Lakshit. No
   autonomous exploring past ~20 minutes on one blocker. No silent model modification.
3. **Do not re-debug solved issues.** Before debugging anything, search docs 10, 14, 16 for
   it. Known: exp(-inf)=e^-1 on HTP fp16 (use the -30 pad, already in `bi_wkv_cumsum.py`);
   zero-extent tensors break DLC readers (no-op ScatterND cleanup in
   `rewrite_static_qshift.py`); converter may transpose CumSum-graph I/O (check input
   shapes/layout after every compile); host-CPU runs of quantized models are NOT accuracy
   evidence; float graphs run in fp16 on HTP (keep every tensor within ±65504).
4. **Device is the only truth** for quantized accuracy: accuracy numbers come from
   `submit_inference_job` outputs on the hosted device, compared against local FP32
   onnxruntime outputs on the same inputs.
5. **Differential controls** (same graph, different dtype) before any "op X unsupported"
   claim.
6. **Cheap decisive experiment first** (1-op synthetic, small job) before expensive rewrites.
7. **Log as you go.** Every job: date, AI Hub job ID + URL, device, QAIRT version reported by
   the job, model hash/name, options string, result. Append to doc 17 §Live log. Decisions →
   doc 17 §Decisions. Explain results in plain language too (Lakshit prefers clear
   explanations with analogies over dense jargon).
8. **Never commit** `*.onnx`, `*.dlc`, `*.bin`, `*.raw`, `*.pth`, `*.npz`, datasets, or the
   AI Hub API token. Docs + source only. Commit to `lakshit/aihub-cloud-track` only; never
   push to Aditya's branch or main.
9. Repo stays **private** (patent posture, doc 15 §7). Never post recipe claims externally.

## Environment (Lakshit's laptop, WSL2 Ubuntu)

- Work dir for artifacts: `~/rwkv-work/` (ckpt/, onnx/, frames/, hub_outputs/).
- Python env: conda/mamba env `rwkv` (CPU torch, onnx, onnxruntime, onnxsim, qai-hub).
  Record exact versions in doc 17 §Environment the first time.
- Vision-RWKV source: `~/rwkv-work/Vision-RWKV` (clone of OpenGVLab/Vision-RWKV).
- Checkpoint: `~/rwkv-work/ckpt/vrwkv_t_in1k_224.pth`
  (https://huggingface.co/OpenGVLab/Vision-RWKV/resolve/main/vrwkv_t_in1k_224.pth).
- AI Hub: `qai-hub configure --api_token <token>` (Lakshit runs this himself; never print
  or store the token).
