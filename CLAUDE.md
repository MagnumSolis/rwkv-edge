# CLAUDE.md

Context file for Claude Code. Read this before doing anything in this repo.

## What this repo is

Vision-RWKV edge deployment: quantize a linear-complexity vision backbone and run it bare-metal on the Hexagon NPU of a OnePlus 15R (Snapdragon 8 Gen 5, SM8845, HTP v81, QNN socModel 97, VTCM 8 MB). Course project (MLEE, BITS Pilani) feeding a startup called RuaKuv.

Team: Aditya Pradhan (product, strategy, audits) and Lakshit Tanwar (engine, cloud pipeline). Supervisor: Prof. Ritesh Vyas.

## Company context (read before proposing product or code direction)

The master company blueprint is COMPANY_BLUEPRINT.md at repo root (branch vibe/audit-company-blueprint). Short version: RuaKuv is an audit firm for synthetic media, not a detector API. Two product lines: inbound evidence audits (engine + context + corroboration + BSA s.63 court packet) and outbound AI-content-compliance audits. The on-device engine is the moat. Do not relitigate this positioning and do not resurrect rejected ideas (detector API/SDK product, KYC wedge first, consumer apps, political fact-checking, text-AI detection).

## Repo map

- docs 01-21: the project journal. Docs 10, 13, 14 hold measured results and golden commands; docs 17-21 hold the AI Hub cloud track and the 270-paper literature map. Read docs 14 then 10 before touching the pipeline.
- 1_mlee_quantization/ and 2_qnn_hardware_deployment/: the two semester workstreams (Python + ONNX + Qualcomm QAIRT/SNPE toolchain, plus C++/Hexagon SDK runtime work).
- COMPANY_BLUEPRINT.md: company strategy (see above).
- AGENTS.md: OpenCode/Cursor agent conventions. Where they conflict with this file, this file wins for Claude Code work.

## Proven results (do not regress them)

- Mixed INT16/INT8 quantized graph: cosine 0.9968 vs FP32 on-device (gate 0.98), memory 52.4 to 7.78 MB (-85%), latency 521 to 64.5 ms (8x).
- Qualcomm AI Hub re-verification: 4.76 ms on a hosted Hexagon v81 device.
- Known landmine: naive uniform INT8 collapses RWKV recurrent state (cosine 0.283/0.063). Precision allocation to the WKV loop is the fix. Never suggest plain INT8 PTQ for this model.
- FP32 is speed-optimal and mixed INT16/INT8 is memory-optimal on QAIRT 2.51 (no 16-bit HTP flavor; the 8-bit-flavor path makes quantized 1.8x slower than FP32). S1 latency is dispatch-bound (~21 microseconds per op x 2,288 ops), which is why Tier-2 op-fusion is the optimization lever, not kernel tuning.

## Working conventions

- Never push to main. Work on a branch named feature/<short-name> or fix/<short-name>. Open a PR and let Aditya or Lakshit review it. Do not merge your own PRs.
- Aditya uses a second AI agent (Mistral Vibe) for strategy, spec review, and PR review. Vibe reads the repo via the GitHub integration, so PR descriptions and commit messages should be self-explanatory: state what changed, why, and what evidence (metrics, logs) backs it.
- When a review comment asks for a change, reply in the PR and push a follow-up commit. Do not force-push over reviewed commits.
- Measured claims need receipts: any performance or accuracy number in a commit message or PR must say where it was measured (host, device, AI Hub) and with what config.
- Course deadline: MLEE final submission Nov 20, 2026 (report + A3 poster + running prototype). Anything that risks that deliverable has priority.

## Environment notes

- Ubuntu laptop (host), device work via adb to the OnePlus 15R. Qualcomm QAIRT 2.51 SDK and SNPE are the deployment path; ONNX is the exchange format.
- If a golden command sequence is referenced in docs (export, quantize, context-binary generation, snpe-net-run), copy it exactly before inventing your own; the docs record which variants work and which silently fail.
