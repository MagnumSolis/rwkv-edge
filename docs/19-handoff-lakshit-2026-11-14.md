# 19. Handoff to Lakshit: submission state and open questions (2026-11-14)

From Aditya (written with the coding agent). Deadlines: **A3 poster print Nov 18**, **MLEE
submission Nov 20**. Everything below is pushed: branch `feat/qnn-route-and-eval`, PR
https://github.com/MagnumSolis/rwkv-edge/pull/12 (open, not yet merged into main).

## 1. Questions only you can answer (please reply to all)

| # | Question | Where it goes |
|---|---|---|
| 1 | Our **Team ID** | `poster/poster.tex:121`, `report/report-draft.md:16` |
| 2 | Both **student IDs** (yours and Aditya's) | `report/report-draft.md:17` |
| 3 | Full **MLEE course title** as the template wants it | `report/report-draft.md:15` |
| 4 | **Submission date** to print on the report | `report/report-draft.md:19` |
| 5 | **Contact email** for the poster | `poster/poster.tex:276` |
| 6 | **Member roles**: one line each for "contribution" and "report / poster" (template Annex A) | `report/report-draft.md:375-381` |
| 7 | Is Prof. Ritesh Vyas the **course instructor** or only our **supervisor**? The poster says "Instructor" | `poster/poster.tex:123`, `report/report-draft.md:18` |
| 8 | Who moves the report into **MLEE_Project_Report_Template.docx**, and who does the **A3 test print**? | - |
| 9 | OK to **merge PR #12** into main? | GitHub |
| 10 | Your AI Hub run (doc 17, branch `lakshit/aihub-cloud-track`) reported **4.76 ms**; our own phone gives **26.7 ms** for the same graph on QNN. What exactly does AI Hub's number time, and which compile options did it use? Should doc 17 be merged too? | docs/18 section 4, item 6 |

## 2. Where the project stands

Measured on the OnePlus 15R (SM8845, Hexagon v81), 50 held-out ImageNet-val frames:

| Gate | Target | Result |
|---|---|---|
| Accuracy, quantized, on the device | cosine ≥ 0.98 | **Pass**: 0.9968 |
| Memory | about 75% smaller | **Exceeded**: −85% (7.78 vs 52.4 MB) |
| Latency | 16 to 25 ms | **Near miss**: 26.7 ms on QNN (25.2 to 26.7 ms over 3 runs); 64.5 ms on SNPE |
| ImageNet top-1 on the device | - | 33/50 for FP32, mixed and QNN, same class as host FP32 on 50/50 |

Two deployment profiles: **speed** = FP32 graph as a QNN fp16 context binary (26.7 ms, 26.7 MB);
**memory** = mixed INT16/INT8 DLC on SNPE (118.2 ms, 7.78 MB). One-page version:
`report/final-results-summary.md`.

## 3. What changed since doc 16 (Nov 13 to 14)

1. **QNN route works for the FP32 graph** (approved runtime-only exception, no graph change).
   Pure FP32 does not compile on the HTP (no CumulativeSum/Pad), fp16 relaxed precision does;
   `soc_id` must be 97. Script: `2_qnn_hardware_deployment/compile_qnn_fp16.sh`.
2. **QNN outputs are byte-identical to SNPE FP32 on all 50 frames**, yet 62.7 → 26.7 ms in the
   same session. This proves the S1 diagnosis: latency was runtime dispatch, not compute.
3. **On-device top-1 measured** for the first time (`scripts/eval_outputs.py` reattaches the
   stripped head; host FP32 scores 148/200 on the calibration frames, matching the published
   about 75%).
4. **One-command phone evaluation**: `scripts/demo_device.sh` runs all three variants, pulls
   outputs, prints cosine, top-1 and latency (about 1 minute on the phone).
5. Report, poster, Pareto figure, README and AGENTS.md updated with the QNN row. Full record:
   `docs/18-qnn-fp16-device-results.md` (proposed decision #8 is in its section 7, because doc
   13 is frozen).
6. A Galaxy S23 second-phone test was tried and dropped (could not connect); nothing about it is
   in the submission.

## 4. Files

| What | Where |
|---|---|
| Poster source | `poster/poster.tex` (tikzposter, A0 layout, print at A3); logos in `poster/` |
| Report draft | `report/report-draft.md`, in template section order |
| Figures | `figs/pareto.png`, `figs/cosine.png`, `figs/pipeline.png` (`scripts/pareto_plot.py`, `scripts/method_figs.py`) |
| Results record | `docs/14` (S1), `docs/18` (QNN, Nov 14) |
| Binaries, raw device runs, preview PDFs | private release https://github.com/MagnumSolis/rwkv-edge/releases/tag/mlee-s1-artifacts-2026-11-14 |
| Reproduction | `README.md` steps 1 to 7 |

Not in git or the release: the QAIRT SDK and the ImageNet frames (licensed). Rebuild them from
`README.md` steps 3 to 5.

## 5. Remaining steps to submission

1. Answer section 1; Aditya or the agent fills the placeholders in one commit.
2. Compile `poster/poster.tex` once on Overleaf (pdflatex) to confirm layout; A3 test print
   before **Nov 18**. The preview PDF in the release was built with tectonic, not Overleaf.
3. Move `report/report-draft.md` into the .docx template (delete its top comment block).
4. Merge PR #12 into main after review.
5. Submit by **Nov 20**.

## 6. Rules if you edit (AGENTS.md sections 6 and 7)

Never commit to main; one task per commit. Docs 01 to 16 are frozen. Every number must trace to
docs/14 or docs/18. No em dashes. Never commit SDK files, `*.dlc`, `*.onnx`, `*.bin`, `ctx/` or
raw outputs.
