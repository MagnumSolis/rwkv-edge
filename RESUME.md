# RESUME — branch `lakshit/hofar-hypothesis-test`

Task: HOFAR hypothesis falsification test (Stage 5). Source of truth: `docs/18-hofar-hypothesis-test.md`.
Approved plan: doc 18 §1–§9, including decisions D1–D8. Pre-registered criteria are FROZEN.

## Done
- M0 (2026-10-24): doc 18 pre-registration + this file.
- M1 (2026-10-24): generator + Gate G-D PASS; data in ~/hofar-work/data (rebuild: `python3 check_data.py`, ~1 min).

## Running
- nothing

## Exact next command
- M2: write model.py + train.py, then (foreground, repeat until DONE):
  `cd /home/user/rwkv-edge/3_sop_physics_engine/hypothesis_test && python3 train.py --seed 0`

## Open questions
- none. After M4: report the verdict and WAIT for Lakshit before starting the D6 follow-up.

## Process rule (Lakshit, 2026-10-24, binding for this branch)
- Run EVERY training/eval chunk as a FOREGROUND command and wait for it to finish. Never start
  a long job in the background and end the turn.
- The train.py time guard is 8 min (`config.CHUNK_SECONDS = 480`), so each chunk ends well inside
  the 10-min command limit.
- After each chunk: check the log, commit and push if a milestone is reached, then immediately
  start the next chunk.

## Notes for a resumed session
- Artifacts live outside the repo in `~/hofar-work/` (lost if the VM is reclaimed). Final model
  weights are committed to `3_sop_physics_engine/hypothesis_test/results/weights/seed{S}.pt` (D7).
- Training is chunked: rerun `python3 train.py --seed S` until it prints DONE (each run ≤ 8 min, foreground).
