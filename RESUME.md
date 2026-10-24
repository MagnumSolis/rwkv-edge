# RESUME — branch `lakshit/hofar-hypothesis-test`

Task: HOFAR hypothesis falsification test (Stage 5). Source of truth: `docs/18-hofar-hypothesis-test.md`.
Approved plan: doc 18 §1–§9, including decisions D1–D8. Pre-registered criteria are FROZEN.

## Done
- M0 (2026-10-24): doc 18 pre-registration + this file.
- M2 (2026-10-24): seed 0 trained, G-T PASS (ratio 0.262), weights committed.
- M1 (2026-10-24): generator + Gate G-D PASS; data in ~/hofar-work/data (rebuild: `python3 check_data.py`, ~1 min).

## Running
- nothing. **STOPPED** (2026-10-24 ~22:15 UTC): automatic bug-STOP in the seed-0 pipeline check
  (B-diff-mean AUC wrongrefl 0.497 < 0.5; diagnosed as chance-level blindness by construction).
  See doc 18 §10 M2b.

## Exact next command
- M3: (foreground, repeat each until DONE; ~7 chunks per seed)
  `cd /home/user/rwkv-edge/3_sop_physics_engine/hypothesis_test && python3 train.py --seed 1` then `--seed 2`
- M4: `python3 score.py --seed S` for S in 0 1 2, then `python3 evaluate.py`
  (if ~/hofar-work/data is gone after a VM reclaim: `python3 check_data.py` first, ~1 min)

## Open questions
- WAITING FOR LAKSHIT: accept the M2b diagnosis (B-diff is blind to wrong reflections by
  construction) and continue M3/M4? Or change how §6.4 treats non-learned baselines?
- Otherwise none. After M4: report the verdict and WAIT for Lakshit before starting the D6 follow-up.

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
