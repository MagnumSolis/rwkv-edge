# RESUME — branch `lakshit/hofar-hypothesis-test`

Task: HOFAR hypothesis falsification test (Stage 5). Source of truth: `docs/18-hofar-hypothesis-test.md`.
Approved plan: doc 18 §1–§9, including decisions D1–D8. Pre-registered criteria are FROZEN.

## Done
- M0 (2026-10-24): doc 18 pre-registration + this file.
- M4 (2026-10-25): 3-seed evaluation; PRE-REGISTERED VERDICT = FAIL (wrongrefl AUC 0.663 < 0.75).
- M3 (2026-10-25): seed 2 trained, G-T PASS (ratio 0.224), weights committed; seeds 1-2 scored.
- M3a (2026-10-25): seed 1 trained, G-T PASS (ratio 0.247), weights committed. Follow-up code
  (fresh/tex data, F1 scores, F2 stop rule, fp16 weights) written but NOT run; core data verified
  byte-identical after the refactor (test SHA matches M1).
- M2 (2026-10-24): seed 0 trained, G-T PASS (ratio 0.262), weights committed.
- M1 (2026-10-24): generator + Gate G-D PASS; data in ~/hofar-work/data (rebuild: `python3 check_data.py`, ~1 min).

## Running
- §11 follow-up pre-registration (next). Earlier STOP (2026-10-24): bug-STOP in the seed-0 pipeline check
  (B-diff-mean AUC wrongrefl 0.497 < 0.5; diagnosed as chance-level blindness by construction).
  See doc 18 §10 M2b.

## Exact next command
- M3: (foreground, repeat each until DONE; ~7 chunks per seed)
  `cd /home/user/rwkv-edge/3_sop_physics_engine/hypothesis_test && python3 train.py --seed 1` then `--seed 2`
- M4: `python3 score.py --seed S` for S in 0 1 2, then `python3 evaluate.py`
  (if ~/hofar-work/data is gone after a VM reclaim: `python3 check_data.py` first, ~1 min)

## Open questions
- none. D9 (2026-10-25) resolved the M2b STOP. After M4: write doc 18 §11 (F1-F3 + D10-D12 text
  from the approved plan, /root/.claude/plans/branch-for-this-session-swift-cake.md) and commit
  it BEFORE running any follow-up; then F1 -> F2 -> F3 without waiting. After M4: report the verdict and WAIT for Lakshit before starting the D6 follow-up.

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
