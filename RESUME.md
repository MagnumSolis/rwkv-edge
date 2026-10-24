# RESUME — branch `lakshit/hofar-hypothesis-test`

Task: HOFAR hypothesis falsification test (Stage 5). Source of truth: `docs/18-hofar-hypothesis-test.md`.
Approved plan: doc 18 §1–§9, including decisions D1–D8. Pre-registered criteria are FROZEN.

## Done
- M0 (2026-10-24): doc 18 pre-registration + this file.

## Running
- nothing

## Exact next command
- M1: write `3_sop_physics_engine/hypothesis_test/{config,mnist_io,gen,check_data}.py`, then
  `cd /home/user/rwkv-edge/3_sop_physics_engine/hypothesis_test && python3 check_data.py`

## Open questions
- none. After M4: report the verdict and WAIT for Lakshit before starting the D6 follow-up.

## Notes for a resumed session
- Artifacts live outside the repo in `~/hofar-work/` (lost if the VM is reclaimed). Final model
  weights are committed to `3_sop_physics_engine/hypothesis_test/results/weights/seed{S}.pt` (D7).
- Training is chunked: rerun `python3 train.py --seed S` until it prints DONE (each run ≤ 9.5 min).
