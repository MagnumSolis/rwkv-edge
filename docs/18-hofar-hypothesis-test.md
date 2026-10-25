# 18. HOFAR Hypothesis Test — can a physics-trained predictor tell broken motion from real motion?

**Owner:** Lakshit Tanwar (with Claude Code). **Branch:** `lakshit/hofar-hypothesis-test`.
**Started:** 2026-10-24. **Roadmap:** Stage 5 (cheapest falsification of the doc-01 core hypothesis).
**Code:** `3_sop_physics_engine/hypothesis_test/`. **Artifacts (not in git):** `~/hofar-work/`.

## Status

| Milestone | What | Status |
|---|---|---|
| M0 | This doc (pre-registration) + RESUME.md | DONE 2026-10-24 |
| M1 | Data generator + Gate G-D + gallery | DONE 2026-10-24: **G-D PASS** (0 failures, ~11k sequences, bit-identical rebuild) |
| M2 | Seed 0 trained + Gate G-T + weights committed | DONE 2026-10-24: **G-T PASS** (val MSE 0.262 × copy-last) |
| M3 | Seeds 1, 2 trained + Gate G-T + weights committed | DONE 2026-10-25: **G-T PASS** both (seed 1 ratio 0.247, seed 2 ratio 0.224) |
| M4 | Scoring, evaluation, verdict, plots | DONE 2026-10-25: **PRE-REGISTERED VERDICT: FAIL** (wrong-reflection AUC 0.663 < 0.75) |
| F1 | D6 follow-up (textured background), only after Lakshit's go-ahead | NOT STARTED |

---

## 1. Hypothesis

Doc 01 says HOFAR works because real footage obeys physics (momentum, inertia) and fakes break
it. The cheapest test of that claim:

> A next-step predictor trained **only** on physically consistent motion should give clearly
> larger prediction error on sequences whose dynamics are broken, **without** false-alarming on
> ordinary real-world discontinuities.

*Analogy:* a goalkeeper who has only ever watched honest kicks will be surprised by a ball that
teleports or swerves for no reason. That is the detection. The question is whether the same
keeper also panics when the TV broadcast cuts to another camera. That would be a false alarm.

If the predictor cannot separate broken physics from real physics even on clean synthetic
digits, the HOFAR premise is in trouble before any real deepfake data is involved.

## 2. Pre-registered criteria (frozen 2026-10-24, before any data was generated)

- **PASS:** ROC AUC ≥ 0.90 for **each** fake type (mean over 3 seeds) **AND** false-alarm rate
  (FAR) ≤ 10% on **each** hard-negative type at the threshold that catches 90% of fakes.
- **PARTIAL:** AUC ≥ 0.90 on all fakes, but FAR > 10% on one or more hard negatives (named).
- **FAIL:** any fake type has AUC < 0.75.
- **Gap:** if some fake has 0.75 ≤ AUC < 0.90 (a case the brief does not cover), it is reported
  as **INCONCLUSIVE (not PASS)**. This label adds no new way to pass.

Fixed interpretations:

| Item | Rule |
|---|---|
| Verdict detector | **S1-max** (§5). S1-mean, S2-max, S2-mean and the baselines are secondary and never change the verdict (D2) |
| AUC per fake type | Fake sequences vs their **paired** real sequences (same digits, same starting state, honest dynamics), on the **test** set |
| Threshold τ | Per model seed: the 10th percentile of S1-max over the **validation** fake set (250 per type × 4, pooled). τ is fitted on validation only, never on test (D4) |
| FAR | Fraction of each **test** hard-negative set with S1-max > τ |
| Seeds | 3 model seeds (0, 1, 2). The verdict uses the mean over seeds; std is also reported |
| Uncertainty | Bootstrap 95% CI (1000 resamples) for every AUC and FAR in the verdict table. These are context only; the verdict uses point estimates (D8) |
| Context (not a criterion) | FAR at τ on 1000 ordinary untouched real test sequences; recall at τ on each test fake type |

## 3. Data generator

All data are generated from MNIST at `/opt/data/MNIST/raw`. Everything is deterministic from
the seeds.

**Digit pools** are split by image, so no digit image is shared between splits:

| Split | Pool |
|---|---|
| train | MNIST-train[0:50000] |
| val | MNIST-train[50000:60000] |
| test | MNIST-test (10k images) |

**Real sequence:**
- 64×64 frames, 20 frames per sequence, 1 or 2 digits (p = 0.5 each), each digit 28×28.
- Each digit starts at a float top-left position in [0, 36]², with speed U[2, 5] px/frame and a
  uniformly random direction.
- Motion is constant velocity with **exact** specular reflection off the 4 walls. Reflection is
  done inside the step, so a bounce happens at the true wall and not at the next frame.
- Rendering uses sub-pixel bilinear placement, so the real data has no rounding jitter.
- Two digits are composited opaquely in z-order: the front digit's alpha = min(1, 2·intensity).
  Real occlusions are therefore part of the training data.

**Fakes.** Each test fake is a copy of a base real sequence with exactly one change. The event
frame t* ~ U{6..14}. In 2-digit scenes, the manipulated digit is chosen at random. Strengths
are pre-registered:

| Fake | Manipulation |
|---|---|
| (a) teleport | at t*, the digit's position jumps 8–16 px in a random direction (kept in bounds). Velocity unchanged |
| (b) velocity change, no collision | at t*, with the digit ≥ 4 px from every wall: new speed = clip(old × U[0.5, 2], 2, 5), re-drawn if \|new − old\| < 0.5 (D5); direction rotated by ±U[45°, 135°] |
| (c) jitter | from t* to the end, the *drawn* position gets independent N(0, 1.5 px) noise per frame. The underlying trajectory is unchanged |
| (d) wrong reflection | at the first wall bounce with t ≥ 5, the outgoing direction is drawn uniformly among directions pointing away from the wall, rejected if within 40° of the correct reflection. Speed is kept. The base reals for (d) are chosen to contain such a bounce, so the paired reals have honest bounces at the same moment |

**Hard negatives** (real but discontinuous), 1000 each, from the test pool:

| Hard negative | Construction |
|---|---|
| (h1) occlusion | 2-digit real sequences, aimed to cross. Kept only if the back digit is ≥ 60% hidden for ≥ 2 consecutive frames. Physics untouched |
| (h2) scene cut | frames 0..t*−1 from real sequence A; frames t*..19 from an independent real sequence B (B's own frames t*..19) |
| (h3) camera pan | from t* on, the whole frame is shifted by (t − t* + 1)·v_cam, with \|v_cam\| ∈ U[1, 3] px/frame in a random direction. Bilinear shift, zero-filled edges, black background (D3) |

**Set sizes:**

| Set | Size |
|---|---|
| test reals paired with (a), (b), (c) | 1000 base reals |
| test reals paired with (d) | 1000 bounce reals |
| test fakes | 4 × 1000 |
| test hard negatives | 3 × 1000 |
| test ordinary reals (FAR context) | 1000 |
| val fakes (only for fitting τ, D4) | 4 × 250, from the val pool, fixed val seed |
| val reals (loss monitoring, Gate G-T) | 512 |
| train | generated on the fly from the train pool; RNG seeded by (model seed, step), so resume is exact |

## 4. Model

Conv encoder + ConvGRU + deconv decoder, about 105k parameters:
- **Encoder:** 3 stride-2 convolutions, channels 1 → 16 → 32 → 32, taking 64×64 down to 8×8.
- **Recurrent core:** ConvGRU at 8×8 with 32 channels.
- **Decoder:** mirror of the encoder, producing next-frame logits.
- **Training:** predict frame t+1 from frames 0..t, with BCE-with-logits loss on frames 1..19.
  Adam, learning rate 1e-3, batch 32, 6000 steps per seed. The **final** checkpoint is used.
  There is no early stopping and no model selection that looks at fakes or hard negatives.
- **Seeds:** 0, 1, 2. Final weights are committed as `results/weights/seed{S}.pt` (D7).

**Measured speed** (2026-10-24, this VM, 4 CPU threads, in-memory benchmark):
- training: 0.42 s per batch-32 step (77 sequences/s);
- evaluation: 1.75 s per 256 sequences.

## 5. Scores

Scores are computed over the window t = 3..19. The model always has at least 3 frames of
context there, and t* ∈ [6, 14] is inside the window.

- **S1, first order (learned dynamics):** r_t = mean squared error between the predicted frame
  (sigmoid of the logits) and the actual frame x_t.
- **S2, second order (latent acceleration):** a_t = ‖z_t − 2z_{t−1} + z_{t−2}‖₂ / √D, where z is
  the trained encoder's 2048-dim latent of the *observed* frame. This is the doc-01 rule "flag
  when the observed acceleration exceeds τ", with no learned prediction (D1).
- **Why S2 must differ from S1:** for a learned next-step predictor, "observed acceleration minus
  predicted acceleration" equals its next-step error. S1 is therefore already the *learned*
  second-order residual. S2 asks whether *raw* acceleration adds anything. Whether acceleration
  helps is itself a result.
- **Non-learned baselines** (context only; they show whether learning adds value):
  - B-diff: mean of (x_t − x_{t−1})².
  - B-cent: ‖c_t − 2c_{t−1} + c_{t−2}‖, where c_t is the intensity centroid of the frame.
- **Per-sequence aggregation:** every detector is reduced to **max** and to **mean** over the
  window.

## 6. Protocol, gates and STOP conditions

1. **Gate G-D (data, before training).** The generator must satisfy all of these:
   - digits stay in bounds;
   - speed is constant except at bounces;
   - every honest reflection is correct;
   - fakes differ from their paired real only at frames ≥ t*;
   - wrong reflections are ≥ 40° off;
   - (b) speeds stay in [2, 5] and change by ≥ 0.5;
   - the occlusion rule holds;
   - rebuilding the test set gives a bit-identical checksum.

   A gallery PNG with one strip per type is saved and looked at.
2. **Gate G-T (model, after each seed).** On the 512 val reals, the model's MSE must be
   ≤ 0.7 × the MSE of a "copy the last frame" predictor. Otherwise the model has not learned the
   motion, and I STOP.
3. **Evaluation per seed:**
   - fit τ on the val fakes;
   - score all test sets;
   - compute AUC tables (detector × aggregation × fake type), FARs, bootstrap CIs and the
     verdict;
   - secondary: localization, the fraction of fakes (a), (b), (d) where argmax_t r_t is within
     1 frame of t*.
4. **Automatic bug-STOPs:**
   - any AUC < 0.5 on a **learned** detector (S1, S2). For the non-learned baselines (B-diff,
     B-cent), an AUC < 0.5 is only **flagged** in the results (D9, amended 2026-10-25);
   - paired real and fake scores identical (max |Δ| < 1e-9);
   - NaN or Inf anywhere;
   - paired real and fake per-frame scores differing **before** t*. That would mean the scoring
     peeks at future frames.

   On any of these, the details go into this doc and work stops for Lakshit.
5. **No criterion changes after seeing data.** A wish to change one is itself a STOP.

## 7. Expected outcomes (written before running, so a surprise is visible)

| Set | Expectation for S1-max |
|---|---|
| (a) teleport | AUC ≈ 0.99 |
| (b) velocity change | AUC ≈ 0.95 |
| (c) jitter | AUC ≈ 0.90 (borderline) |
| (d) wrong reflection | hardest, because honest bounces are also surprising; guess AUC 0.85–0.95 |
| (h1) occlusion | FAR ≤ 10% (occlusions are in the training data) |
| (h2) scene cut | FAR ≫ 10%: to a frame predictor, a cut looks like a whole-scene teleport |
| (h3) camera pan | FAR > 10%: on a black background, a pan looks like every digit changing velocity at once |

- **Most likely verdict:** PARTIAL (cut, pan). That would itself be a useful finding: HOFAR
  needs a shot-cut detector and camera-motion compensation in front of it.
- **S2:** expected to do worse than S1 on (d) and to false-alarm more on real data, since every
  honest bounce is an acceleration spike.

## 8. Compute estimate (CPU only; every run ≤ 10 min and resumable)

| Item | Cost |
|---|---|
| Gate G-D + test/val set build (~11k sequences, numpy) | ~1–2 min |
| Training: 6000 steps × 0.42 s ≈ 42 min per seed | ~6 chunks of ≤ 1150 steps. The script stops itself at 8 min and saves model + optimizer + step + RNG (time guard lowered from 9.5 min by the process rule, 2026-10-24) |
| 3 seeds | ~18 chunks ≈ 2.1 h |
| Scoring: ~11k sequences ≈ 75 s per seed, plus metrics, bootstrap and plots | ~5–8 min |
| **Total** | **≈ 2.5 h wall-clock** (target: core result by Nov 1) |

## 9. Decisions

| ID | Date | Decision | Why |
|---|---|---|---|
| D1 | 2026-10-24 | S2 = latent acceleration ‖z_t − 2z_{t−1} + z_{t−2}‖ on the trained encoder | For a next-step predictor, "observed − predicted acceleration" equals its next-step error, so a distinct S2 must be raw acceleration (the doc-01 rule) |
| D2 | 2026-10-24 | Verdict detector = S1-max; τ pooled over all four fake types | Fixed before data so no detector can be picked afterwards |
| D3 | 2026-10-24 | Black background (standard Moving MNIST) | Simple and standard. The pan confound is acknowledged in §7 |
| D4 | 2026-10-24 | τ fitted on a **validation** fake set (val pool, 250 per type, fixed val seed), per model seed. All AUCs and FARs are on test only | Never fit anything on test |
| D5 | 2026-10-24 | Fake (b): new speed = clip(old × U[0.5, 2], 2, 5), re-drawn if \|new − old\| < 0.5; rotation unchanged | The fake must break physics, not the speed distribution |
| D6 | 2026-10-24 | Pre-registered **follow-up**: textured static background (fixed low-contrast texture, same for train and test), same criteria, protocol and 3 seeds. Runs only after the core verdict and Lakshit's go-ahead | Tests whether visible background motion changes the pan result. Reported separately; it never changes the core verdict |
| D7 | 2026-10-24 | After each seed, commit only its final state_dict (fp32, < 1 MB) to `3_sop_physics_engine/hypothesis_test/results/weights/seed{S}.pt`. No optimizer state, no mid-training checkpoints | Evaluation can be rerun after a VM reclaim without retraining |
| D8 | 2026-10-24 | Bootstrap 95% CIs (1000 resamples) for every AUC and FAR in the verdict table; the verdict uses point estimates | Borderline results should look borderline |
| D9 | 2026-10-25 | **Decided AFTER seeing the seed-0 pilot (M2b).** The automatic AUC < 0.5 STOP applies only to the learned detectors (S1, S2). For non-learned baselines (B-diff, B-cent), AUC < 0.5 is FLAGGED in the results, not a STOP | B-diff is blind by construction to fakes that keep the speed. This changes the protocol, not the criteria; the frozen criteria and the verdict detector (S1-max) are untouched |
| D10 | 2026-10-25 | F2 (4× model) weights committed as fp16 so the file stays < 1 MB (~0.84 MB); scoring uses the same fp16-rounded weights | Keeps D7 and the < 1 MB rule; the committed file reproduces the numbers exactly |
| D11 | 2026-10-25 | F3 pan never leaves the textured world: 160×160 world, camera starts at (48, 48), max cumulative pan 42 px < 48 px margin; G-D asserts it, and rendering raises an error if a crop would leave the world | A pan must not sample outside the texture |
| D12 | 2026-10-25 | Every score (S1-max, F1a/b/c, S2, baselines) gets its own τ: the 10th percentile of THAT score over the pooled val fakes, applied unchanged on the test or fresh set | One rule for all scores; nothing is fitted on test |

## 10. Live log

Each entry gives the date, command, settings, numbers, and a plain-language meaning.

### 2026-10-24 — M0: pre-registration
- Environment: torch 2.14.1+cpu, scikit-learn 1.9.1, matplotlib 3.11.2, numpy 2.5.3,
  scipy 1.18.1, 4 CPU threads, no GPU.
- Speed benchmark: 0.42 s per training step at the planned size; a 4× larger variant ran at
  1.13 s/step, which is too slow for the budget.
- This document was committed **before** any data was generated or any model was trained.

### 2026-10-24 — M1: data generator + Gate G-D → **PASS**
- **Command:** `cd 3_sop_physics_engine/hypothesis_test && python3 check_data.py`
  (code: `config.py`, `mnist_io.py`, `gen.py`, `check_data.py`).
- **Built:**
  - val: 4 × 250 fakes with their paired reals (250 base + 250 bounce), plus 512 val reals.
  - test: 4 × 1000 fakes with their paired reals (1000 base + 1000 bounce), 3 × 1000 hard
    negatives, and 1000 ordinary reals.
  - Build time 14 s on 4 processes. 965 MB of uint8 frames in `~/hofar-work/data` (not in git).
- **Determinism:** rebuilding the test set with a different worker count gave a bit-identical
  checksum.
  - test SHA-256 `cbcfcfab4dcf7edbe7e10f08da2b36c81177435e6a07b73718ea717e0e3bc88b`
  - val SHA-256 `d11724d51f02364b4629ecf9df1467f86f457201d00741b56451b618c98562bf`
- **All assertions passed (0 failures):**
  - Honest trajectories stay in bounds, keep constant speed, and equal the straight line
    "folded" into the box. That is an independent proof that every bounce is a correct mirror
    reflection.
  - Every fake is pixel-identical to its paired real before t* and different from t* on.
  - Teleport jumps were 8.0–16.0 px (mean 11.8).
  - Fake (b) speed changes were −2.44 to +2.47 px/frame; every one is ≥ 0.5 in size, inside
    [2, 5], with rotation 45–135°.
  - Jitter offsets had std 1.46 px. That is slightly below 1.5 because drawn positions are
    clipped to the canvas.
  - Wrong reflections were 40.1°–169.9° off the correct one (mean 74.9°). This was confirmed
    independently from the stored velocities for 1238 of 1250 cases. The other 12 had a second
    wall hit in the same step, so the check did not apply.
  - All 1000 occlusion sequences meet the ≥ 60%-hidden-for-≥ 2-frames rule when recomputed from
    scratch.
- **Gallery:** `3_sop_physics_engine/hypothesis_test/results/gallery.png` (one test example per
  set; red box = t*). I looked at it: each fake departs from its paired real exactly at the red
  frame. The cut swaps the scene, and the pan slides the whole picture.
- **Implementation details the spec left open:**
  - *Base reals for (a)–(c)* must have at least one frame in 6..14 where some digit is ≥ 4 px from
    every wall, so fake (b) is always possible. t* for (b) is drawn among those valid frames.
  - *Bounce reals for (d)*: the digit's first bounce at t ≥ 5 must hit one wall only (not a
    corner) and fall in 6..14. That bounce frame is t*.
  - *Occlusion sampling*: the front digit gets a normal random velocity and is aimed to reach the
    back digit's position at a random frame 6..14 (using the unfolded straight line, so the
    bounces stay honest). The sequence is kept only if the rule holds.
    - It took 12.9 attempts on average (max 95).
    - **Bias to note:** the rule needs the digits to overlap heavily for 2 frames in a row. So the
      kept sequences favour digits moving at similar velocities: mean relative speed 2.7 px/frame,
      against about 4.7 for two random digits. The occluder therefore often travels "with" the
      hidden digit. That is honest physics, but it is an easier case than a fast crossing.
  - All frames, training batches included, are stored as 8-bit (uint8) images, like real video.
- **Plain language:** the "physics lab" works. Real digits move like billiard balls in a box.
  Each kind of fake breaks exactly the rule it should, at exactly the moment it should, and
  nothing else. We can now train on the honest ones.

### 2026-10-24 — M2: seed 0 trained → Gate G-T **PASS**
- **Command:** `python3 train.py --seed 0`, run 7 times in the foreground. Each run stopped itself
  at 8 min and saved a checkpoint; the next run resumed it.
- **Settings:**
  - model: 105,185 parameters;
  - training: Adam, learning rate 1e-3, batch 32, 6000 steps, honest sequences only (generated
    fresh, train digit pool);
  - speed: ~0.47 s/step.
- **Validation** (512 honest val sequences, frames 3–19, MSE):

  | step | 500 | 1000 | 2000 | 3000 | 4000 | 5000 | 6000 |
  |---|---|---|---|---|---|---|---|
  | model MSE | 0.0260 | 0.0128 | 0.0104 | 0.0093 | 0.0085 | 0.0080 | **0.00776** |
  | ratio to copy-last (0.02956) | 0.881 | 0.434 | 0.353 | 0.316 | 0.288 | 0.270 | **0.262** |
- **Gate G-T** needs a ratio ≤ 0.70. Result: **0.262, PASS**. The curve is still slowly improving
  but has flattened (0.270 → 0.262 over the last 1000 steps). As pre-registered, we use the
  final checkpoint with no early stopping.
- **Weights:** `results/weights/seed0.pt` (0.43 MB, D7). Log: `results/train_seed0.json`.
- **Plain language:** "copy the previous frame" is the lazy guess. The model's guesses are
  about 4× better than that, so it has genuinely learned how digits glide and bounce. It has
  never seen a fake.

### 2026-10-24 — M2b: seed-0 pipeline check → automatic **bug-STOP** fired (diagnosed as benign; waiting for Lakshit)
**This is NOT the verdict.** The verdict needs 3 seeds. Before spending ~1.6 h on seeds 1 and 2,
I ran the full scoring and evaluation pipeline on seed 0 alone, to catch bugs early.

- **Commands:** `python3 score.py --seed 0` (97 s), then `python3 evaluate.py --seeds 0`.
- **Outputs:** `results/pilot_seed0_metrics.json` and `results/pilot_seed0_{roc,hist_s1max,event_aligned,auc_bars}.png`.
- **What fired:** "B-diff-mean AUC on wrong-reflection = 0.497 < 0.5", from rule §6.4 ("any AUC
  < 0.5"). It is the only stop item. The checks for NaN, for identical real/fake scores, and for
  score differences before t* (leakage) were all clean.
- **Diagnosis: not a bug; the baseline is blind by construction.**
  - B-diff measures how much the picture changes between frames, which tracks only how fast
    things move.
  - A wrong reflection keeps the speed exactly. Fake and real speeds differ by at most
    8.9e-16 px/frame.
  - So B-diff-mean cannot tell the two apart. Its fake-minus-real difference averages −0.3%, and
    the fake scores higher in 45% of pairs. 0.497 is a coin flip, not an inversion.
  - B-diff does not depend on the trained model, so it will give the same 0.497 for every seed.
    **The same STOP will fire again at M4 unless Lakshit rules on it.**
- **Seed-0 numbers** (single seed, not the verdict). S1-max is the verdict detector; τ is fitted
  on val fakes (D4):

  | Fake | AUC | 95% CI | Hard negative | FAR at τ | 95% CI |
  |---|---|---|---|---|---|
  | teleport | 0.930 | [0.920, 0.938] | occlusion | 0.694 | [0.621, 0.763] |
  | vchange | 0.822 | [0.808, 0.836] | cut | 0.996 | [0.992, 0.999] |
  | jitter | 0.919 | [0.909, 0.929] | pan | 0.777 | [0.726, 0.812] |
  | wrongrefl | **0.639** | [0.626, 0.651] | ordinary (context) | 0.455 | [0.389, 0.499] |

  If seeds 1 and 2 look like seed 0, the pre-registered verdict will be **FAIL**: wrong
  reflection has AUC < 0.75, and velocity change is also below 0.90.
- **Secondary detectors (seed 0):**
  - S2-max (latent acceleration) is worse than S1-max on every fake: 0.893 / 0.617 / 0.785 / 0.519.
  - The non-learned centroid-acceleration baseline B-cent-mean *beats* S1-max on teleport
    (0.953) and jitter (0.976).
  - Every detector is at chance on wrong reflection (0.50–0.54), except S1-max at 0.64.
- **Why S1-max is weak, from the diagnostics:** the model *does* notice each event locally. At
  the event frame, the fake's error is higher than its paired real's in:
  - 99.7% of teleport pairs (t*);
  - 98.9% of velocity-change pairs (t*+1);
  - 82.5% of wrong-reflection pairs (t*+1).

  The per-sequence **max** dilutes this, because honest sequences have their own error peaks:
  - two-digit scenes have about 2× the error of one-digit scenes (median S1-max 0.0169 vs 0.0076);
  - honest bounces raise the error by about 50% (median per-frame 0.0100 at bounce frames vs
    0.0066 elsewhere).

  So a fake's event peak often doesn't stand out above an honest sequence's busiest moment.
  The pooled τ must catch 90% of fakes, including the weak wrong-reflection ones. That pushes τ
  low enough that 46% of ordinary honest sequences already exceed it.
- **Plain language:** the "goalkeeper" does flinch at every trick, at the right moment. But it
  also flinches whenever two digits are on screen or a ball honestly bounces off a wall. Judging
  a whole clip by its single biggest flinch can't separate a wrong bounce from an honest one. A
  pixel-change counter (B-diff) can't see a wrong bounce at all, because the ball keeps its
  speed. That is why the alarm fired, and it is expected, not a bug.
- **Decision needed from Lakshit** (I changed nothing, and no criterion has been touched):
  1. Accept the diagnosis that B-diff at 0.497 is chance-level blindness, not a bug, and let M3
     and M4 run to completion (≈ 1.6 h training + 5 min evaluation).
  2. Or say how the §6.4 bug-STOP should treat non-learned baselines from now on, for example
     "AUC < 0.5 on the learned detectors (S1/S2) stops; baselines are only flagged". That
     changes the protocol, not the criteria, but it is still your call.

### 2026-10-25 — M4: 3-seed evaluation → **PRE-REGISTERED VERDICT: FAIL**
- **Commands:** `python3 score.py --seed S` for S in 0, 1, 2 (seed 0's scores are from M2b, same
  weights), then `python3 evaluate.py`.
- **Inputs:** 3 core models, each passing Gate G-T: val MSE ratio to copy-last 0.262 / 0.247 / 0.224.
- **Outputs:** `results/metrics.json`, `results/{roc,hist_s1max,event_aligned,auc_bars}.png`.
- **Bug checks on the learned detectors S1 and S2** (NaN, identical scores, differences before t*,
  AUC < 0.5): all clean.
- **D9 flags** (baselines, not a STOP): B-diff-mean AUC on wrongrefl is 0.497 on every seed, as
  diagnosed in M2b.
- One automatic STOP fired on a *follow-up* detector (F1c). It does not touch the verdict
  detector. See §11.

**Verdict detector S1-max** (mean ± std over 3 seeds; bootstrap 95% CI, D8; τ fitted per seed on
the val fakes, D4):

| Fake | AUC | 95% CI | recall at τ |
|---|---|---|---|
| (a) teleport | 0.946 ± 0.013 | [0.938, 0.953] | 0.980 |
| (b) velocity change | 0.850 ± 0.022 | [0.836, 0.862] | 0.912 |
| (c) jitter | 0.936 ± 0.013 | [0.927, 0.944] | 0.976 |
| (d) wrong reflection | **0.663 ± 0.025** | [0.651, 0.675] | 0.705 |

| Hard negative | FAR at τ | 95% CI |
|---|---|---|
| (h1) occlusion | 0.635 ± 0.053 | [0.567, 0.706] |
| (h2) scene cut | 0.998 ± 0.001 | [0.996, 1.000] |
| (h3) camera pan | 0.778 ± 0.002 | [0.737, 0.817] |
| ordinary real (context, not a criterion) | 0.413 ± 0.038 | [0.358, 0.456] |

**Applying the §2 rules literally:**
- One fake type has AUC < 0.75: wrong reflection at 0.663, with its whole CI below 0.75.
- So the verdict is **FAIL**.
- Velocity change (0.850) is also below the 0.90 bar.
- All three hard negatives would also fail the 10% FAR bar.

**Secondary detectors** (do not affect the verdict; AUC mean over 3 seeds):

| Detector | teleport | vchange | jitter | wrongrefl | FAR occl. | FAR cut | FAR pan | FAR ordinary |
|---|---|---|---|---|---|---|---|---|
| **S1-max (verdict)** | 0.946 | 0.850 | 0.936 | 0.663 | 0.635 | 0.998 | 0.778 | 0.413 |
| S1-mean | 0.688 | 0.609 | 0.857 | 0.546 | 0.952 | 0.989 | 0.844 | 0.670 |
| S2-max (latent accel.) | 0.891 | 0.618 | 0.782 | 0.521 | 0.718 | 0.999 | 0.803 | 0.670 |
| S2-mean | 0.585 | 0.543 | 0.633 | 0.503 | 0.848 | 0.980 | 0.826 | 0.790 |
| B-diff-max | 0.634 | 0.548 | 0.600 | 0.508 | 0.973 | 0.994 | 0.849 | 0.811 |
| B-diff-mean | 0.515 | 0.511 | 0.515 | 0.497 ⚑ | 0.973 | 0.968 | 0.820 | 0.886 |
| B-cent-max | 0.904 | 0.615 | 0.781 | 0.515 | 0.764 | 0.998 | 0.779 | 0.736 |
| B-cent-mean | **0.953** | 0.704 | **0.976** | 0.519 | 0.706 | 0.998 | 0.775 | 0.620 |

⚑ = flagged under D9. Every detector's own τ is fitted on the val fakes using that same score (D12).

**Other numbers:**
- *Localization:* S1's peak frame is within 1 frame of the true event for 98.0% of teleports,
  85.9% of velocity changes and 69.7% of wrong reflections.
- *Paired win-rate at the event frame:* the fake's per-frame error beats its paired honest twin's
  in 99.8% of teleports (t*), 89.9% of jitters (t*), 99.0% of velocity changes (t*+1) and
  83.7% of wrong reflections (t*+1).
- *Honest-bounce surprise:* at honest bounce frames the model's error is 1.58× its error elsewhere
  (1.52 / 1.57 / 1.64 per seed).

**Against the expectations written before running (§7):**

| | Predicted | Measured |
|---|---|---|
| teleport AUC | ≈ 0.99 | 0.946 |
| vchange AUC | ≈ 0.95 | 0.850 |
| jitter AUC | ≈ 0.90 | 0.936 |
| wrongrefl AUC | 0.85–0.95 | **0.663** |
| occlusion FAR | ≤ 10% | **63.5%** |
| cut FAR | ≫ 10% | 99.8% ✓ |
| pan FAR | > 10% | 77.8% ✓ |
| verdict | PARTIAL | **FAIL** |

The two biggest surprises: wrong reflections are far harder than expected, and occlusion causes
false alarms.

**What it means, in plain language:**
- **The physics sense is real, but it's local.** Line each fake up with its honest twin at the
  moment of the trick, and the model is more surprised by the fake 84–100% of the time. The
  "goalkeeper" does flinch at every trick, at the right moment.
- **One flinch per clip is a poor judge.** The verdict rule takes the single biggest flinch in a
  clip. Honest clips have big flinches too:
  - two digits on screen roughly double the error;
  - an honest bounce raises it about 1.6×;
  - a heavy overlap raises it further.

  So a wrong bounce, which is just "a bounce, but at the wrong angle", hides among honest
  bounces (AUC 0.66). To catch 90% of fakes, the threshold has to sit so low that 41% of
  perfectly ordinary clips set it off.
- **"Acceleration" doesn't help; it hurts.** The raw latent-acceleration score S2 is worse than
  the learned error S1 on every fake: 0.891 vs 0.946, 0.618 vs 0.850, 0.782 vs 0.936,
  0.521 vs 0.663. Every honest bounce *is* an acceleration spike, so flagging acceleration flags
  honest physics. The doc-01 rule "fire when observed acceleration > τ" is falsified as stated.
  Whatever acceleration information helps is the part the learned predictor already uses.
- **A trivial baseline beats the learned model on two fakes.** B-cent-mean is the average
  acceleration of the picture's centre of brightness, with no learning at all. It beats S1-max on
  teleport (0.953 vs 0.946) and jitter (0.976 vs 0.936). On wrong reflection it is at chance
  (0.519). So for "jumpy" fakes the 105k-parameter model adds nothing over arithmetic. Its
  advantage is only on velocity change and wrong reflection, where it is still too weak.
- **Real-world discontinuities break it completely.** Scene cuts trigger 99.8% of the time and
  pans 77.8%, as predicted. Occlusion triggers 63.5%, which was not predicted.

**Bottom line:**
- The cheapest falsification test of the HOFAR premise **fails** under the pre-registered rules.
- A next-frame predictor trained on honest motion, judged by its largest per-clip error, can't
  reliably separate subtly broken physics (a wrong bounce angle, and to a lesser degree a velocity
  change) from honest physics. It also can't tell broken physics apart from ordinary editing and
  camera events.
- What survives: the per-moment surprise signal is genuine (84–100% paired win-rates). The failure
  is in how a clip is judged and in honest events looking surprising, which is what the
  exploratory follow-ups (§11) probe.

## 11. Post-hoc follow-ups (exploratory, designed after seeing seed-0)

**Status of everything in this section:** exploratory. None of it changes the core verdict
(§10 M4: FAIL). Each item's success line was fixed before it ran.

**Order disclosure:**
- The text of this section (variants, selection rule, success lines, predictions) was fixed in
  the plan Lakshit approved on 2026-10-25, after the seed-0 pilot and **before** seeds 1–2 were
  trained. D11 and D12 were added at that approval.
- It is pasted here unchanged.
- One deviation in order: `evaluate.py` already contained the three F1 detectors when the M4
  evaluation ran. So the M4 run computed F1a/b/c AUCs on the **existing** test set (the §10 M4
  table does not show them; they are in `results/metrics.json`) before this section was
  committed.
- The existing test set is, by design, the set the F1 selection uses. So nothing below was chosen
  using fresh-set data. But Lakshit should know that the selection-set numbers existed before
  this commit.

**Shared rules:**
- **Fresh test set:** every F-result uses a new test seed (`FRESH_TEST_SEED = 20261101`), the same
  generator and the same sizes. Digits still come from the MNIST-test pool, but every sequence is
  new.
- **τ (D4, D12):** fitted on the existing **val** fakes. Each score uses its own τ: the 10th
  percentile of *that same score* over the 1000 pooled val fakes, per model seed, applied unchanged
  on the test or fresh set.
- **Verdict bands:** the frozen §2 rules (AUC 0.90 / 0.75; FAR 10% at the val-fitted τ), applied to
  the stated score.
- **Bug-STOP:** the D9 AUC < 0.5 STOP covers the learned detectors, which include the F1 variants
  (they are built from S1).

### F1 — Self-normalized score
- **Question:** does judging each spike against the clip's *own* typical error remove the
  honest-clip clutter (two-digit scenes, honest bounces) that hurt S1-max?
- **Allowed inputs:** only what is available on unlabeled video, namely the per-frame S1 errors
  r_t for t = 3..19. No bounce times, digit counts, event frames or labels.
- **Variants (3, fixed):**
  - **F1a peak-ratio:** max_t r_t / median_t r_t.
  - **F1b causal z:** for t ≥ 6, z_t = (r_t − mean(r_3..r_{t−1})) / (std(r_3..r_{t−1}) +
    0.05·mean(r_3..r_{t−1})). Score = max_t z_t. It uses only past frames, so it works on
    streaming video.
  - **F1c robust z:** max_t (r_t − median_t r) / (1.4826·MAD_t(r) + 0.05·median_t r).
- **Selection rule:**
  - Use the existing test set and the 3 core models.
  - Pick the variant with the highest *minimum over the four fakes* of the seed-mean AUC.
  - If two are within 0.005, the simpler one wins, in the order a < c < b.
- **Confirmation:** run the chosen variant once on the fresh test set. **Only the fresh-set result
  counts.**
- **Success line:**
  - F1 **succeeds** if, on the fresh set, the chosen variant reaches seed-mean AUC ≥ 0.90 on all
    four fakes.
  - F1 is an **improvement** if its minimum-over-fakes AUC is ≥ 0.05 above S1-max on the same
    fresh set.
  - Otherwise it **does not help**.
  - The full frozen-criteria band, including hard-negative FARs, is reported either way.
- **Prediction:** fakes improve, especially wrongrefl and vchange. Cut FAR stays ≈ 100%, because a
  cut is still an enormous spike relative to the clip.

### F2 — Capacity
- **Question:** does a 4× model (encoder 32/64, 64 hidden channels, ~419k parameters) find honest
  bounces less surprising and wrong reflections easier to spot?
- **Training:**
  - Seed 0 first, with the same data and optimizer. Validate every 500 steps on the val reals.
  - Stop when the best val MSE has not improved by ≥ 1% (relative) for 4 validations in a row,
    with at least 6000 steps and at most 12000.
  - Use the weights at the stopping step.
- **Weights:** stored as fp16, so they stay < 1 MB (≈ 0.84 MB). Scoring uses the fp16-rounded
  weights, so the committed file reproduces the numbers exactly (D10).
- **Measures, all on the fresh set:**
  - wrongrefl AUC (S1-max);
  - honest-bounce surprise: the median per-frame S1 at honest bounce frames divided by the median
    at non-bounce frames, on real_bounce. Bounce times are used *only* for this diagnostic, never
    in a score;
  - the F1 score, also reported.
- **Success line ("clearly helps"):** both of these must hold:
  - big seed-0 wrongrefl AUC ≥ (core 3-seed mean on the fresh set) + 0.05;
  - honest-bounce surprise ratio ≤ 0.8 × the core 3-seed mean ratio.

  If both hold, train big seeds 1 and 2 and report the frozen-criteria band over 3 seeds.
  Otherwise report seed 0 alone, labelled as a single seed.
- **Prediction:** the bounce surprise drops somewhat; wrongrefl AUC rises but stays < 0.90.

### F3 — Textured background (D6)
- **Scene:** one fixed low-contrast texture, used for every sequence in train, val and test.
  - Gaussian-smoothed noise (σ = 4 px) on a 160×160 world, scaled to [0, 0.2] (D11).
  - The camera shows the central 64×64, with a 48 px margin for pans.
  - Digits are composited over the texture with the same alpha rule.
  - A pan moves the camera window, so the texture and the digits shift together and no black edges
    appear.
  - A cut keeps the same background, since the texture is fixed.
- **Training:** 3 seeds, 6000 steps each, same protocol and gates.
- **Test data:** the core test seed with textured rendering (all new frames). τ comes from the
  textured val fakes.
- **Pre-specified score:** **S1-max** (the frozen verdict detector), so the result compares directly
  with the core verdict. The F1 variant is secondary.
- **Success line:** report the frozen band. "Texture helps pan" means pan FAR at τ ≤ 10%.
- **Prediction:** pan FAR *rises*, because the model has no camera-motion compensation and a moving
  texture changes every pixel. Occlusion is roughly unchanged.

**Order:** F1, then F2, then F3. Commit after each.

**Decisions recorded with this section:** D10 (F2 fp16 weights), D11 (F3 world 160 px, pan never
leaves the texture, G-D assertion), D12 (one τ per score, fitted on val fakes). All three are also
in §9.

### §11 live log

#### 2026-10-25 — F1 blocked: automatic bug-STOP on F1c (diagnosed as by-construction; waiting for Lakshit)
- **What fired:** the M4 run computed the F1 variants on the existing test set (see the order
  disclosure above). F1c-max (robust z) scored jitter AUC **0.407 / 0.381 / 0.360** (seeds
  0 / 1 / 2). Under D9 plus §11 the F1 variants count as learned detectors, so AUC < 0.5 is a
  STOP. No other STOP fired. S1 and S2 are clean.
- **Diagnosis: not a bug; it is how self-normalization behaves on a *sustained* fake.**
  - Jitter lasts from t* to the end of the clip, covering 59% of the scoring window on average.
  - It therefore raises the clip's own median error (in 99.1–99.5% of pairs) and its MAD (in
    97.9–98.5% of pairs). The raw peak S1 is still higher than the honest twin's in 98.6–99.5% of
    pairs.
  - Dividing by the clip's own (now inflated) typical error makes the jittered clip look *less*
    spiky than an honest clip with one isolated bounce.
  - Split by how much of the clip is jittered: F1c's AUC is 0.63–0.65 when jitter starts late
    (t* ≥ 12, few frames) and 0.22–0.29 when it starts early (t* < 12, most of the clip).
  - Plain language: if the "goalkeeper" grades each flinch against its own average in that clip,
    a clip that is shaky from start to finish teaches it that shaking is normal.
- **Existing-test-set F1 numbers** (seed-mean AUC teleport / vchange / jitter / wrongrefl;
  min-over-fakes in brackets):
  - F1a: 0.899 / 0.805 / 0.674 / 0.666 [0.666]
  - F1b: 0.912 / 0.828 / 0.808 / 0.674 [0.674]
  - F1c: 0.869 / 0.773 / 0.383 / 0.649 [0.383]

  The pre-registered selection rule has **not** been run, and the fresh set has **not** been built
  or scored.
- **Decision needed from Lakshit:**
  1. Accept the diagnosis and let F1 proceed as pre-registered (select with the rule, then confirm
     once on the fresh set), with F1c's sub-0.5 jitter AUC flagged instead of stopping.
  2. Or rule otherwise.

  F2 and F3 are queued after F1 and nothing has run for them.
