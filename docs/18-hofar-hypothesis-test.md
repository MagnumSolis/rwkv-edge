# 18. HOFAR Hypothesis Test — can a physics-trained predictor tell broken motion from real motion?

**Owner:** Lakshit Tanwar (with Claude Code). **Branch:** `lakshit/hofar-hypothesis-test`.
**Started:** 2026-10-24. **Roadmap:** Stage 5 (cheapest falsification of the doc-01 core hypothesis).
**Code:** `3_sop_physics_engine/hypothesis_test/`. **Artifacts (not in git):** `~/hofar-work/`.

## Status

| Milestone | What | Status |
|---|---|---|
| M0 | This doc (pre-registration) + RESUME.md | DONE 2026-10-24 |
| M1 | Data generator + Gate G-D + gallery | TODO |
| M2 | Seed 0 trained + Gate G-T + weights committed | TODO |
| M3 | Seeds 1, 2 trained + Gate G-T + weights committed | TODO |
| M4 | Scoring, evaluation, verdict, plots | TODO |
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
   - any AUC < 0.5;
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
| Training: 6000 steps × 0.42 s ≈ 42 min per seed | 5 chunks of ≤ 1300 steps (~9 min each). The script stops itself at 9.5 min and saves model + optimizer + step + RNG |
| 3 seeds | 15 chunks ≈ 2.1 h |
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

## 10. Live log

Each entry gives the date, command, settings, numbers, and a plain-language meaning.

### 2026-10-24 — M0: pre-registration
- Environment: torch 2.14.1+cpu, scikit-learn 1.9.1, matplotlib 3.11.2, numpy 2.5.3,
  scipy 1.18.1, 4 CPU threads, no GPU.
- Speed benchmark: 0.42 s per training step at the planned size; a 4× larger variant ran at
  1.13 s/step, which is too slow for the budget.
- This document was committed **before** any data was generated or any model was trained.
