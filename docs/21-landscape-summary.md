# 21 — Landscape summary: where we are crowded, where we are open

Branch `lakshit/literature-map`, 2026-10-25. Built on doc 19 (270-paper abstract map) and doc 20
(full-text cards for the top 30: A1-A10 in depth, B1-B20 shorter). Our approach, for reference:
**on-device Vision-RWKV-Tiny (quantized, Hexagon v81 NPU, doc 17) + feature-trajectory physics +
rPPG ensemble.**

**Evidence tags.** **[FT]** = rests on full-text reading (doc 20). **[ABS]** = rests partly on
abstract-level evidence (doc 19) or on papers we only know through citations. Every "nobody has
done X" statement is bounded by our search: 270 abstracts plus 30 full texts. It is not proof of
absence.

## 1. Where we are crowded (do not claim these)

| Claim we can NOT make | Who already owns it | Tag |
|---|---|---|
| "Feature-trajectory geometry (curvature, step size, roughness) in a frozen encoder detects AI video" | ReStraV (A1, DINOv2 curvature), D3 (A2, second-order differences), SPLIT (A4, patch roughness, training-free, best at 0.1% FPR), ATSS (B15, self-similarity), VidAudit XSFF (B7) | FT |
| "Physics / motion consistency detects AI video" | MotionPhys (A5, optical-flow jerk/curvature), NSG-VD (A3, continuity equation), Aletheia (B14, flow curl) | FT |
| "Deepfakes lack a heartbeat / rPPG detects deepfakes" | DeepFakesON-Phys (B6), PulseGuard (B1), rPPG+DCT (B2), co-attention rPPG+behaviour (B3), UMCL (B5) | FT |
| "rPPG + motion/landmark ensemble" (faces) | B3, B5, B14 | FT |
| "First on-device / quantized deepfake detector" | DeFakeQ (A7, Android phone, image-level) | FT |
| "First quantized Vision-RWKV" | RWKVQuant (B10, VRWKV-T 75.1 → 70.4 at ~3.3 bits/weight, weights only, GPU) | FT |
| "First RWKV / recurrent model in forensics or AI-video detection" | MG-RWKV (A9), EfficientIML (A10), DeMamba (B16, Mamba AIGV detector) | FT |

Main lesson: **the signal families we planned to use are all published.** The trajectory pillar is
the most crowded (three HIGH threats: ReStraV, D3, SPLIT). SPLIT is the strongest: training-free,
encoder-agnostic (MobileNet-v3 still works), patch-level, evaluated at strict FPR with cross-real
calibration.

## 2. Where we are open (gaps seen in the full texts)

1. **No measured NPU deployment of any video detector.** DeFakeQ is image-only and does not name
   the phone, SoC or runtime; D3/SPLIT test a MobileNet encoder but report no device; LADDER gives
   CPU speed only; DeMamba, ATSS, ReStraV and NSG-VD are GPU-only. [FT]
2. **Integer activations for RWKV/SSM vision models on real accelerators are unsolved in print.**
   RWKVQuant keeps activations in FP16; naive static W8A8 collapses Vim-T 76.1 → 37.4 (MambaQuant,
   B12) and FEMBA 81% → 55% accuracy (B13); Quamba (B11) finds the recurrence input is the most
   sensitive tensor. None run on an NPU. [FT]
3. **Robustness controls are rarely run on trajectory detectors.** No paper among the 30 injects
   scene cuts or camera shake (SPLIT names them as failure modes, MotionPhys ignores camera motion,
   ReStraV only counts cuts). Codec re-encoding is missing from ReStraV, SPLIT, MotionPhys and ATSS.
   VidAudit (B7) shows no paper of 20 surveyed applies all six controls, and none runs a
   real-vs-real probe. [FT]
4. **Trajectory detectors break on 2025 generators.** ReStraV drops to 0.678 AUC on AIGVDBench (0.195
   on Open-Sora); ATSS drops on Sora and StreamingT2V. Detectors that hold up across generators are
   still an open problem. [FT]
5. **Nobody fuses trajectory and physiological cues for AI-generated (often faceless) video.**
   Every rPPG paper is face-only. Deepfake-Eval-2024 (B20) shows non-facial and mixed-face fakes
   cut accuracy by 17-31% in the wild. [FT for the 30 read; ABS for absence across the field]
6. **rPPG evaluation is weak.** There is a frame-rate confound (rPPG+DCT, B2; LADDER, A8); rPPG
   networks hallucinate pulses on non-face video and score at chance on DFDC (B4); identity-preserving
   generators keep a plausible pulse (IP-LAP ≈ 0.69 AUC, B1). [FT]

## 3. The three most defensible novelty claims

**Claim 1: the first measured, integer, on-NPU deployment of a recurrent video backbone for
AI-generated-video detection, including a characterised fix for the WKV-path activation problem.**
Defensibility: **highest**. This depends on doc 17 actually delivering a working W8A16/INT8 model
with device-measured accuracy.
- Supported by: DeFakeQ (A7, image-only, unnamed device), RWKVQuant (B10, weights only, GPU),
  MambaQuant / Quamba / FEMBA (B11-B13, collapse under naive PTQ, not NPU and not video), DeMamba
  (B16, server recurrent detector), LADDER (A8, CPU only), D3 / SPLIT (A2/A4, small encoders but no
  device).
- Tag: **[FT]**. Risk: there may be a hardware vendor paper or demo outside arXiv. We did not
  search the IEEE/ACM venues.

**Claim 2: trajectory statistics computed in streaming form by the recurrent state, validated under
the full VidAudit protocol plus stress tests that prior trajectory work skipped.** Those tests are
scene cuts, camera motion, H.264 re-encoding, frame-rate matching, cross-real threshold transfer and
TPR at 0.1% FPR.
- The signal itself is not new. The claim is (a) a constant-memory per-frame streaming formulation
  suited to a phone and (b) the first trajectory detector shown to survive these confounds.
- Defensibility: **medium-high**. It must beat SPLIT at 0.1% FPR on the same benchmarks, or show
  that SPLIT fails the stress tests where ours holds.
- Supported by: ReStraV (A1, no robustness tests, 66% actual FPR cross-real), SPLIT (A4, no cut or
  shake tests, no codec), D3 (A2, ~0 recall at 0.1% FPR), MotionPhys (A5, camera motion ignored),
  ATSS (B15), VidAudit (B7, protocol, and ReStraV 0.678 on AIGVDBench), H.264 MVs (B17, near-free
  motion channel we can add).
- Tag: **[FT]** for the gaps. **[ABS]** for "no streaming/recurrent trajectory formulation
  exists", which rests on doc 19's abstracts.

**Claim 3: a quality-gated physiological branch inside an AI-video detector.** The branch fires
only when a face with a trustworthy pulse signal is present. It is fused with trajectory cues and
evaluated with frame-rate and hallucination controls, on faceless as well as face content.
- Defensibility: **medium**. rPPG + motion fusion exists for face deepfakes (B3, B5, B14). Our
  novelty is (a) the AI-video setting, (b) gating on signal quality rather than trusting heart
  rate, a lesson from B4, and (c) showing where rPPG helps and where it does not (B1: per-generator
  AUC from 0.985 down to 0.69).
- Supported by: PulseGuard (B1), rPPG+DCT (B2), co-attention (B3), Hallucinated Heartbeats (B4),
  UMCL (B5), DeepFakesON-Phys (B6), Aletheia (B14), LADDER (A8), Deepfake-Eval-2024 (B20).
- Tag: **[FT]** for the face-only state of the art. **[ABS]** for "no rPPG + trajectory fusion
  for AI-generated video", which rests on doc 19's abstracts. Also not yet read in full: D'Amelio
  et al. 2023, "a cautionary note" on rPPG for deepfakes, known only via citation.

## 4. What this means for the plan

- Lead with Claim 1. It is the one competitors are furthest from, and doc 17 is already on it.
- Benchmark the trajectory pillar against **SPLIT and WaveRep**, not only ReStraV and D3. WaveRep
  (VidAudit's best: OOD 0.996, TPR 0.82 at 0.1% FPR) is not in doc 19 and needs a full read. [ABS]
- Adopt VidAudit's six controls and TPR at 0.1% FPR as the default report format from day one.
- Treat rPPG as an optional, gated branch. Do not make it a headline claim.

**Correction carried from doc 20:** doc 19 tagged RWKVQuant as "language model, not vision". The
full text includes Vision-RWKV-T/S results (B10).
