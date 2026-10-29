# 5_verdict_engine: RuaKuv verdict engine v0.1

Line A, Layer 1 (Origin & Integrity) engine: video in, VerdictPacket (JSON) out.
This is the module that turns the team's measured findings (docs 10, 13, 14, 17
to 21) into the architecture those findings imply.

## Pipeline

    frames -> shot segmentation -> per-shot event-local physics -> fusion -> VerdictPacket

- `verdict_engine/schema.py`: verdict-packet schema v0.1. The Layer 4 audit
  packet (verdicts + confidence + methodology + analyst sign-off + BSA s.63
  court format) consumes this structure verbatim. Fields are contract:
  every threshold travels in `methodology`, uncertainty is explicit, and
  `analyst_signoff` is null until a human fills it. The engine can never
  certify alone.
- `verdict_engine/shots.py`: illumination-tolerant hard-cut detector (mean
  gray change energy, adaptive MAD bar + absolute floor + spike-shape test).
  Cuts become DISCLOSED edit events, never detector inputs.
- `verdict_engine/motion.py`: per-shot, event-local physics scoring on a
  block-distribution flow signal (details in the module docstring; every
  design rule cites a measured failure that motivated it).
- `verdict_engine/rppg.py`: gated optional branch, NOT_AVAILABLE in v0.1
  with refusal reasons. Never a headline (lit-map guidance).
- `verdict_engine/backbone.py`: feature-extractor interface for the
  Vision-RWKV-Tiny pipeline (cosine 0.9968 INT16/INT8 on Hexagon v81). The
  learned surprise predictor consumes it in v0.2.
- `verdict_engine/fusion.py`: three-class verdict taxonomy.
- `verdict_engine/pipeline.py`: `audit_frames()` (pure NumPy) and
  `audit_video()` (OpenCV adapter).

## The three-class taxonomy (doc 18 resolution)

1. `authentic_capture`: no cuts, every scored shot internally consistent.
2. `real_edited`: cuts present, every scored shot consistent; cut
   timestamps disclosed. Edit detection is a product feature, not an alarm.
3. `contains_generated_segment`: physics violation INSIDE a continuous
   shot; frame range + confidence reported.
4. `inconclusive`: quality gates failed. Never fakes confidence.

## Design rules baked in from measured results

- Shot segmentation gates the detector (doc 18: 99.9% cut FAR under
  clip-level scoring).
- Event-local scoring, not clip-max (doc 18 pre-registration FAIL at AUC
  0.663 for clip-max judging).
- Noise floors are estimated from clean context OUTSIDE all candidate
  runs, shared across the shot: a sustained anomaly can never inflate its
  own normalizer (the F1c trap), and per-run refit is forbidden (it lets an
  anomaly region supply the floor for its neighbors).
- Two-bar audit rule: short events must be dramatic (teleport-scale) to be
  reported; sustained events need only be consistent (jitter-scale).
  Short-but-subtle evidence is dropped with an explanatory note. This is
  the publish-your-rules guardrail in code form.
- v0.1 confidence caps: 0.85 authentic (classical-only absence of
  evidence), 0.9 real_edited, 0.95 generated-segment. Every cap is in
  `config.py` and travels in the packet's methodology.

## Calibration status (read before using)

Thresholds are calibrated on the synthetic suite in `tests/test_engine.py`
(smooth, pan, hard cut, teleport, iid jitter, short clip; anti-aliased
rendering, sensor noise, exposure drift). The suite passes 8/8,
deterministically. Real-video calibration (DFDC-class data, compression,
low light, multiple objects, camera shake) is the v0.2 eval-harness work
item and MUST precede any customer-facing packet. The packet itself says
so: `methodology.calibration`.

Known v0.1 limitations (documented, not hidden):
- Dissolves and gradual transitions are not detected as cuts.
- A camera flash is disclosed as a cut boundary (defensible: it is a capture
  discontinuity).
- Perfectly alternating symmetric jitter is structurally invisible to flow
  features (real generator jitter is iid per-frame, which is detectable).
- Single moving object calibration; multi-object scenes pending eval.
- The classical signal is a v0.1 stopgap: doc 18 showed learned predictors
  with proper scoring architecture are the real detector. The learned
  surprise head lands in v0.2 behind the same interface.

## Run

    cd 5_verdict_engine
    python tests/test_engine.py          # synthetic acceptance suite (NumPy only)
    python -c "from verdict_engine import audit_video; print(audit_video('clip.mp4').to_json())"

Optional dependencies (lazy imports): OpenCV for `audit_video`, onnxruntime
for `HostOnnxRunner`. The core engine and the test suite need NumPy only.

## Next steps (v0.2)

1. Eval harness: real-data thresholds under the VidAudit six-control
   protocol, TPR@0.1%FPR reporting (doc 19 format), benchmark vs SPLIT.
2. Learned surprise predictor on the Vision-RWKV feature pipeline, plugged
   in as a second physics branch.
3. rPPG coherence implementation behind the existing gate.
4. On-device runner (SNPE-HTP raw tensors, MLEE prototype route) as a third
   backbone implementation of the same extract() signature.
