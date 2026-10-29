"""rPPG branch: interface + quality gate skeleton (v0.1 NOT_AVAILABLE).

Lit-map guidance is binding here: rPPG is a QUALITY-GATED OPTIONAL branch,
never a headline. Known constraints from the repo's rppG study doc that the
gate must enforce before any pulse claim is allowed into a packet:

- 10 s at 30 fps minimum (short sessions resolve only about 6 bpm),
- modern face swaps copy the source pulse, so pulse presence alone proves
  nothing; only low inter-patch COHERENCE is evidence, and ensemble-only,
- compression and low light destroy the signal; quality gate first,
- fairness: must be tested on Fitzpatrick V-VI before any BFSI claim,
- never quote legacy 96% numbers.

v0.1 ships the contract and the refusal path: the branch reports
NOT_AVAILABLE with reasons, and fusion never lets rPPG absence lower a
verdict. The implementation (MediaPipe landmarks -> skin ROIs -> green
channel means -> 0.7-3.0 Hz bandpass -> rFFT -> inter-patch coherence)
lands in v0.2 behind the same run() signature.
"""

from __future__ import annotations

from .schema import BranchOutput


class RppgBranch:
    REQUIRED_MIN_FRAMES = 300  # 10 s at 30 fps
    REQUIRED_FPS = 30.0

    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self.name = "rppg_gate"

    def run(self, n_frames: int, fps: float) -> BranchOutput:
        if not self.enabled:
            return BranchOutput(
                branch=self.name,
                status="not_available",
                summary={"reason": "disabled in config"},
            )
        reasons = []
        if n_frames < self.REQUIRED_MIN_FRAMES:
            reasons.append(
                f"only {n_frames} frames; need >= {self.REQUIRED_MIN_FRAMES} "
                f"(10 s at 30 fps)"
            )
        if fps < self.REQUIRED_FPS * 0.9:
            reasons.append(f"fps {fps:.1f} below {self.REQUIRED_FPS}")
        if reasons:
            return BranchOutput(
                branch=self.name, status="not_available",
                summary={"reasons": reasons},
            )
        return BranchOutput(
            branch=self.name,
            status="not_available",
            summary={"reason": ["rppg coherence implementation lands in v0.2"]},
        )
