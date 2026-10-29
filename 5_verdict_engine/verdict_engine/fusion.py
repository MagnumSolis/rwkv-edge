"""Three-class verdict fusion.

Taxonomy (doc 18 resolution, Oct 25 discussion):

(a) no cuts, every scored shot internally consistent
    -> authentic_capture
(b) cuts present, every scored shot internally consistent
    -> real_edited, cut timestamps disclosed
(c) a physics violation INSIDE a continuous shot
    -> contains_generated_segment, frame range reported
(?) quality gates failed
    -> inconclusive

Confidence policy is deliberately conservative and every cap is documented
in the packet: v0.1 physics is classical-only, so authentic_capture is
capped at 0.85 (the absence of a classical discontinuity is weak evidence
of authenticity; the learned branches that would strengthen it land in
v0.2). real_edited confidence rides the cut detector's margin.
contains_generated_segment confidence comes from the finding's peak z via
the motion module. INCONCLUSIVE never carries fake confidence.
"""

from __future__ import annotations

from .config import EngineConfig
from .schema import BranchStatus, ClipVerdict, SegmentFinding


def fuse(
    cuts: int,
    findings: list[SegmentFinding],
    scored_shots: int,
    cut_confidences: list[float],
    quality_ok: bool,
    quality_notes: list[str],
    cfg: EngineConfig,
) -> tuple[ClipVerdict, float, list[str]]:
    notes: list[str] = []
    notes.extend(quality_notes)

    if not quality_ok:
        return ClipVerdict.INCONCLUSIVE, 0.0, notes

    if scored_shots == 0:
        notes.append("no shot reached the minimum scorability gate; evidence insufficient")
        return ClipVerdict.INCONCLUSIVE, 0.0, notes

    if findings:
        best = max(findings, key=lambda f: f.confidence)
        verdict = ClipVerdict.CONTAINS_GENERATED_SEGMENT
        # cap below certainty: single classical branch in v0.1
        conf = min(0.95, best.confidence)
        if len(findings) > 1:
            notes.append(f"{len(findings)} separate violations found; strongest reported")
        return verdict, round(conf, 4), notes

    if cuts > 0:
        conf = min(cfg.real_edited_cap, max(cut_confidences, default=0.5))
        return ClipVerdict.REAL_EDITED, round(conf, 4), notes

    # authentic: margin-based but capped; classical absence of evidence
    conf = cfg.authentic_cap
    notes.append(
        "v0.1 classical physics only; authenticity is bounded by the "
        "absence of centroid discontinuities and is not a learned-model verdict"
    )
    return ClipVerdict.AUTHENTIC_CAPTURE, round(conf, 4), notes


def branch_outputs_with_status() -> dict[str, BranchStatus]:
    return {s.name: s for s in BranchStatus}
