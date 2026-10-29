"""End-to-end pipeline: frames -> VerdictPacket.

audit_frames(): engine entry point for an in-memory frame stream
(list/array of HxWxC uint8 or float frames). Everything downstream is pure
NumPy, so the whole engine runs on a laptop CPU today and on the Android
harness tomorrow with the same code path.

audit_video(): convenience adapter that decodes with OpenCV (lazy import),
computes the evidence hash over the decoded stream, and calls audit_frames.
"""

from __future__ import annotations

from dataclasses import asdict

import numpy as np

from .config import EngineConfig
from .fusion import fuse
from .motion import detect_events, surprise_series
from .rppg import RppgBranch
from .schema import (
    ENGINE_VERSION,
    VerdictPacket,
    frames_sha256,
    now_iso,
)
from .shots import cut_distance_series, detect_cuts, segment_shots


def audit_frames(
    frames,
    fps: float,
    video_ref: str = "<memory>",
    config: EngineConfig | None = None,
    rppg: RppgBranch | None = None,
    backbone=None,
) -> VerdictPacket:
    cfg = config or EngineConfig()
    rppg = rppg or RppgBranch()

    arr = np.asarray(list(frames))
    if arr.ndim == 3:
        arr = arr[..., None]
    n = arr.shape[0]
    notes: list[str] = []

    # ---------- quality gate ----------
    quality_ok = n >= cfg.min_frames_total and fps > 0
    if fps <= 0:
        notes.append(f"invalid fps {fps}")
    if n < cfg.min_frames_total:
        notes.append(
            f"{n} frames below minimum {cfg.min_frames_total} for a verdict"
        )

    # ---------- shot segmentation ----------
    dist = cut_distance_series(arr, cfg)
    cuts = detect_cuts(dist, cfg, fps)
    shots, shot_notes = segment_shots(n, cuts, cfg, fps)
    notes.extend(shot_notes)

    # ---------- per-shot physics ----------
    # surprise is computed WITHIN each shot: across a cut boundary the
    # centroid jump belongs to the (disclosed) cut, not to physics
    surprise = np.zeros(n, dtype=np.float64)
    for shot in shots:
        sub = arr[shot.start_frame : shot.end_frame + 1]
        s = surprise_series(sub, cfg)
        surprise[shot.start_frame : shot.end_frame + 1] = s
    findings = []
    all_moments = {}
    for shot in shots:
        moments, shot_findings, ev_notes = detect_events(
            surprise, (shot.start_frame, shot.end_frame), cfg
        )
        notes.extend(ev_notes)
        for f in shot_findings:
            f.shot_id = shot.shot_id
        findings.extend(shot_findings)
        all_moments[shot.shot_id] = moments

    scored = [s for s in shots if s.end_frame - s.start_frame + 1 >= cfg.min_frames_per_shot]

    # ---------- fusion ----------
    verdict, confidence, fuse_notes = fuse(
        cuts=len(cuts),
        findings=findings,
        scored_shots=len(scored),
        cut_confidences=[c.confidence for c in cuts],
        quality_ok=quality_ok,
        quality_notes=[],
        cfg=cfg,
    )
    notes.extend(fuse_notes)

    # ---------- branch bookkeeping ----------
    rppg_out = rppg.run(n, fps)
    backbone_out = (
        backbone.branch_output() if hasattr(backbone, "branch_output") else None
    )
    branches = [
        asdict(
            _branch(
                "shot_segmentation",
                "ok",
                {"cuts": len(cuts), "shots": len(shots), "method": "illumination-invariant change energy + spike-shape"},
            )
        ),
        asdict(
            _branch(
                "physics",
                "ok" if scored else "quality_gate_failed",
                {
                    "signal": "diff-centroid displacement, EMA-predicted surprise",
                    "events": len(findings),
                    "shots_scored": len(scored),
                },
            )
        ),
        asdict(rppg_out),
    ]
    if backbone_out is not None:
        branches.append(asdict(backbone_out))

    packet = VerdictPacket(
        video_ref=video_ref,
        fps=float(fps),
        n_frames=int(n),
        sha256_frames=frames_sha256(arr),
        verdict=verdict.value,
        confidence=float(confidence),
        cuts=[asdict(c) for c in cuts],
        shots=[asdict(s) for s in shots],
        findings=[asdict(f) for f in findings],
        branches=branches,
        methodology={
            "config": cfg.methodology(),
            "schema_version": VerdictPacket.__dataclass_fields__["schema_version"].default,
            "engine_version": ENGINE_VERSION,
            "taxonomy": ["authentic_capture", "real_edited", "contains_generated_segment", "inconclusive"],
            "calibration": "none yet; thresholds set on synthetic scenarios, DFDC-class eval pending",
        },
        notes=notes,
        created_at=now_iso(),
    )
    return packet


def audit_video(
    path: str,
    config: EngineConfig | None = None,
    **kwargs,
) -> VerdictPacket:
    import cv2  # lazy: optional dependency

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    return audit_frames(frames, fps=fps, video_ref=path, config=config, **kwargs)


def _branch(name: str, status: str, summary: dict):
    from .schema import BranchOutput

    return BranchOutput(branch=name, status=status, summary=summary)
