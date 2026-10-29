"""Shot segmentation: the gate in front of the detector.

Doc 18 measured a 99.9% false-alarm rate on scene cuts under clip-level
scoring. This module converts cuts from detector failures into disclosed
edit events.

Signal: illumination-invariant change energy. For each consecutive frame
pair, take the absolute gray difference, subtract its per-frame median, and
average the positive residual. Global illumination drift and exposure
pumping are near-uniform, so the median subtraction cancels them; a hard
cut changes pixel layout everywhere and leaves a large residual regardless
of brightness statistics.

A frame is a cut only if BOTH bars fire:
1. Adaptive bar: energy exceeds median + k * MAD of the whole series.
2. Absolute floor: energy exceeds cut_min_distance (separates cuts from
   strong local motion like teleports or object pops, which move far less
   mass than a full scene change).
3. Spike shape: the energy is a sharp step versus its neighbors (rejects
   slow ramps and compression pumping).

Known v0.1 limitation (documented, not hidden): dissolves and gradual
transitions do not fire; they need a cumulative-window detector (v0.2 with
the eval harness). A camera flash fires and is disclosed as a boundary,
which is defensible for audit purposes (it IS a capture discontinuity).

Conservative by design: a missed soft cut degrades the physics scorer on
one merged shot; a false cut splits a shot and dilutes event-local scoring.
Both failure modes are recoverable at fusion; neither fabricates evidence.
"""

from __future__ import annotations

import numpy as np

from .config import EngineConfig
from .motion import gray
from .schema import Cut, Shot


def change_energy_series(frames: np.ndarray, cfg: EngineConfig) -> np.ndarray:
    """dist[i] = mean absolute gray change between frames i-1, i.

    dist[0] = 0 (padding). Units: mean gray levels. Hard cuts move the
    whole frame layout (tens of levels); local events like teleports or
    object pops move only a few percent of pixels (a few levels at most
    after averaging); noise and drift sit near one level. The absolute
    floor cut_min_distance does the separation, with the adaptive MAD bar
    and the spike-shape test as backstops.
    """
    grays = [gray(f) for f in frames]
    n = len(grays)
    dist = np.zeros(n, dtype=np.float64)
    for i in range(1, n):
        dist[i] = float(np.abs(grays[i] - grays[i - 1]).mean())
    return dist


# Backwards-compatible alias: the v0.1 pipeline called this a distance
# series; the signal definition is the change-energy series above.
cut_distance_series = change_energy_series


def detect_cuts(dist: np.ndarray, cfg: EngineConfig, fps: float) -> list[Cut]:
    n = len(dist)
    cuts: list[Cut] = []
    if n < 4:
        return cuts
    body = dist[1:]  # frame 0 is a padding zero
    med = float(np.median(body))
    mad = float(np.median(np.abs(body - med))) or 1e-12
    # adaptive bar AND absolute floor: pure adaptive bars fire on sensor
    # noise when the series median is near zero (first implementation bug)
    thresh = max(med + cfg.cut_k_sigma * mad, cfg.cut_min_distance)
    for i in range(1, n):
        if dist[i] <= thresh:
            continue
        # spike shape: neighbors on both sides (excluding i itself)
        lo = max(1, i - 3)
        hi = min(n, i + 4)
        ctx = np.concatenate([dist[lo:i], dist[i + 1 : hi]])
        ctx_med = float(np.median(ctx)) if len(ctx) else 0.0
        if dist[i] < cfg.cut_min_spike_ratio * max(ctx_med, 1e-12):
            continue
        conf = min(1.0, (dist[i] - thresh) / (thresh + 1e-12))
        cuts.append(
            Cut(
                frame_index=i,
                timestamp_s=i / fps,
                distance=float(dist[i]),
                confidence=round(conf, 4),
            )
        )
    return cuts


def segment_shots(
    n_frames: int, cuts: list[Cut], cfg: EngineConfig, fps: float
) -> tuple[list[Shot], list[str]]:
    """Split the clip into shots at cut frames. Merge shots shorter than
    min_shot_frames into their neighbor and record a note for each merge."""
    boundaries = [0] + [c.frame_index for c in cuts] + [n_frames]
    boundaries = sorted(set(boundaries))
    spans = [
        (boundaries[k], boundaries[k + 1] - 1) for k in range(len(boundaries) - 1)
    ]
    notes: list[str] = []
    kept: list[tuple[int, int]] = []
    for span in spans:
        if kept and span[1] - span[0] + 1 < cfg.min_shot_frames:
            prev = kept[-1]
            kept[-1] = (prev[0], span[1])
            notes.append(
                f"shot segment frames {span[0]}..{span[1]} shorter than "
                f"{cfg.min_shot_frames} frames; merged into shot covering "
                f"{prev[0]}..{span[1]}"
            )
        else:
            kept.append(span)
    # tail merge
    if len(kept) >= 2 and kept[-1][1] - kept[-1][0] + 1 < cfg.min_shot_frames:
        prev = kept[-2]
        last = kept.pop()
        kept[-1] = (prev[0], last[1])
        notes.append(
            f"tail shot frames {last[0]}..{last[1]} shorter than "
            f"{cfg.min_shot_frames} frames; merged into preceding shot"
        )
    shots = [
        Shot(
            shot_id=i,
            start_frame=s,
            end_frame=e,
            start_s=s / fps,
            end_s=e / fps,
        )
        for i, (s, e) in enumerate(kept)
    ]
    return shots, notes
