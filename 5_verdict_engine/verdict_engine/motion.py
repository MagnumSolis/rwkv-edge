"""Per-shot, event-local physics scoring.

Signal (v0.1, deliberately classical): block-distribution velocity residual.

The motion mass (gray changes above the noise/drift threshold, frame border
excluded) is pooled onto a coarse grid with bilinear (triangle-kernel)
interpolation, giving a normalized spatial distribution v_t. The scored
quantity is the residual between the frame-to-frame DISTRIBUTION CHANGE
and an EMA prediction of that change:

    surprise_t = || (v_t - v_{t-1}) - EMA_{t-1}(v_t - v_{t-1}) ||_2

Why distribution-change and not a single centroid: a centroid of the diff
image is the MIDPOINT of old and new object positions, so alternating
jitter (+/-6 px every frame) averages out at the midpoint and reads as
perfectly smooth motion (measured: absorbed after 2 frames). A block
distribution keeps the spatial separation: alternating jitter flips the
mass between two grid patterns every frame, giving a sustained residual.
Why change-of-distribution and not the distribution itself: a steadily
moving object changes v smoothly, and an EMA of v accumulates a constant
lag under any smooth change (measured: constant false residual under
smooth motion). An EMA of the CHANGE tracks constant velocity with zero
lag and only fires when the change itself is discontinuous.

This is the classical descendant of the doc-18 B-cent-mean baseline, which
beat the learned ConvGRU predictor on teleport (0.953) and jitter (0.976)
in the pre-registered test. The learned surprise predictor hooks in at
v0.2 behind the same interface.

Two scoring rules are load-bearing (both measured in doc 18):

1. Event-local judging with an EXCLUDING normalizer (the F1c lesson): each
   candidate window is judged against a noise floor estimated from the
   shot's frames OUTSIDE a guard band around the window. A sustained
   anomaly can never inflate its own normalizer, because its frames are
   excluded from the floor by construction.
2. Two-bar candidate filter. A frame is a candidate only if its raw
   surprise clears an ABSOLUTE floor (event_min_raw, in pixels of centroid
   displacement). Robust z alone is not a valid pre-filter: a sustained
   anomaly inflates the included floor until its own z collapses below any
   bar (the jitter failure mode of the first implementation of this
   module). The absolute floor catches the run; the context-refit z then
   judges it.
"""

from __future__ import annotations

import numpy as np

from .config import EngineConfig
from .schema import MomentScore, SegmentFinding


def gray(frame: np.ndarray) -> np.ndarray:
    """Luminance. Public: shots.py shares it so both branches see the same
    underlying signal."""
    a = np.asarray(frame, dtype=np.float64)
    if a.ndim == 3:
        return a[..., 0] * 0.299 + a[..., 1] * 0.587 + a[..., 2] * 0.114
    return a


def _motion_mass(prev: np.ndarray, cur: np.ndarray, cfg: EngineConfig) -> np.ndarray:
    """Motion-only gray difference: border-excluded, noise/drift-thresholded.

    Sensor noise (about 4 gray levels worst case at +/-2 per channel) and
    slow illumination drift sit below cfg.diff_threshold; motion edges are
    ~190. Without this cut, the centroid chases the random centroid of the
    noise mass, which swings tens of pixels per frame and drowns the signal
    (first implementation bug).
    """
    d = np.abs(cur - prev)
    m = cfg.edge_margin
    if m > 0 and d.shape[0] > 2 * m and d.shape[1] > 2 * m:
        d = d.copy()
        d[:m, :] = 0.0
        d[-m:, :] = 0.0
        d[:, :m] = 0.0
        d[:, -m:] = 0.0
    return np.where(d >= cfg.diff_threshold, d, 0.0)


def _pool_distribution(d: np.ndarray, cfg: EngineConfig) -> np.ndarray:
    """Bilinear (triangle-kernel) pooling of motion mass onto the coarse grid.

    Returns a (grid_y, grid_x) distribution summing to 1. Nodes sit on a
    regular grid with cell size (H/grid_y, W/grid_x); each node is a
    triangle-kernel [0.25, 0.5, 0.25] blend of half-cell sums. Soft binning
    keeps the distribution a SMOOTH function of object position: a steadily
    moving object changes v smoothly, so no artificial block-crossing
    spikes (hard binning produces a false discontinuity every time an
    object crosses a cell boundary).
    """
    h, w = d.shape
    half_y = max(1, int(round(h / (2.0 * cfg.grid_y))))
    half_x = max(1, int(round(w / (2.0 * cfg.grid_x))))
    py = 2 * cfg.grid_y * half_y
    px = 2 * cfg.grid_x * half_x
    p = np.zeros((py, px), dtype=np.float64)
    p[: min(h, py), : min(w, px)] = d[:py, :px]
    A = p.reshape(2 * cfg.grid_y, half_y, 2 * cfg.grid_x, half_x).sum(axis=(1, 3))
    k = np.array([0.25, 0.5, 0.25])
    P = np.zeros((A.shape[0] + 2, A.shape[1] + 2), dtype=np.float64)
    P[1:-1, 1:-1] = A
    v = np.zeros((cfg.grid_y, cfg.grid_x), dtype=np.float64)
    for dy in range(3):
        for dx in range(3):
            v += (
                k[dy]
                * k[dx]
                * P[dy : dy + 2 * cfg.grid_y : 2, dx : dx + 2 * cfg.grid_x : 2]
            )
    s = v.sum()
    if s <= 0:
        return np.zeros_like(v)
    return v / s


def motion_distribution(prev: np.ndarray, cur: np.ndarray, cfg: EngineConfig):
    """Returns (distribution v_t, mass). mass < cfg.min_diff_mass = static pair."""
    d = _motion_mass(prev, cur, cfg)
    mass = float(d.sum())
    if mass < cfg.min_diff_mass:
        return None, 0.0
    return _pool_distribution(d, cfg), mass


def surprise_series(frames: np.ndarray, cfg: EngineConfig) -> np.ndarray:
    """Per-frame surprise against an EMA prediction of the distribution CHANGE.

    surprise[t] = || (v_t - v_{t-1}) - EMA_{t-1}(delta v) ||_2.
    surprise[0] = 0 by definition. Static pairs (no observable motion)
    contribute delta v = 0 and decay the EMA, so an object STOPPING reads
    as a bounded transient, not a sustained violation.

    Must be computed WITHIN one continuous shot; calling it across a cut
    boundary would turn a legitimate disclosed cut into a physics finding.
    """
    n = len(frames)
    surprise = np.zeros(n, dtype=np.float64)
    if n == 0:
        return surprise
    grays = [gray(f) for f in frames]
    ema = None
    prev_v = None
    for t in range(1, n):
        v_t, mass = motion_distribution(grays[t - 1], grays[t], cfg)
        if v_t is None:
            dv = np.zeros_like(ema) if ema is not None else None
        elif prev_v is None:
            dv = None  # first observed motion pair: no change to predict yet
            prev_v = v_t
            continue
        else:
            dv = v_t - prev_v
            prev_v = v_t
        if dv is None:
            continue
        if ema is None:
            ema = dv.copy()
            surprise[t] = 0.0
            continue
        surprise[t] = float(np.linalg.norm(dv - ema))
        ema = cfg.ema_alpha * dv + (1.0 - cfg.ema_alpha) * ema
    return surprise


def _robust_z(values: np.ndarray) -> np.ndarray:
    med = np.median(values)
    mad = np.median(np.abs(values - med))
    scale = 1.4826 * mad
    if scale < 1e-9:
        scale = values.std() + 1e-9
    return (values - med) / scale


def _merge_runs(cand: np.ndarray, gap: int) -> list[tuple[int, int]]:
    idx = np.where(cand)[0]
    if len(idx) == 0:
        return []
    runs = []
    a = prev = int(idx[0])
    for i in idx[1:]:
        i = int(i)
        if i - prev <= gap:
            prev = i
        else:
            runs.append((a, prev))
            a = prev = i
    runs.append((a, prev))
    return runs


def detect_events(
    surprise: np.ndarray,
    shot_span: tuple[int, int],
    cfg: EngineConfig,
    guard: int | None = None,
) -> tuple[list[MomentScore], list[SegmentFinding], list[str]]:
    """Event-local detection inside ONE continuous shot.

    1. Candidates: raw surprise above the sustained floor.
    2. Candidates merge into runs (gap <= event_merge_gap).
    3. The noise floor is estimated ONCE from the frames OUTSIDE every
       candidate run (plus a guard band): clean context only. Per-run refit
       is wrong: a long anomaly region would supply the floor for its own
       neighboring runs and bury them (the sustained-anomaly variant of
       the F1c trap).
    4. Audit rule: a run with fewer than min_sustained_run CANDIDATE frames
       (not span: two spikes 5 frames apart merged by the gap is still a
       short event) must clear the high isolated floor; sustained runs
       clear the low floor. Short-but-subtle evidence is not reported.
    5. A run becomes a finding only if its peak z clears event_tau; the
       reported frame range covers the frames that clear 0.8 * tau.

    Returns (moment_scores for every frame, findings, notes).
    """
    start, end = shot_span
    guard = cfg.event_context_guard if guard is None else guard
    seg = np.asarray(surprise[start : end + 1], dtype=np.float64)
    n = len(seg)
    notes: list[str] = []
    if n < cfg.min_frames_per_shot:
        notes.append(
            f"shot frames {start}..{end} below {cfg.min_frames_per_shot} frames; not scored"
        )
        return [], [], notes

    cand = seg >= cfg.event_min_raw_sustained
    runs = _merge_runs(cand, cfg.event_merge_gap)

    # shared clean-context floor: exclude every run plus a guard band
    floor_mask = np.ones(n, dtype=bool)
    for a, b in runs:
        floor_mask[max(0, a - guard) : min(n, b + 1 + guard)] = False
    if runs and int(floor_mask.sum()) >= 8:
        ctx = seg[floor_mask]
        med = float(np.median(ctx))
        mad = float(np.median(np.abs(ctx - med)))
        scale = 1.4826 * mad if mad > 1e-9 else float(ctx.std()) + 1e-9
    else:
        med = float(np.median(seg))
        mad = float(np.median(np.abs(seg - med)))
        scale = 1.4826 * mad if mad > 1e-9 else float(seg.std()) + 1e-9
        if runs:
            notes.append(
                f"anomaly windows cover most of shot frames {start}..{end}; "
                "clean context unavailable; findings are low-confidence"
            )
    z = (seg - med) / scale

    findings: list[SegmentFinding] = []
    for a, b in runs:
        n_cand = int(cand[a : b + 1].sum())
        if n_cand < cfg.min_sustained_run:
            if float(seg[a : b + 1].max()) < cfg.event_min_raw_isolated:
                notes.append(
                    f"raw-signal run at frames {start + a}..{start + b} is "
                    f"short ({n_cand} candidate frames) and below the "
                    f"isolated-event floor {cfg.event_min_raw_isolated}; "
                    "not reported (short subtle events are not sufficient "
                    "evidence)"
                )
                continue
        peak = float(z[a : b + 1].max())
        if peak <= cfg.event_tau:
            notes.append(
                f"raw-signal run at frames {start + a}..{start + b} did not "
                f"clear the z bar (peak {peak:.2f} <= {cfg.event_tau}); not reported"
            )
            continue
        hot = np.where(z[a : b + 1] > cfg.event_tau * 0.8)[0]
        fs, fe = int(a + hot[0]), int(a + hot[-1])
        conf = 0.5 + (peak - cfg.event_tau) / (
            cfg.event_tau * cfg.finding_conf_scale
        )
        conf = round(min(0.99, conf), 4)
        findings.append(
            SegmentFinding(
                shot_id=-1,  # fusion assigns shot ids
                start_frame=start + fs,
                end_frame=start + fe,
                peak_z=round(peak, 4),
                confidence=conf,
                kind="centroid_acceleration_discontinuity",
                note="sustained" if n_cand >= cfg.min_sustained_run else "isolated",
            )
        )

    moments = [
        MomentScore(
            frame_index=start + i,
            score=round(float(z[i]), 4),
            raw=round(float(seg[i]), 4),
        )
        for i in range(n)
    ]
    return moments, findings, notes
