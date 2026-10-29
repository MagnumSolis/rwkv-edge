"""Synthetic acceptance tests for verdict engine v0.1.

Scenarios mirror the doc-18 Moving-MNIST physics lab, plus the two hard
negatives that killed clip-level scoring (cut, short clip). Each scenario
asserts the verdict taxonomy output, not internal scores.

Run on laptop or sandbox:
    python tests/test_engine.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from verdict_engine import (
    ClipVerdict,
    EngineConfig,
    audit_frames,
    detect_cuts,
    cut_distance_series,
    segment_shots,
)
from verdict_engine.motion import surprise_series, detect_events

W, H = 160, 120
FPS = 30.0


def make_frame(ball_x: float, ball_y: float, bg: float = 40.0, t: int = 0) -> np.ndarray:
    """uint8 BGR frame: flat background + a bright ball with ANTI-ALIASED
    edges, slight sensor noise.

    Sub-pixel rendering matters: integer-snapped positions produce
    staircase motion whose aliasing beats register as physics violations
    (measured). Real optics/sensors anti-alias; the test scene must too or
    it measures the renderer, not the engine.
    """
    rng = np.random.default_rng(t)
    frame = np.full((H, W, 3), bg, dtype=np.float64)
    frame[:, :, 1] = bg + 10 * np.sin(2 * np.pi * t / 100)  # slow exposure drift
    yy, xx = np.mgrid[0:H, 0:W]
    dist = np.sqrt((xx - ball_x) ** 2 + (yy - ball_y) ** 2)
    cov = np.clip(BALL_R + 0.5 - dist, 0.0, 1.0)  # 1px soft edge
    frame = frame * (1 - cov[..., None]) + 230.0 * cov[..., None]
    frame = frame + rng.integers(-2, 3, size=frame.shape)
    return np.clip(frame, 0, 255).astype(np.uint8)


BALL_R = 5.5


def ball_positions(n: int, v0=(1.6, 1.1), bounce=True, seed=0):
    """Smooth ballistic motion with wall bounces (real physical kinematics)."""
    xs, ys = [], []
    x, y, vx, vy = 20.0, 20.0, v0[0], v0[1]
    for t in range(n):
        x += vx
        y += vy
        if bounce:
            if x < 8 or x > W - 8:
                vx = -vx
                x = np.clip(x, 8, W - 8)
            if y < 8 or y > H - 8:
                vy = -vy
                y = np.clip(y, 8, H - 8)
        xs.append(x)
        ys.append(y)
    return np.array(xs), np.array(ys)


def frames_from_positions(xs, ys, bg=40.0):
    return [make_frame(xs[i], ys[i], bg=bg, t=i) for i in range(len(xs))]


def scenario_smooth(n=240):
    xs, ys = ball_positions(n)
    return frames_from_positions(xs, ys)


def scenario_hard_cut(n=240, cut_at=120):
    xs, ys = ball_positions(n)
    xs2, ys2 = ball_positions(n, v0=(-1.4, 0.9), seed=1)
    frames = []
    for i in range(n):
        if i < cut_at:
            frames.append(make_frame(xs[i], ys[i], bg=40.0, t=i))
        else:
            frames.append(make_frame(xs2[i], ys2[i], bg=140.0, t=i))  # different scene
    return frames


def scenario_teleport(n=240, at=120, jump=45.0):
    xs, ys = ball_positions(n)
    xs = xs.copy()
    xs[at:] += jump  # discontinuous position jump inside one continuous shot
    xs = np.clip(xs, 8, W - 8)
    return frames_from_positions(xs, ys)


def scenario_jitter(n=240, from_=120, amp=6.0, seed=3):
    """Per-frame iid position noise after `from_` (realistic generator
    jitter). A perfect alternating (+/-) square wave is NOT used: it is
    symmetric around the base trajectory, so every flow feature tracks the
    mean path and is structurally blind to it; real generator jitter is
    iid per-frame perturbation (doc 18's jitter class), which wobbles the
    observed displacement genuinely."""
    xs, ys = ball_positions(n)
    rng = np.random.default_rng(seed)
    noise = np.zeros(n)
    noise[from_:] = rng.normal(0.0, amp, size=n - from_)
    xs = np.clip(xs + noise, 8, W - 8)
    return frames_from_positions(xs, ys)


def scenario_pan(n=240, speed=0.4):
    """Hard negative: global camera pan, no cut, must stay authentic.

    Rendered analytically with sub-pixel blob positions (anti-aliased):
    np.roll and integer-snapped windows produce staircase aliasing that
    measures the renderer, not the engine. Blobs drift left at `speed`
    px/frame; content exits at the frame border, as in real pans."""
    blobs = [(110.0, 40.0), (150.0, 80.0), (190.0, 60.0), (230.0, 90.0), (250.0, 50.0)]
    yy, xx = np.mgrid[0:H, 0:W]
    rng = np.random.default_rng(7)
    frames = []
    for i in range(n):
        f = np.full((H, W, 3), 40.0)
        for (bx, by) in blobs:
            sx = bx - speed * i  # screen position under the pan
            dist = np.sqrt((xx - sx) ** 2 + (yy - by) ** 2)
            cov = np.clip(4.5 - dist, 0.0, 1.0)
            f = f * (1 - cov[..., None]) + 230.0 * cov[..., None]
        f = f + rng.integers(-2, 3, size=f.shape)
        frames.append(np.clip(f, 0, 255).astype(np.uint8))
    return frames


def scenario_short(n=12):
    xs, ys = ball_positions(n)
    return frames_from_positions(xs, ys)


def run(name, frames, expected, min_conf=0.0):
    packet = audit_frames(frames, fps=FPS, video_ref=f"synthetic://{name}")
    ok = packet.verdict == expected and packet.confidence >= min_conf
    status = "PASS" if ok else "FAIL"
    detail = f"verdict={packet.verdict} conf={packet.confidence:.2f}"
    if packet.findings:
        detail += f" findings=[{packet.findings[0]['start_frame']}..{packet.findings[0]['end_frame']} z={packet.findings[0]['peak_z']}]"
    if packet.cuts:
        detail += f" cut@{packet.cuts[0]['frame_index']}"
    print(f"[{status}] {name:12s} expected={expected.value:28s} {detail}")
    if not ok:
        print(f"         notes: {packet.notes}")
    return ok, packet


def main():
    results = []
    results.append(run("smooth", scenario_smooth(), ClipVerdict.AUTHENTIC_CAPTURE)[0])
    results.append(run("pan", scenario_pan(), ClipVerdict.AUTHENTIC_CAPTURE)[0])
    results.append(run("hard_cut", scenario_hard_cut(), ClipVerdict.REAL_EDITED)[0])
    results.append(run("teleport", scenario_teleport(), ClipVerdict.CONTAINS_GENERATED_SEGMENT)[0])
    results.append(run("jitter", scenario_jitter(), ClipVerdict.CONTAINS_GENERATED_SEGMENT)[0])
    results.append(run("short_clip", scenario_short(), ClipVerdict.INCONCLUSIVE)[0])

    # localization: teleport finding must bracket the jump frame (120)
    frames = scenario_teleport()
    from verdict_engine.config import EngineConfig as C

    cfg = C()
    surprise = surprise_series(np.asarray(frames, dtype=np.float64), cfg)
    _, findings, _ = detect_events(surprise, (0, len(frames) - 1), cfg)
    loc_ok = bool(findings) and findings[0].start_frame <= 122 and findings[0].end_frame >= 118
    print(f"[{'PASS' if loc_ok else 'FAIL'}] teleport_localization finding {findings[0].start_frame}..{findings[0].end_frame} (jump at 120)")
    results.append(loc_ok)

    # cut detector unit check: cut at frame 120 detected within +-2 frames
    frames = scenario_hard_cut()
    dist = cut_distance_series(np.asarray(frames, dtype=np.float64), cfg)
    cuts = detect_cuts(dist, cfg, FPS)
    cut_ok = any(abs(c.frame_index - 120) <= 2 for c in cuts)
    print(f"[{'PASS' if cut_ok else 'FAIL'}] cut_localization cuts={[c.frame_index for c in cuts]} (expected ~120)")
    results.append(cut_ok)

    passed = sum(results)
    print(f"\n{passed}/{len(results)} passed")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
