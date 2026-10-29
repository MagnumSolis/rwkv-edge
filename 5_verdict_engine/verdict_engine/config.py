"""Engine thresholds in one place. The methodology dict in every VerdictPacket
records these verbatim, so no packet ever asserts a number whose threshold is
undocumented.

CALIBRATION STATUS (v0.1): thresholds are calibrated on the synthetic
scenarios in tests/test_engine.py (clean/pan/cut/teleport/jitter/short).
Real-video calibration (DFDC-class eval, compression, low light) is the
v0.2 eval-harness work item and MUST precede any customer-facing packet.
"""

from dataclasses import asdict, dataclass


@dataclass
class EngineConfig:
    # shot segmentation
    hist_bins: int = 32  # reserved for future hist-based soft-cut detection
    cut_k_sigma: float = 8.0  # median + k*MAD bar on the change-energy series
    cut_min_distance: float = 10.0  # ABSOLUTE energy floor; noise ~0.5, local pops ~2, cuts ~100
    cut_min_spike_ratio: float = 3.0  # energy must exceed ratio * local context median
    min_shot_frames: int = 16  # shorter shots are merged away and noted

    # physics scoring
    diff_threshold: float = 6.0  # gray-level bar; sensor noise ~4, motion edges ~190
    min_diff_mass: float = 50.0  # surviving pixels below this = static pair
    edge_margin: int = 8  # border pixels excluded: pans bring content across edges
    grid_x: int = 8  # block-distribution grid width
    grid_y: int = 6  # block-distribution grid height
    ema_alpha: float = 0.15  # prediction smoothing; slow enough to resist periodic jitter
    event_min_raw_sustained: float = 0.15  # low bar for runs >= min_sustained_run frames
    event_min_raw_isolated: float = 0.35  # high bar for short runs (teleport-scale)
    min_sustained_run: int = 6  # candidate frames separating isolated from sustained evidence
    event_tau: float = 5.0  # context-refit robust z bar for a finding
    event_merge_gap: int = 4  # merge candidate frames closer than this
    event_context_guard: int = 8  # guard band excluded from the floor around a run
    min_motion_energy: float = 1e-6  # unused in v0.1; reserved for energy gating

    # quality gates
    min_frames_total: int = 24  # below: inconclusive
    min_frames_per_shot: int = 24  # shots below are not scored, only noted

    # confidence shaping
    authentic_cap: float = 0.85  # v0.1 is classical-only; never certify higher
    real_edited_cap: float = 0.9
    finding_conf_scale: float = 3.0  # z beyond tau mapped by this scale

    def methodology(self) -> dict:
        return asdict(self)
