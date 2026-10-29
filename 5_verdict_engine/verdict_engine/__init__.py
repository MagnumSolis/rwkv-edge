"""Verdict engine v0.1 for RuaKuv Line A, Layer 1 (Origin & Integrity).

Pipeline: video frames -> shot segmentation -> per-shot event-local physics
scoring -> three-class verdict fusion -> VerdictPacket (JSON).

Design decisions baked in from the repo's own measured results (docs 18 and 19):

1. Shot segmentation gates the detector. The pre-registered HOFAR test showed
   scene cuts produce a 99.8% false-alarm rate under clip-level scoring. The
   physics scorer only ever scores INSIDE a single continuous shot; cuts become
   disclosed edit events, never detector inputs.
2. Event-local scoring, not clip-max. Clip-max judging failed the
   pre-registration (wrong-reflection AUC 0.663). Scores are judged against a
   noise floor estimated per shot, per event window, EXCLUDING the candidate
   window (the F1c lesson: a sustained anomaly inflates its own normalizer if
   included).
3. Three-class taxonomy: authentic_capture | real_edited (cuts disclosed) |
   contains_generated_segment (physics violation inside a continuous shot),
   plus inconclusive when quality gates fail.
4. rPPG is a gated optional branch, never a headline (lit-map guidance).
5. Backbone feature extraction is an interface only in v0.1; the learned
   surprise predictor consumes it in v0.2. v0.1 physics scoring is purely
   classical (the trivial centroid baseline beat the learned model on teleport
   and jitter in doc 18, so it is the correct v0.1 backbone).
"""

from .schema import (
    VerdictPacket,
    ClipVerdict,
    BranchStatus,
    Cut,
    Shot,
    MomentScore,
    SegmentFinding,
    BranchOutput,
    SCHEMA_VERSION,
    ENGINE_VERSION,
)
from .config import EngineConfig
from .shots import cut_distance_series, detect_cuts, segment_shots
from .motion import surprise_series, detect_events
from .rppg import RppgBranch
from .backbone import HostOnnxRunner, NullExtractor
from .fusion import fuse
from .pipeline import audit_frames, audit_video

__all__ = [
    "VerdictPacket",
    "ClipVerdict",
    "BranchStatus",
    "Cut",
    "Shot",
    "MomentScore",
    "SegmentFinding",
    "BranchOutput",
    "SCHEMA_VERSION",
    "ENGINE_VERSION",
    "EngineConfig",
    "cut_distance_series",
    "detect_cuts",
    "segment_shots",
    "surprise_series",
    "detect_events",
    "RppgBranch",
    "HostOnnxRunner",
    "NullExtractor",
    "fuse",
    "audit_frames",
    "audit_video",
]
