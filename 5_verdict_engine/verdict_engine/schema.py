"""Verdict packet schema v0.1.0.

This is the Layer 1 (Origin & Integrity) output of the RuaKuv audit stack.
The Layer 4 audit packet (verdicts + confidence + methodology + analyst
sign-off + BSA s.63 court format) consumes this structure verbatim, so the
fields here are contract, not convenience:

- every number the engine produced is traceable (methodology carries the
  thresholds and versions),
- uncertainty is explicit (confidence + notes),
- nothing is asserted as fact without a status branch behind it.

JSON is the wire format; all values are JSON primitives.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum

SCHEMA_VERSION = "0.1.0"
ENGINE_VERSION = "0.1.0"


class ClipVerdict(str, Enum):
    """Three-class taxonomy plus escape hatch (doc 18 resolution).

    authentic_capture:          every shot internally physics-consistent, no cuts
    real_edited:                cuts present, every shot internally consistent;
                                cut timestamps disclosed
    contains_generated_segment: physics violation INSIDE a continuous shot;
                                frame range reported
    inconclusive:               quality gates failed or evidence insufficient
    """

    AUTHENTIC_CAPTURE = "authentic_capture"
    REAL_EDITED = "real_edited"
    CONTAINS_GENERATED_SEGMENT = "contains_generated_segment"
    INCONCLUSIVE = "inconclusive"


class BranchStatus(str, Enum):
    OK = "ok"
    NOT_AVAILABLE = "not_available"
    QUALITY_GATE_FAILED = "quality_gate_failed"


@dataclass
class Cut:
    """A disclosed edit boundary (scene cut), not a detector event."""

    frame_index: int  # first frame of the new shot
    timestamp_s: float
    distance: float  # raw histogram distance
    confidence: float  # 0..1


@dataclass
class Shot:
    shot_id: int
    start_frame: int  # inclusive
    end_frame: int  # inclusive
    start_s: float
    end_s: float


@dataclass
class MomentScore:
    """Per-frame surprise score inside one shot (event-local currency)."""

    frame_index: int
    score: float  # robust z against the shot noise floor
    raw: float  # raw surprise value
    kind: str = "centroid_acceleration_discontinuity"


@dataclass
class SegmentFinding:
    """A physics violation inside a continuous shot."""

    shot_id: int
    start_frame: int  # inclusive
    end_frame: int  # inclusive
    peak_z: float
    confidence: float  # 0..1
    kind: str
    note: str = ""


@dataclass
class BranchOutput:
    branch: str  # "shot_segmentation" | "physics" | "rppg_gate" | "backbone_features"
    status: str  # BranchStatus value
    summary: dict = field(default_factory=dict)


@dataclass
class VerdictPacket:
    video_ref: str
    fps: float
    n_frames: int
    sha256_frames: str  # integrity hash over the decoded frame stream
    verdict: str  # ClipVerdict value
    confidence: float  # 0..1
    cuts: list  # list of dict(Cut)
    shots: list  # list of dict(Shot)
    findings: list  # list of dict(SegmentFinding)
    branches: list  # list of dict(BranchOutput)
    methodology: dict  # thresholds, versions, gates, calib provenance
    notes: list  # explicit caveats the analyst must read
    schema_version: str = SCHEMA_VERSION
    engine_version: str = ENGINE_VERSION
    created_at: str = ""
    analyst_signoff: str | None = None  # Layer 4 fills this; never by the engine

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(asdict(self), indent=indent, sort_keys=False)

    @classmethod
    def from_json(cls, text: str) -> "VerdictPacket":
        return cls(**json.loads(text))


def frames_sha256(frames) -> str:
    """Stable integrity hash over decoded frames (not the container file).

    The audit contract hashes the evidence the engine actually scored, so
    re-encode attacks that alter the container but not the scored stream are
    visible as a mismatch in Layer 2, and vice versa.
    """
    h = hashlib.sha256()
    for f in frames:
        h.update(np_as_bytes(f))
    return h.hexdigest()


def np_as_bytes(arr) -> bytes:
    import numpy as np

    a = np.ascontiguousarray(arr)
    return a.tobytes()


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
