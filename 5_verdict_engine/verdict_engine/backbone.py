"""Backbone feature extraction interface (v0.1: contract only).

The validated Vision-RWKV-Tiny feature pipeline (cosine 0.9968 INT16/INT8 on
Hexagon v81, docs 10/14) is the sensor whose embeddings feed the learned
surprise predictor in v0.2. v0.1 fusion does NOT consume backbone features
yet; this module exists so v0.2 slots in without touching fusion code.

Two runners:
- HostOnnxRunner: onnxruntime against the exported vrwkv ONNX (laptop path),
  pooled embedding per frame.
- NullExtractor: honest NOT_AVAILABLE when the model is absent, so the
  pipeline runs degraded (classical physics only) instead of crashing or
  silently faking features.

The on-device path (SNPE-HTP raw tensors, the MLEE prototype route) is a
third runner arriving with the Android harness; it implements the same
extract() signature over ADB.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from .schema import BranchOutput


class FeatureExtractor(Protocol):
    name: str

    def extract(self, frame: np.ndarray) -> np.ndarray: ...


class NullExtractor:
    name = "backbone_features"

    def __init__(self, reason: str = "no model provided"):
        self.reason = reason

    def extract(self, frame: np.ndarray) -> np.ndarray:
        raise RuntimeError(
            f"backbone features unavailable: {self.reason}; "
            "provide HostOnnxRunner(model_path) or run pipeline with NullExtractor"
        )

    def branch_output(self) -> BranchOutput:
        return BranchOutput(
            branch=self.name,
            status="not_available",
            summary={"reason": self.reason},
        )


class HostOnnxRunner:
    name = "backbone_features"

    def __init__(self, model_path: str, input_size: tuple[int, int] = (224, 224)):
        import onnxruntime as ort  # lazy: optional dependency

        self.session = ort.InferenceSession(model_path)
        self.input_name = self.session.get_inputs()[0].name
        self.input_size = input_size
        self.status = BranchOutput(
            branch=self.name,
            status="ok",
            summary={
                "model_path": model_path,
                "runtime": "onnxruntime-host",
                "input": self.input_name,
            },
        )

    def preprocess(self, frame: np.ndarray) -> np.ndarray:
        """NCHW float32, resized to input_size, scaled to [0, 1].

        Must match export_onnx.py preprocessing EXACTLY or the S1 cosine
        guarantees do not transfer. Keep this method the single source for
        the laptop path.
        """
        import cv2  # lazy: optional dependency

        img = cv2.resize(frame, self.input_size)
        if img.ndim == 3 and img.shape[2] == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img.astype(np.float32) / 255.0
        return img.transpose(2, 0, 1)[None, ...]

    def extract(self, frame: np.ndarray) -> np.ndarray:
        out = self.session.run(None, {self.input_name: self.preprocess(frame)})
        feats = out[0]  # e.g. (1, 192, 14, 14) for the stripped Tiny head
        # global average pool over spatial dims -> (192,)
        return np.mean(feats.reshape(feats.shape[0], feats.shape[1], -1), axis=-1)[0]

    def branch_output(self) -> BranchOutput:
        return self.status
