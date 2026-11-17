"""Host engine: onnxruntime CPU for both models. Also the accuracy reference.

    eng = HostEngine(vrwkv_onnx, esrgan_onnx)
    out, ms = eng.run("vrwkv", x, repeats=20)   # out = (1,192,14,14) features
    out, ms = eng.run("esrgan", x, repeats=20)  # out = (1,3,512,512) in [0,1] (unclipped)
ms = list of per-run milliseconds after 1 warm-up run (host wall clock, perf_counter).
"""
import os
import platform
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

DEFAULT_VRWKV = Path("~/rwkv-work/onnx/vrwkv_tiny_cumsum.onnx").expanduser()
DEFAULT_ESRGAN = Path("~/rwkv-work/esrgan/onnx/esrgan_x4_128.onnx").expanduser()


class HostEngine:
    name = "host"

    def __init__(self, vrwkv_onnx=DEFAULT_VRWKV, esrgan_onnx=DEFAULT_ESRGAN, models=("vrwkv", "esrgan")):
        self.paths = {"vrwkv": Path(vrwkv_onnx), "esrgan": Path(esrgan_onnx)}
        self.sess, self.in_name = {}, {}
        for m in models:
            p = self.paths[m]
            if not p.exists():
                raise FileNotFoundError(f"{m} ONNX missing: {p}")
            s = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
            self.sess[m] = s
            self.in_name[m] = s.get_inputs()[0].name

    def info(self):
        return {"onnxruntime": ort.__version__, "logical_cpus": os.cpu_count(),
                "cpu": platform.processor() or platform.machine(),
                "models": {m: {"onnx": str(p), "bytes": p.stat().st_size if p.exists() else None}
                           for m, p in self.paths.items() if m in self.sess}}

    def run(self, model, x, repeats=1, warmup=1):
        s, name = self.sess[model], self.in_name[model]
        for _ in range(warmup):
            out = s.run(None, {name: x})[0]
        ms = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            out = s.run(None, {name: x})[0]
            ms.append((time.perf_counter() - t0) * 1000.0)
        return out, ms
