#!/usr/bin/env python3
"""Export Vision-RWKV (VRWKV-Tiny) to static ONNX, head stripped.

Run in the `torch` conda env on the laptop:
    python 1_mlee_quantization/export_onnx.py \
        --vrwkv_repo ~/qnn/Vision-RWKV \
        --out vrwkv_tiny.onnx

Steps:
  1. Clone OpenGVLab/Vision-RWKV (repo is NOT importable from PyPI).
  2. Load VRWKV-Tiny with pretrained weights (AutoDownload from HF or local ckpt).
  3. Strip head -> nn.Identity() (backbone features only, MLEE phase).
  4. Static export: opset 17, fixed 1x3x224x224, export_params, do_constant_folding.
  5. Verify: onnxruntime output vs torch output, cosine similarity + max abs err.

Known pitfalls (checked 2026-10):
  - VRWKV uses timm; pin timm>=0.9 in the torch env.
  - ONNX opset 17 is the QAIRT-recommended ceiling; opset 18+ triggers SDK checker
    warnings (benign per AGENTS.md pitfall 2, but stay at 17).
  - The Bi-WKV cell is data-dependent over the time axis but decay is static;
    export as-is first. If the converter chokes on the recurrent subgraph, the
    fallback is manual unrolling into Exp/Mul/Add/Div primitives (roadmap step 2).
"""
import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np


def load_vrwkv(repo_dir: str, pretrained: bool):
    repo = Path(repo_dir).expanduser().resolve()
    if not repo.exists():
        sys.exit(f"[error] Vision-RWKV repo not found at {repo}. "
                 "git clone https://github.com/OpenGVLab/Vision-RWKV")
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))

    import torch  # deferred: laptop env only
    try:
        from rwkv_img import vision_rwkv_tiny  # OpenGVLab/Vision-RWKV model zoo
    except ImportError:
        # fall back to timm-style creation if the repo layout differs
        from timm.models import create_model
        model = create_model("vrwkv_tiny", pretrained=pretrained, num_classes=0)
        model.head = torch.nn.Identity()
        model.eval()
        return model
    model = vision_rwkv_tiny(pretrained=pretrained, num_classes=0)
    model.head = torch.nn.Identity()
    model.eval()
    return model


def export(model, out_path: str, size: int = 224):
    import torch
    dummy = torch.randn(1, 3, size, size, dtype=torch.float32)

    with torch.no_grad():
        ref = model(dummy)
        if isinstance(ref, (tuple, list)):
            ref = ref[0]

    torch.onnx.export(
        model,
        dummy,
        out_path,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["features"],
        dynamic_axes=None,  # STATIC graph: fixed 1x3x224x224 for QNN
    )
    return dummy, ref


def verify(out_path: str, model, dummy, ref):
    import onnxruntime as ort
    import torch

    onnx_model = ort.InferenceSession(out_path, providers=["CPUExecutionProvider"])
    got = onnx_model.run(None, {"input": dummy.numpy()})[0]

    ref_np = ref.detach().cpu().numpy()
    if ref_np.shape != got.shape:
        print(f"[warn] shape mismatch torch {ref_np.shape} vs ort {got.shape}; "
              "attempting flatten-trailing-dim comparison")

    a, b = ref_np.ravel(), got.ravel()
    denom = max(np.linalg.norm(a), 1e-12)
    cos = float(np.dot(a, b) / (denom * max(np.linalg.norm(b), 1e-12)))
    mae = float(np.abs(a - b).max())
    print(f"[verify] shape={got.shape}  cosine={cos:.6f}  max_abs_err={mae:.6e}")
    if cos < 0.9999:
        sys.exit("[error] FP32 export mismatch (cosine < 0.9999) — do NOT proceed to quantization")
    print(f"[ok] exported {out_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--vrwkv_repo", default="~/qnn/Vision-RWKV")
    p.add_argument("--out", default="vrwkv_tiny.onnx")
    p.add_argument("--size", type=int, default=224)
    p.add_argument("--no_pretrained", action="store_true",
                   help="random init (debug only; cosine check still valid)")
    args = p.parse_args()

    model = load_vrwkv(args.vrwkv_repo, pretrained=not args.no_pretrained)
    dummy, ref = export(model, args.out, args.size)
    verify(args.out, model, dummy, ref)

    import onnx
    m = onnx.load(args.out)
    print(f"[info] opset={m.opset_import[0].version} ir_version={m.ir_version}")
    ops = {}
    for n in m.graph.node:
        ops[n.op_type] = ops.get(n.op_type, 0) + 1
    print(f"[info] op census: {dict(sorted(ops.items(), key=lambda kv: -kv[1]))}")


if __name__ == "__main__":
    main()
