#!/usr/bin/env python3
"""Export Vision-RWKV (VRWKV-Tiny) to static ONNX, head stripped.

Run with CPU-only torch (pure-torch WKV, no CUDA required):
    python 1_mlee_quantization/export_onnx.py \
        --vrwkv_repo /path/to/Vision-RWKV \
        --ckpt /path/to/vrwkv_t_in1k_224.pth \
        --out vrwkv_tiny.onnx

Steps:
  1. Clone OpenGVLab/Vision-RWKV (repo is NOT importable from PyPI).
  2. Load VRWKV-Tiny with pretrained weights via --ckpt (manual HF download,
     no timm/mmcv/mmcls required; legacy APIs are shimmed in-process).
  3. Strip head -> nn.Identity() (backbone features only, MLEE phase).
  4. Static export: fixed 1x3x224x224; dynamo exporter emits opset 18
     (opset 17 request downgrades unsupported ops and is kept at 18).
  5. Verify: onnxruntime output vs torch output, cosine similarity + max abs err.

Known pitfalls (checked 2026-10):
  - The Bi-WKV cell is data-dependent over the time axis but decay is static;
    exported as-is via the pure-torch transcription (bi_wkv_torch.py).
  - ONNX opset 17 is the QAIRT-recommended ceiling; opset 18+ triggers SDK checker
    warnings (benign per AGENTS.md pitfall 2, but stay at 17).
  - The Bi-WKV cell is data-dependent over the time axis but decay is static;
    export as-is first. If the converter chokes on the recurrent subgraph, the
    fallback is manual unrolling into Exp/Mul/Add/Div primitives (roadmap step 2).
Verified repo facts (OpenGVLab/Vision-RWKV, checked 2026-10):
  - There is NO rwkv_img module and NO timm "vrwkv_tiny" model. The model is
    class VRWKV in classification/mmcls_custom/models/backbones/vrwkv.py
    (an mmcls BaseBackbone; VRWKV-Tiny = embed_dims=192, depth=12, patch 16,
    per classification/configs/vrwkv/vrwkv_tiny_8xb128_in1k.py).
  - The backbone hard-imports mmcv/mmcls (old 1.x APIs, uninstallable next to
    torch 2.x) and compiles a CUDA extension (bi_wkv) at import time. Neither
    exists on this CPU-only host, so this script shims the mmcv/mmcls symbols
    and replaces the CUDA WKV with the exact pure-torch transcription in
    bi_wkv_torch.py (which is also what makes ONNX export possible at all).
  - Pretrained weights are a MANUAL ckpt download (no HF auto-download):
    https://huggingface.co/OpenGVLab/Vision-RWKV/resolve/main/vrwkv_t_in1k_224.pth
    The checkpoint is an mmcls dict with 'backbone.'-prefixed state_dict keys.
  - The backbone has no classification head (that is the head-strip already);
    its forward returns a 1-tuple of (B, 192, 14, 14) patch features.
"""
import argparse
import importlib.util
import sys
import types
from pathlib import Path

import numpy as np

CKPT_URL = "https://huggingface.co/OpenGVLab/Vision-RWKV/resolve/main/vrwkv_t_in1k_224.pth"
DEFAULT_CKPT = "~/qnn/ckpts/vrwkv_t_in1k_224.pth"


def _install_shims(torch):
    """Seed sys.modules with stand-ins for the old mmcv/mmcls APIs the
    backbone imports, plus a stub torch.utils.cpp_extension whose load()
    returns the pure-torch WKV transcription instead of compiling CUDA."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from bi_wkv_torch import RUN_WKV
    import bi_wkv_cumsum

    class BaseModule(torch.nn.Module):
        def __init__(self, init_cfg=None):
            super().__init__()
            self.init_cfg = init_cfg

    class BaseBackbone(BaseModule):
        pass

    class PatchEmbed(torch.nn.Module):
        def __init__(self, in_channels=3, input_size=224, embed_dims=768,
                     conv_type="Conv2d", kernel_size=16, stride=16, bias=True, **kw):
            super().__init__()
            assert conv_type == "Conv2d"
            if isinstance(input_size, int):
                input_size = (input_size, input_size)
            self.projection = torch.nn.Conv2d(
                in_channels, embed_dims, kernel_size, stride, bias=bias)
            self.init_out_size = [input_size[0] // stride, input_size[1] // stride]

        def forward(self, x):
            x = self.projection(x)
            H, W = x.shape[-2:]
            x = x.flatten(2).transpose(1, 2)
            return x, (H, W)

    def resize_pos_embed(pos_embed, old_shape, new_shape, mode="bicubic",
                         num_extra_tokens=0):
        if list(old_shape) == list(new_shape):
            return pos_embed
        raise NotImplementedError(f"pos-embed resize {old_shape} -> {new_shape} "
                                  "not supported for static export")

    class _Backbones:
        @staticmethod
        def register_module():
            def deco(cls):
                return cls
            return deco

    stubs = {
        "mmcv.runner.base_module": {"BaseModule": BaseModule,
                                    "ModuleList": torch.nn.ModuleList},
        "mmcv.cnn.bricks.transformer": {"PatchEmbed": PatchEmbed},
        "mmcls.models.builder": {"BACKBONES": _Backbones()},
        "mmcls.models.utils": {"resize_pos_embed": resize_pos_embed},
        "mmcls.models.backbones.base_backbone": {"BaseBackbone": BaseBackbone},
    }
    for name, attrs in stubs.items():
        mod = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(mod, k, v)
        sys.modules[name] = mod

    # torch.utils.cpp_extension stub: upstream vrwkv.py does
    #   wkv_cuda = load(name="bi_wkv", sources=[...])
    # at import time; return an object exposing bi_wkv_forward in pure torch.
    cpp_ext = types.ModuleType("torch.utils.cpp_extension")
    cpp_ext.load = lambda *a, wkv="kernel", **k: types.SimpleNamespace(
        bi_wkv_forward=RUN_WKV if wkv == "kernel" else bi_wkv_cumsum.RUN_WKV_CUMSUM,
        bi_wkv_backward=lambda *a, **k: a)
    sys.modules["torch.utils.cpp_extension"] = cpp_ext

    # DropPath (real repo file, pure torch, no heavy deps)
    repo_utils = sys.modules.get("mmcls_custom.models.utils")
    if repo_utils is None:
        drop = types.ModuleType("mmcls_custom.models.utils")
        spec = importlib.util.spec_from_file_location(
            "mmcls_custom.models.utils.drop",
            Path(__import__("os").environ["VRWKV_DROP_PATH"]))
        drop_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(drop_mod)
        drop.DropPath = drop_mod.DropPath
        sys.modules["mmcls_custom.models.utils"] = drop
    return RUN_WKV


def load_vrwkv(repo_dir: str, ckpt_path: str, size: int = 224, wkv: str = "kernel"):
    repo = Path(repo_dir).expanduser().resolve()
    if not repo.exists():
        sys.exit(f"[error] Vision-RWKV repo not found at {repo}. "
                 "git clone https://github.com/OpenGVLab/Vision-RWKV")
    import torch

    import os
    os.environ["VRWKV_DROP_PATH"] = str(
        repo / "classification/mmcls_custom/models/utils/drop.py")
    _install_shims(torch)

    vrwkv_py = repo / "classification/mmcls_custom/models/backbones/vrwkv.py"
    spec = importlib.util.spec_from_file_location(
        "mmcls_custom.models.backbones.vrwkv", vrwkv_py)
    vrwkv_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vrwkv_mod)

    # upstream forward calls RUN_CUDA(...) which does .cuda(); replace it.
    vrwkv_mod.RUN_CUDA = sys.modules["torch.utils.cpp_extension"].load(
        wkv=wkv).bi_wkv_forward

    # VRWKV-Tiny per classification/configs/vrwkv/vrwkv_tiny_8xb128_in1k.py
    # (img_size 224, patch 16, embed_dims 192; all other args are class defaults)
    model = vrwkv_mod.VRWKV(img_size=size, patch_size=16, embed_dims=192)

    ckpt_file = Path(ckpt_path).expanduser()
    if not ckpt_file.exists():
        sys.exit(f"[error] checkpoint not found: {ckpt_file}\n"
                 f"       download: curl -L -o {ckpt_file} {CKPT_URL}")
    ckpt = torch.load(ckpt_file, map_location="cpu", weights_only=False)
    sd = ckpt.get("state_dict", ckpt)
    backbone_sd = {k[len("backbone."):]: v for k, v in sd.items()
                   if k.startswith("backbone.")}
    missing, unexpected = model.load_state_dict(backbone_sd, strict=False)
    head_keys = [k for k in unexpected if not k.startswith("head.")]
    if missing:
        print(f"[warn] missing keys ({len(missing)}): {missing[:5]}")
    if head_keys:
        sys.exit(f"[error] unexpected non-head keys: {head_keys[:10]}")
    print(f"[ok] loaded {len(backbone_sd)} backbone tensors from {ckpt_file}")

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
    p.add_argument("--wkv", default="kernel", choices=["kernel", "cumsum"],
                   help="WKV implementation: original unrolled kernel transcription "
                        "or the Tier-1 chunked-cumsum reformulation (bi_wkv_cumsum.py)")
    p.add_argument("--ckpt", default=DEFAULT_CKPT,
                   help=f"local path to vrwkv_t_in1k_224.pth (from {CKPT_URL})")
    args = p.parse_args()

    model = load_vrwkv(args.vrwkv_repo, args.ckpt, args.size, args.wkv)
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
