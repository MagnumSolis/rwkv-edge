#!/usr/bin/env python3
"""Torch reference outputs for the 10-input gate (decision L5).

Loads VRWKV-Tiny through the same loader as export_onnx.py (default: the
original kernel WKV transcription), runs the ten inputs of
ten_input_gate.make_inputs() in torch (fp32, CPU, no_grad) and saves the
outputs as a .npz that ten_input_gate.py accepts as REF. This replaces the
kernel ONNX export (OOM risk; that ONNX would only copy the torch result).

Saved keys: out_<input name> (one float32 array per input), input_names,
input_sha256 (checked by the gate), output_name, torch_version, wkv, seed,
ckpt_sha256.

Usage (env rwkv-export):
    python 1_mlee_quantization/gates/make_torch_reference.py \
        --vrwkv_repo ~/rwkv-work/Vision-RWKV \
        --ckpt ~/rwkv-work/ckpt/vrwkv_t_in1k_224.pth \
        --out ~/rwkv-work/onnx/torch_kernel_ref.npz
"""
import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from export_onnx import load_vrwkv  # noqa: E402
from ten_input_gate import SEED, file_sha256, input_digest, make_inputs  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--vrwkv_repo", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--wkv", default="kernel", choices=["kernel", "cumsum"])
    args = p.parse_args()

    import torch
    model = load_vrwkv(args.vrwkv_repo, args.ckpt, 224, args.wkv)
    # load_vrwkv already calls eval(); repeat + assert so dropout/drop-path
    # can never make the reference random
    model.eval()
    assert not any(m.training for m in model.modules()), "module left in training mode"
    inputs = make_inputs()

    outs = {}
    with torch.no_grad():
        for k, x in inputs.items():
            y = model(torch.from_numpy(x))
            if isinstance(y, (tuple, list)):
                y = y[0]
            outs[f"out_{k}"] = y.numpy().astype(np.float32)
            print(f"[ref] {k:16s} shape={tuple(y.shape)}  "
                  f"finite={bool(np.isfinite(outs[f'out_{k}']).all())}")

    digest = input_digest(inputs)
    out_path = Path(args.out).expanduser()
    np.savez(out_path,
             input_names=np.array(list(inputs)),
             input_sha256=np.array([digest[k] for k in inputs]),
             output_name=np.array("features"),
             torch_version=np.array(torch.__version__),
             wkv=np.array(args.wkv),
             seed=np.array(SEED),
             ckpt_sha256=np.array(file_sha256(Path(args.ckpt).expanduser())),
             **outs)
    print(f"[ok] saved {len(outs)} reference outputs to {out_path}")


if __name__ == "__main__":
    sys.exit(main())
