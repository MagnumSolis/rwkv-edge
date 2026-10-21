#!/usr/bin/env python3
"""Generate raw float32 input tensors + input_list.txt for qnn-net-run.

QNN inputs are RAW little-endian binary; file size MUST equal tensor extent
in bytes exactly (AGENTS.md I/O formats). Write with numpy .tobytes().

Usage:
    python 2_qnn_hardware_deployment/generate_raw_tensors.py \
        --onnx vrwkv_tiny.onnx --num 50 --out_dir deploy
    # -> deploy/input_000.bin ... deploy/input_list.txt
"""
import argparse
from pathlib import Path

import numpy as np
import onnx


def tensor_extent_bytes(value_info) -> int:
    dims = [d.dim_value for d in value_info.type.tensor_type.shape.dim]
    dt = value_info.type.tensor_type.elem_type
    np_dtype = {1: np.float32, 10: np.float16, 7: np.int64, 6: np.int32, 2: np.uint8}[dt]
    return int(np.prod(dims)) * np.dtype(np_dtype).itemsize, dims, np_dtype


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--onnx", required=True)
    p.add_argument("--num", type=int, default=50, help="number of sequential frames")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--real_frames", default=None,
                   help="optional dir of .npy frames (N,H,W,C uint8) to use instead of noise")
    p.add_argument("--out_dir", default="deploy")
    args = p.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    m = onnx.load(args.onnx)
    g = m.graph
    inputs = [i for i in g.input if i.name]  # skip initializer-looking inputs
    assert len(inputs) == 1, f"expected single-input static graph, got {[i.name for i in inputs]}"
    inp = inputs[0]
    nbytes, dims, np_dtype = tensor_extent_bytes(inp)
    print(f"[info] input '{inp.name}' dims={dims} dtype={np_dtype} extent={nbytes} bytes")

    if args.real_frames:
        frames = sorted(Path(args.real_frames).glob("*.npy"))
        assert frames, f"no .npy frames in {args.real_frames}"
        data = np.stack([np.load(f) for f in frames[:args.num]])
        data = data.astype(np.float32).transpose(0, 3, 1, 2) / 255.0  # NHWC -> NCHW
    else:
        data = rng.standard_normal((args.num, *dims)).astype(np_dtype)

    names = []
    for i in range(args.num):
        fname = f"input_{i:03d}.bin"
        (out / fname).write_bytes(np.ascontiguousarray(data[i]).tobytes())
        names.append(fname)
        got = (out / fname).stat().st_size
        assert got == nbytes, f"{fname}: size {got} != extent {nbytes}"

    (out / "input_list.txt").write_text(
        f"# {inp.name}\n" + "\n".join(names) + "\n")
    print(f"[ok] wrote {args.num} tensors + input_list.txt to {out}/ "
          f"(each {nbytes} bytes, size-verified)")


if __name__ == "__main__":
    main()
