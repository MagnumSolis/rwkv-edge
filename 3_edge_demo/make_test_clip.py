#!/usr/bin/env python3
"""Build a deterministic test clip for the video demo: a slow pan with a gentle zoom across
the Kodak parrot image (kodim23, two macaws, unrestricted licence; see PLAN.md section 3).

Each frame is a square crop of kodim23 whose side shrinks from 480 to 400 px (gentle zoom in)
while its centre moves left to right (slow pan). The crop is resized to 256x256 (bicubic), the
size of the benchmark source frames, so the benchmark preprocessing (resize short edge 256,
centre crop 224) only crops. The macaws stay inside the central 224 square on every frame, so
every frame is ImageNet-recognisable, but no two consecutive frames are the same.

    python 3_edge_demo/make_test_clip.py                         # mp4 only (needs imageio-ffmpeg)
    python 3_edge_demo/make_test_clip.py --png-dir DIR           # mp4 + the same frames as PNGs
    python 3_edge_demo/make_test_clip.py --png-dir DIR --no-mp4  # PNGs only (Pillow only, no ffmpeg)

The frames are a pure function of the source image and the arguments (same pixels every run).
The mp4 is written with single-threaded, bit-exact libx264 settings so the bytes are normally
identical too; the sidecar <clip>.json records the sha256 of every frame and of the mp4.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

SRC = Path("~/rwkv-work/esrgan/images/kodim23.png").expanduser()
OUT = Path("~/rwkv-work/demo_assets/clips/parrot_pan_30fps.mp4").expanduser()
SIZE = 256                 # frame side in pixels (= benchmark source size)
SIDE_START, SIDE_END = 480, 400   # crop side in source pixels: gentle zoom in
CX_START, CX_END = 300, 468       # crop centre x in source pixels: slow pan to the right
CY = 256                          # crop centre y (kodim23 is 768x512)


def crop_box(i, n, w=768, h=512):
    """Crop box (left, top, right, bottom) of frame i out of n, inside a w x h source."""
    t = i / max(n - 1, 1)
    side = round(SIDE_START + (SIDE_END - SIDE_START) * t)
    cx = CX_START + (CX_END - CX_START) * t
    left = int(round(cx - side / 2))
    top = int(round(CY - side / 2))
    left = min(max(left, 0), w - side)
    top = min(max(top, 0), h - side)
    return left, top, left + side, top + side


def render_frames(img, n):
    """n PIL RGB frames of SIZE x SIZE."""
    return [img.crop(crop_box(i, n, *img.size)).resize((SIZE, SIZE), Image.BICUBIC) for i in range(n)]


def frame_sha(frame):
    return hashlib.sha256(np.asarray(frame, dtype=np.uint8).tobytes()).hexdigest()


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_mp4(frames, path, fps):
    """H.264 mp4 through imageio-ffmpeg. imageio is imported here only, so the PNG-only path
    works on a machine without it."""
    import imageio.v2 as imageio  # lazy on purpose (PNG-only path must not need it)

    path.parent.mkdir(parents=True, exist_ok=True)
    w = imageio.get_writer(str(path), format="FFMPEG", fps=fps, codec="libx264", quality=None,
                           pixelformat="yuv420p", macro_block_size=16,
                           ffmpeg_params=["-crf", "18", "-threads", "1", "-fflags", "+bitexact",
                                          "-flags:v", "+bitexact", "-map_metadata", "-1"])
    for f in frames:
        w.append_data(np.asarray(f, dtype=np.uint8))
    w.close()


def write_pngs(frames, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    names = []
    for i, f in enumerate(frames):
        name = f"frame_{i:03d}.png"
        f.save(out_dir / name, format="PNG")
        names.append(name)
    return names


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", type=Path, default=SRC)
    ap.add_argument("--out", type=Path, default=OUT, help="mp4 path (outside the repo)")
    ap.add_argument("--n", type=int, default=60, help="number of frames (default 60 = 2 s at 30 fps)")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--png-dir", type=Path, default=None, help="also write the frames as PNGs here")
    ap.add_argument("--no-mp4", action="store_true", help="skip the mp4 (needs --png-dir)")
    a = ap.parse_args(argv)
    if a.no_mp4 and not a.png_dir:
        ap.error("--no-mp4 needs --png-dir")
    if not a.src.exists():
        print(f"[clip] source image missing: {a.src} (rebuild with 3_edge_demo/common/fetch_demo_images.py)")
        return 1

    img = Image.open(a.src).convert("RGB")
    frames = render_frames(img, a.n)
    info = {"source": str(a.src), "source_sha256": file_sha(a.src), "n": a.n, "fps": a.fps,
            "size": [SIZE, SIZE], "crop_side_px": [SIDE_START, SIDE_END], "crop_cx_px": [CX_START, CX_END],
            "crop_cy_px": CY, "boxes": [list(crop_box(i, a.n, *img.size)) for i in range(a.n)],
            "frame_sha256": [frame_sha(f) for f in frames]}
    if a.png_dir:
        names = write_pngs(frames, a.png_dir.expanduser())
        info["png_dir"] = str(a.png_dir.expanduser())
        print(f"[clip] {len(names)} PNG frames -> {a.png_dir.expanduser()}")
    if not a.no_mp4:
        try:
            write_mp4(frames, a.out, a.fps)
        except ImportError as e:
            print(f"[clip] cannot write mp4: {e}. Install with `pip install imageio imageio-ffmpeg`, "
                  "or use --png-dir DIR --no-mp4 and run the demo with --frames-dir DIR.")
            return 1
        info["mp4"] = str(a.out)
        info["mp4_sha256"] = file_sha(a.out)
        info["mp4_bytes"] = a.out.stat().st_size
        a.out.with_suffix(".json").write_text(json.dumps(info, indent=2))
        print(f"[clip] {a.n} frames, {a.fps} fps, {a.n / a.fps:.2f} s -> {a.out} "
              f"({info['mp4_bytes']:,} B, sha {info['mp4_sha256'][:16]})")
    if a.png_dir:
        (a.png_dir.expanduser() / "clip.json").write_text(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
