#!/usr/bin/env python3
"""Fetch and prepare the demo images (Kodak PhotoCD test set).

Source: the Kodak Lossless True Color Image Suite, http://r0k.us/graphics/kodak/
(24 PhotoCD images released by Eastman Kodak for unrestricted use; the de-facto public
test set for image restoration papers, including Real-ESRGAN's own evaluations).

For each image kodimNN.png (768x512 or 512x768, 8-bit RGB) this writes to --out:
    kodimNN.png          the original download (sha256 recorded)
    kodimNN_512.png      512x512 centre crop = the "truth" shown beside the upscaled output
    kodimNN_128.png      bicubic 4x downsample of the crop = the ESRGAN input shown to the NPU
    kodimNN_128.npy      float32 (1,3,128,128) RGB in [0,1], the exact model input tensor
    manifest.json        url, sha256, sizes, licence note, which images are the 3 demo ones

Demo set (3): kodim23 (macaws), kodim19 (lighthouse), kodim05 (motorbikes).
Gate set (5): demo set + kodim01 (brick wall / door) + kodim20 (aircraft).
Nothing here is committed to git; the files live under ~/rwkv-work/esrgan/images.
"""
import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

BASE = "https://r0k.us/graphics/kodak/kodak/"
DEMO = ["kodim23", "kodim19", "kodim05"]
GATE = DEMO + ["kodim01", "kodim20"]
LICENCE = ("Kodak Lossless True Color Image Suite (PhotoCD PCD0992), released by Eastman Kodak "
           "for unrestricted use; http://r0k.us/graphics/kodak/")


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def prepare(name, out, size, crop):
    src = out / f"{name}.png"
    if not src.exists():
        urllib.request.urlretrieve(BASE + f"{name}.png", src)
    im = Image.open(src).convert("RGB")
    w, h = im.size
    left, top = (w - crop) // 2, (h - crop) // 2
    truth = im.crop((left, top, left + crop, top + crop))
    truth.save(out / f"{name}_{crop}.png")
    small = truth.resize((size, size), Image.BICUBIC)
    small.save(out / f"{name}_{size}.png")
    x = np.asarray(small, dtype=np.float32) / 255.0          # HWC RGB [0,1]
    x = np.ascontiguousarray(x.transpose(2, 0, 1)[None])      # 1CHW
    np.save(out / f"{name}_{size}.npy", x)
    return {"file": f"{name}.png", "url": BASE + f"{name}.png", "sha256": sha256(src),
            "orig_size": [w, h], "crop": [left, top, crop, crop],
            "input": f"{name}_{size}.npy", "input_shape": list(x.shape),
            "truth": f"{name}_{crop}.png", "demo": name in DEMO}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("~/rwkv-work/esrgan/images").expanduser())
    ap.add_argument("--size", type=int, default=128, help="model input side (128 or 64)")
    ap.add_argument("--crop", type=int, default=512, help="truth crop side (= 4 * size)")
    args = ap.parse_args()
    assert args.crop == 4 * args.size, "crop must be 4x the input side"
    args.out.mkdir(parents=True, exist_ok=True)
    rows = [prepare(n, args.out, args.size, args.crop) for n in GATE]
    man = {"licence": LICENCE, "demo_set": DEMO, "gate_set": GATE, "size": args.size,
           "crop": args.crop, "downsample": "PIL BICUBIC from the centre crop",
           "input_format": "float32 NCHW RGB in [0,1]", "images": rows}
    (args.out / f"manifest_{args.size}.json").write_text(json.dumps(man, indent=2))
    for r in rows:
        print(f"{r['file']:12s} {r['sha256'][:16]}  orig {r['orig_size']}  crop {r['crop']}  "
              f"demo={r['demo']}")
    print(f"wrote {args.out / f'manifest_{args.size}.json'}")


if __name__ == "__main__":
    main()
