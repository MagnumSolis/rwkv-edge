"""Image preprocessing for the demo: one arbitrary photo -> both model inputs.

- centre_square(img): centre-crop to a square (PIL RGB).
- vrwkv_input(square): the mmcls test pipeline of the pretrained VRWKV-T config, by calling
  2_qnn_hardware_deployment/build_real_frames.py::preprocess on PNG bytes of the crop
  (Resize short edge 256 bicubic -> CenterCrop 224 -> Normalize -> float32 NCHW [1,3,224,224]).
- esrgan_input(square, size=128): resize to 4*size (bicubic) = the "original" shown on the page,
  then bicubic down to size x size, float32 NCHW RGB in [0,1] (same as fetch_demo_images.py).
"""
import io
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "2_qnn_hardware_deployment"))
from build_real_frames import preprocess as mmcls_preprocess  # noqa: E402

VRWKV_SHAPE = (1, 3, 224, 224)


def load_rgb(path):
    return Image.open(path).convert("RGB")


def centre_square(img):
    w, h = img.size
    s = min(w, h)
    left, top = (w - s) // 2, (h - s) // 2
    return img.crop((left, top, left + s, top + s))


def vrwkv_input(square):
    buf = io.BytesIO()
    square.save(buf, format="PNG")
    x = mmcls_preprocess(buf.getvalue())
    assert x.shape == VRWKV_SHAPE and x.dtype == np.float32, x.shape
    return x


def esrgan_input(square, size=128):
    """Returns (x NCHW float32 [0,1] (1,3,size,size), small PIL size x size, big PIL 4size x 4size)."""
    big = square.resize((4 * size, 4 * size), Image.BICUBIC)
    small = big.resize((size, size), Image.BICUBIC)
    x = np.asarray(small, dtype=np.float32) / 255.0
    x = np.ascontiguousarray(x.transpose(2, 0, 1)[None])
    return x, small, big


def nchw01_to_image(arr):
    """(1,3,H,W) float in [0,1] -> PIL RGB."""
    a = np.clip(arr[0].transpose(1, 2, 0), 0, 1)
    return Image.fromarray((a * 255.0 + 0.5).astype(np.uint8))
