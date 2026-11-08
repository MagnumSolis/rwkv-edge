#!/usr/bin/env python3
"""Build REAL-frame calibration + held-out benchmark sets from ImageNet-1k val.

Front C of the combined program (doc 10, seventh decision): replace the
Gaussian-noise calibration frames with real images so the quantizer sees
honest activation ranges.

Source: Hugging Face dataset benjamin-paine/imagenet-1k-256x256, split
"validation" (a 256x256 repack of the official ImageNet-1k val set; ungated
mirror, license = ImageNet Terms of Access, non-commercial research use —
same terms as the original ILSVRC val set the vrwkv_t_in1k weights were
trained/validated on). Images are fetched through the HF datasets-server
rows API (no full-dataset download; ~30 KB per image).

Sampling: ImageNet val is class-sorted (50 images/class), so consecutive
rows are near-duplicates in class. Rows are therefore taken at a fixed
stride so the sets are class-diverse, and the benchmark offsets are
disjoint from the calibration offsets.

Preprocessing: EXACTLY the mmcls test_pipeline of the pretrained config
(Vision-RWKV classification/configs/_base_/datasets/imagenet_bs64_swin_224.py):
    Resize(short edge 256, bicubic) -> CenterCrop(224)
    -> Normalize(mean=[123.675,116.28,103.53], std=[58.395,57.12,57.375], RGB)
    -> float32 CHW (1,3,224,224)
(The 256x256 source makes the resize a no-op; center-crop is the pipeline's.)

Output per set (--out DIR):
    input_000.bin ...        raw float32 LE CHW tensors (602,112 B each,
                             size-verified against the ONNX input extent)
    frame_XXX.npy            per-frame float32 (1,3,224,224) copies (repro)
    calib_list.txt           SNPE/qairt-quantizer style: absolute paths
    input_list.txt           qnn-net-run style: "# input" + relative paths
    manifest.json            source, license, row indices, labels, files

Usage:
    python 2_qnn_hardware_deployment/build_real_frames.py --num 200 --out ~/qnn/real_calib
    python 2_qnn_hardware_deployment/build_real_frames.py --num 50 \
        --base_offset 125 --stride 1000 --out ~/qnn/real_bench
"""
import argparse
import hashlib
import io
import json
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

DATASET = "benjamin-paine/imagenet-1k-256x256"
SPLIT = "validation"
NUM_VAL_ROWS = 50_000  # official ImageNet-1k val size
MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)  # RGB
STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)    # RGB


def rows_url(offset: int) -> str:
    return ("https://datasets-server.huggingface.co/rows"
            f"?dataset={DATASET.replace('/', '%2F')}"
            f"&config=default&split={SPLIT}&offset={offset}&length=1")


def _retry(url: str, retries: int, slow: float):
    """GET with 429/5xx-aware exponential backoff (datasets-server is flaky)."""
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                time.sleep(slow * (attempt + 1))
                continue
            raise
        except Exception:  # noqa: BLE001 — retry any transient error
            if attempt == retries - 1:
                raise
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"unreachable: {url}")


def fetch_row(offset: int) -> dict:
    data = json.loads(_retry(rows_url(offset), retries=8, slow=15.0))
    rows = data.get("rows") or []
    if not rows:
        raise RuntimeError(f"no row at offset {offset}")
    return rows[0]


def fetch_image(src: str) -> bytes:
    return _retry(src, retries=6, slow=10.0)


def preprocess(jpeg: bytes) -> np.ndarray:
    """mmcls test_pipeline: Resize(256, bicubic) -> CenterCrop(224)
    -> Normalize(RGB mean/std) -> float32 CHW (1,3,224,224)."""
    img = Image.open(io.BytesIO(jpeg)).convert("RGB")
    w, h = img.size
    if min(w, h) != 256:  # resize shorter edge to 256, bicubic (pipeline step 1)
        scale = 256 / min(w, h)
        img = img.resize((round(w * scale), round(h * scale)), Image.BICUBIC)
        w, h = img.size
    left = (w - 224) // 2  # CenterCrop(224)
    top = (h - 224) // 2
    img = img.crop((left, top, left + 224, top + 224))
    x = np.asarray(img, dtype=np.float32)            # HWC RGB
    x = (x - MEAN) / STD                              # Normalize
    x = x.transpose(2, 0, 1)[None]                   # 1CHW
    return np.ascontiguousarray(x, dtype=np.float32)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--num", type=int, required=True)
    p.add_argument("--base_offset", type=int, default=0,
                   help="first val row offset (default 0)")
    p.add_argument("--stride", type=int, default=250,
                   help="row stride (250 -> one image per class region)")
    p.add_argument("--out", required=True)
    p.add_argument("--input_name", default="input")
    args = p.parse_args()

    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    offsets = [args.base_offset + i * args.stride for i in range(args.num)]
    assert offsets[-1] < NUM_VAL_ROWS, \
        f"offset {offsets[-1]} exceeds val size {NUM_VAL_ROWS}"

    print(f"[info] fetching {args.num} rows at stride {args.stride} "
          f"from {DATASET}[{SPLIT}]")
    with ThreadPoolExecutor(max_workers=3) as ex:
        rows = list(ex.map(fetch_row, offsets))

    def dl(i_row):
        i, row = i_row
        img = row["row"]["image"]
        return i, fetch_image(img["src"]), img

    with ThreadPoolExecutor(max_workers=3) as ex:
        downloaded = list(ex.map(dl, enumerate(rows)))

    extent = 3 * 224 * 224 * 4
    names, manifest_rows = [], []
    for i, jpeg, img in sorted(downloaded):
        x = preprocess(jpeg)
        assert x.nbytes == extent, f"{x.nbytes} != {extent}"
        fname = f"input_{i:03d}.bin"
        (out / fname).write_bytes(x.tobytes())
        np.save(out / f"frame_{i:03d}.npy", x)
        names.append(fname)
        manifest_rows.append({
            "file": fname,
            "val_row_offset": offsets[i],
            "label": rows[i]["row"].get("label"),
            "src_w": img.get("width"), "src_h": img.get("height"),
            "md5": hashlib.md5(x.tobytes()).hexdigest(),
        })

    (out / "calib_list.txt").write_text(
        "\n".join(str((out / n).resolve()) for n in names) + "\n")
    (out / "input_list.txt").write_text(
        f"# {args.input_name}\n" + "\n".join(names) + "\n")
    (out / "manifest.json").write_text(json.dumps({
        "source": f"hf://{DATASET} [{SPLIT}] via datasets-server rows API",
        "upstream": "ImageNet-1k validation set (ILSVRC), 256x256 repack",
        "license": "ImageNet Terms of Access (non-commercial research use)",
        "preprocess": ("mmcls test_pipeline: Resize(256,bicubic) -> "
                        "CenterCrop(224) -> Normalize(RGB mean=[123.675,116.28,"
                        "103.53], std=[58.395,57.12,57.375]) -> float32 CHW"),
        "base_offset": args.base_offset,
        "stride": args.stride,
        "num": args.num,
        "frames": manifest_rows,
    }, indent=2))

    sizes = {(out / n).stat().st_size for n in names}
    assert sizes == {extent}, f"size check failed: {sizes}"
    print(f"[ok] wrote {args.num} real frames to {out}/ "
          f"({extent} B each, size-verified); calib_list.txt + "
          f"input_list.txt + manifest.json written")


if __name__ == "__main__":
    main()
