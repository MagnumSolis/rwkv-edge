"""Read MNIST idx files from /opt/data with numpy and split digit pools by image (doc 18 §3)."""
import os
import numpy as np

import config as C


def _images(name):
    with open(os.path.join(C.MNIST_DIR, name), "rb") as f:
        data = f.read()
    n = int.from_bytes(data[4:8], "big")
    return (np.frombuffer(data, np.uint8, offset=16).reshape(n, 28, 28) / 255.0).astype(np.float32)


_POOLS = None


def pools():
    """train = MNIST-train[0:50000], val = MNIST-train[50000:60000], test = MNIST-test."""
    global _POOLS
    if _POOLS is None:
        tr = _images("train-images-idx3-ubyte")
        te = _images("t10k-images-idx3-ubyte")
        _POOLS = {"train": tr[:50000], "val": tr[50000:], "test": te}
    return _POOLS
