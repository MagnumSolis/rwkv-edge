"""Per-frame scores for every val/test sequence with one trained seed (doc 18 §5).

    python3 score.py --seed S                                   # core model, val + test
    python3 score.py --seed S --tags fresh                      # core model, fresh test set (§11)
    python3 score.py --seed S --variant big --tags val fresh    # F2 model
    python3 score.py --seed S --variant tex --tags tex_val tex_test   # F3 model

Needs results/weights/<weights>.pt; writes ~/hofar-work/scores/[<variant>_]seed{S}_{tag}_{set}.npz

Per frame t in the window C.WIN:
  s1     next-frame MSE between sigmoid(prediction from frames 0..t-1) and frame t (learned dynamics)
  s2     latent acceleration ||z_t - 2 z_{t-1} + z_{t-2}|| / sqrt(D) on the trained encoder
  bdiff  mean (x_t - x_{t-1})^2                  (non-learned baseline)
  bcent  ||c_t - 2 c_{t-1} + c_{t-2}||, c = intensity centroid  (non-learned baseline)
"""
import argparse
import os
import time

import numpy as np
import torch

import config as C
import gen
from train import to_tensor, build_model, weights_path

torch.set_num_threads(4)

VAL_SETS = ["real_base", "real_bounce", *C.FAKES]
TEST_SETS = ["real_base", "real_bounce", *C.FAKES, "ordinary", *C.HARDNEGS]


def centroids(x):
    """x: (N, T, H, W) float. Intensity centroid per frame; frame centre if the frame is empty."""
    m = x.sum(axis=(2, 3))
    rows = np.arange(C.H, dtype=np.float64)
    cr = (x.sum(axis=3) * rows).sum(axis=2) / np.maximum(m, 1e-9)
    cc = (x.sum(axis=2) * rows).sum(axis=2) / np.maximum(m, 1e-9)
    c = np.stack([cr, cc], -1)
    c[m < 1e-3] = (C.H - 1) / 2.0
    return c


@torch.no_grad()
def score_frames(model, frames):
    t0, t1 = C.WIN
    out = {k: [] for k in ("s1", "s2", "bdiff", "bcent")}
    for i in range(0, len(frames), 128):
        x = to_tensor(frames[i:i + 128])
        logits, z = model(x)
        pred = torch.sigmoid(logits)                     # pred[:, j] predicts frame j+1
        tgt = x[:, t0:t1 + 1]
        out["s1"].append(((pred[:, t0 - 1:t1] - tgt) ** 2).mean(dim=(2, 3, 4)).numpy())
        acc = z[:, 2:] - 2 * z[:, 1:-1] + z[:, :-2]       # acc[:, j] is at frame j+2
        out["s2"].append((acc[:, t0 - 2:t1 - 1].norm(dim=2) / np.sqrt(z.shape[2])).numpy())
        xn = x[:, :, 0].numpy().astype(np.float64)
        out["bdiff"].append(((xn[:, t0:t1 + 1] - xn[:, t0 - 1:t1]) ** 2).mean(axis=(2, 3)))
        c = centroids(xn)
        ca = c[:, 2:] - 2 * c[:, 1:-1] + c[:, :-2]
        out["bcent"].append(np.linalg.norm(ca[:, t0 - 2:t1 - 1], axis=2))
    return {k: np.concatenate(v).astype(np.float64) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--variant", default="core", choices=["core", "big", "tex"])
    ap.add_argument("--tags", nargs="+", default=["val", "test"])
    args = ap.parse_args()
    os.makedirs(C.SCORE_DIR, exist_ok=True)
    model = build_model(args.variant)
    sd = torch.load(weights_path(args.variant, args.seed))
    model.load_state_dict({k: v.float() for k, v in sd.items()})   # F2 weights are stored fp16 (D10)
    model.eval()
    pre = "" if args.variant == "core" else f"{args.variant}_"
    start = time.time()
    for tag in args.tags:
        for name in (VAL_SETS if tag.endswith("val") else TEST_SETS):
            d = gen.load(tag, name)
            sc = score_frames(model, d["frames"])
            np.savez(os.path.join(C.SCORE_DIR, f"{pre}seed{args.seed}_{tag}_{name}.npz"),
                     t_star=d["t_star"], nd=d["nd"], **sc)
            print(f"  {tag}/{name}: n={len(d['frames'])} s1-max mean "
                  f"{sc['s1'].max(1).mean():.5f}", flush=True)
    print(f"SCORED {args.variant} seed {args.seed} on {args.tags} ({time.time() - start:.0f}s)")


if __name__ == "__main__":
    main()
