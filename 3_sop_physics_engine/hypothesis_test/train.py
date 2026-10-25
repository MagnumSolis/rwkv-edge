"""Resumable chunked training on REAL sequences only (doc 18 §4, §6.2).

    python3 train.py --seed S [--variant core|big|tex]   # foreground; repeat until it prints DONE

Each run stops itself after config.CHUNK_SECONDS and saves model + optimizer + step to
~/hofar-work/ckpt. Training batches are keyed by (seed, step), so a resume sees exactly the data
an uninterrupted run would. At the last step: Gate G-T, final weights to results/weights (D7).

Variants (doc 18 §11): core = the pre-registered model (6000 steps); big = F2 4x model with the
val-plateau stop rule, weights stored fp16 (D10); tex = F3 textured background (D6, D11).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

import config as C
import gen
from model import Predictor

torch.set_num_threads(4)


def to_tensor(frames_u8):
    return torch.from_numpy(frames_u8).float().div_(255.0).unsqueeze(2)


def build_model(variant):
    return Predictor(C.BIG_ENC_CH, C.BIG_HID) if variant == "big" else Predictor()


def weights_path(variant, seed):
    pre = "" if variant == "core" else f"{variant}_"
    return os.path.join(C.WEIGHTS, f"{pre}seed{seed}.pt")


def setup_variant(variant):
    """Background and val tag for a variant; core/big use the black background."""
    if variant == "tex":
        gen.set_background("texture")
        return "tex_val"
    return "val"


@torch.no_grad()
def validate(model, val):
    """MSE of the model and of copy-last on val reals, over the score window frames."""
    t0, t1 = C.WIN
    se_m = se_c = bce = 0.0
    n = 0
    for i in range(0, len(val), 128):
        x = to_tensor(val[i:i + 128])
        logits, _ = model(x)
        pred = torch.sigmoid(logits)                          # pred[:, j] is frame j+1
        tgt = x[:, t0:t1 + 1]
        se_m += ((pred[:, t0 - 1:t1] - tgt) ** 2).mean(dim=(1, 2, 3, 4)).sum().item()
        se_c += ((x[:, t0 - 1:t1] - tgt) ** 2).mean(dim=(1, 2, 3, 4)).sum().item()
        bce += F.binary_cross_entropy_with_logits(logits, x[:, 1:], reduction="none") \
            .mean(dim=(1, 2, 3, 4)).sum().item()
        n += len(x)
    return {"val_mse": se_m / n, "copy_last_mse": se_c / n, "val_bce": bce / n,
            "ratio": se_m / se_c}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--variant", default="core", choices=["core", "big", "tex"])
    args = ap.parse_args()
    os.makedirs(C.CKPT_DIR, exist_ok=True)
    os.makedirs(C.WEIGHTS, exist_ok=True)
    pre = "" if args.variant == "core" else f"{args.variant}_"
    ck_path = os.path.join(C.CKPT_DIR, f"{pre}seed{args.seed}.ckpt")
    max_steps = C.F2_MAX_STEPS if args.variant == "big" else C.STEPS
    start = time.time()

    val_tag = setup_variant(args.variant)
    torch.manual_seed(args.seed)
    model = build_model(args.variant)
    opt = torch.optim.Adam(model.parameters(), lr=C.LR)
    state = {"step": 0, "log": [], "chunks": 0, "best": float("inf"), "since": 0, "stopped": False}
    if os.path.exists(ck_path):
        ck = torch.load(ck_path, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        state.update(ck["state"])
    state["chunks"] += 1
    val = gen.load(val_tag, "valreal")["frames"]
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{args.variant} seed {args.seed}: resume at step {state['step']}/{max_steps}, "
          f"chunk {state['chunks']}, {n_params} params", flush=True)

    def save():
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "state": state},
                   ck_path + ".tmp")
        os.replace(ck_path + ".tmp", ck_path)

    losses, t_step = [], None
    while state["step"] < max_steps and not state["stopped"]:
        elapsed = time.time() - start
        if t_step is not None and elapsed + 2 * t_step + 15 > C.CHUNK_SECONDS:
            break
        ts = time.time()
        x = to_tensor(gen.train_batch(args.seed, state["step"]))
        model.train()
        logits, _ = model(x)
        loss = F.binary_cross_entropy_with_logits(logits, x[:, 1:])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if not torch.isfinite(loss):
            print("STOP: non-finite training loss", flush=True)
            sys.exit(2)
        losses.append(loss.item())
        state["step"] += 1
        t_step = time.time() - ts if t_step is None else 0.9 * t_step + 0.1 * (time.time() - ts)
        if state["step"] % 100 == 0:
            print(f"  step {state['step']}: train_bce {np.mean(losses[-100:]):.5f} "
                  f"({t_step:.2f}s/step)", flush=True)
        if state["step"] % C.VAL_EVERY == 0 or state["step"] == max_steps:
            model.eval()
            v = validate(model, val)
            v.update(step=state["step"], train_bce=float(np.mean(losses[-100:])))
            state["log"].append(v)
            print(f"  VAL step {state['step']}: mse {v['val_mse']:.5f} copy-last "
                  f"{v['copy_last_mse']:.5f} ratio {v['ratio']:.3f}", flush=True)
            if args.variant == "big":
                # F2 stop rule (doc 18 §11): no >= 1% relative improvement of the best for 4 vals
                if v["val_mse"] < state["best"] * (1 - C.F2_MIN_REL_IMPROVE):
                    state["best"], state["since"] = v["val_mse"], 0
                else:
                    state["since"] += 1
                if state["step"] >= C.F2_MIN_STEPS and state["since"] >= C.F2_PATIENCE:
                    state["stopped"] = True
                    print(f"  F2 plateau stop at step {state['step']}", flush=True)
            save()
    save()

    if state["step"] < max_steps and not state["stopped"]:
        print(f"CHUNK END: {args.variant} seed {args.seed} at step {state['step']}/{max_steps} "
              f"({time.time() - start:.0f}s). Rerun the same command to continue.")
        return
    final = state["log"][-1]
    gate = final["ratio"] <= C.GT_RATIO
    wpath = weights_path(args.variant, args.seed)
    sd = model.state_dict()
    if args.variant == "big":
        sd = {k: v.half() for k, v in sd.items()}          # D10: fp16 keeps the file < 1 MB
    torch.save(sd, wpath)
    with open(os.path.join(C.RESULTS, f"train_{pre}seed{args.seed}.json"), "w") as f:
        json.dump({"variant": args.variant, "seed": args.seed, "steps": state["step"],
                   "plateau_stop": state["stopped"], "chunks": state["chunks"],
                   "params": n_params, "gate_GT": "PASS" if gate else "FAIL",
                   "final": final, "log": state["log"]}, f, indent=1)
    print(f"DONE {args.variant} seed {args.seed}: val mse {final['val_mse']:.5f} vs copy-last "
          f"{final['copy_last_mse']:.5f} (ratio {final['ratio']:.3f}) -> Gate G-T "
          f"{'PASS' if gate else 'FAIL'}; weights {os.path.getsize(wpath) / 1e6:.2f} MB")
    if not gate:
        sys.exit(3)


if __name__ == "__main__":
    main()
