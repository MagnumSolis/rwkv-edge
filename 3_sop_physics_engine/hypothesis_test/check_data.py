"""Gate G-D (doc 18 §6.1): build val+test sets, assert the generator obeys its spec, save a gallery.

    python3 check_data.py        # exits non-zero (and writes results/data_gate.json) on any failure
    python3 check_data.py --mode fresh   # fresh test set (doc 18 §11) -> results/data_gate_fresh.json
    python3 check_data.py --mode tex     # F3 textured val+test (D6, D11) -> results/data_gate_tex.json
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

import config as C
import gen

TOL = 1e-6


def sha(sets):
    h = hashlib.sha256()
    for name in sorted(sets):
        h.update(name.encode())
        h.update(np.ascontiguousarray(sets[name]["frames"]).tobytes())
    return h.hexdigest()


def natural_checks(d, name, fails):
    """Honest physics: in bounds, constant speed, and fold(P0 + t*V0) == P (reflection correct)."""
    t = np.arange(C.T)[:, None]
    for i in range(len(d["frames"])):
        for k in range(int(d["nd"][i])):
            P, V = d["P"][i, k], d["V"][i, k]
            if P.min() < -TOL or P.max() > C.MAXPOS + TOL:
                fails.append(f"{name}[{i}] digit {k} out of bounds")
            sp = np.linalg.norm(V, axis=1)
            if np.ptp(sp) > TOL or not (C.SPEED[0] - TOL <= sp[0] <= C.SPEED[1] + TOL):
                fails.append(f"{name}[{i}] digit {k} speed not constant/in range")
            if np.abs(gen.fold(P[0] + t * V[0]) - P).max() > 1e-6:
                fails.append(f"{name}[{i}] digit {k} trajectory != unfolded straight line (bad bounce)")


def paired_checks(real, fake, name, fails):
    """Fake differs from its paired real only at frames >= t*, and does differ somewhere."""
    for i in range(len(fake["frames"])):
        ts = int(fake["t_star"][i])
        if not np.array_equal(real["frames"][i, :ts], fake["frames"][i, :ts]):
            fails.append(f"{name}[{i}] frames differ before t*={ts}")
        if np.array_equal(real["frames"][i, ts:], fake["frames"][i, ts:]):
            fails.append(f"{name}[{i}] identical to its paired real")


def fake_specs(real, fakes, rb, wr, fails, stats):
    lo, hi = C.VCHANGE_WALL_PX, C.MAXPOS - C.VCHANGE_WALL_PX
    for i in range(len(real["frames"])):
        # (a) teleport: jump size relative to the honest next position
        f = fakes["teleport"]
        ts, k = int(f["t_star"][i]), int(f["k"][i])
        p, _, _ = gen.advance(real["P"][i, k, ts - 1], real["V"][i, k, ts - 1])
        jump = np.linalg.norm(f["P"][i, k, ts] - p)
        if not (C.TELEPORT_PX[0] - TOL <= jump <= C.TELEPORT_PX[1] + TOL):
            fails.append(f"teleport[{i}] jump {jump:.2f}")
        stats["teleport_jump"].append(jump)
        # (b) velocity change: away from walls, speed in [2,5], |dspeed| >= 0.5, rotation 45-135 deg
        f = fakes["vchange"]
        ts, k = int(f["t_star"][i]), int(f["k"][i])
        p = real["P"][i, k, ts]
        vo, vn = real["V"][i, k, ts], f["V"][i, k, ts]
        so, sn = np.linalg.norm(vo), np.linalg.norm(vn)
        rot = gen.angle_deg(vo, vn)
        if not (np.all(p >= lo) and np.all(p <= hi)):
            fails.append(f"vchange[{i}] too close to a wall")
        if not (C.VCHANGE_SPEED_CLIP[0] - TOL <= sn <= C.VCHANGE_SPEED_CLIP[1] + TOL) \
                or abs(sn - so) < C.VCHANGE_MIN_DELTA - TOL:
            fails.append(f"vchange[{i}] speed {so:.2f}->{sn:.2f}")
        if not (C.VCHANGE_ROT_DEG[0] - 1e-6 <= rot <= C.VCHANGE_ROT_DEG[1] + 1e-6):
            fails.append(f"vchange[{i}] rotation {rot:.1f}")
        stats["vchange_dspeed"].append(sn - so)
        # (c) jitter: only digit k, only frames >= t*
        f = fakes["jitter"]
        ts, k = int(f["t_star"][i]), int(f["k"][i])
        dP = np.nan_to_num(f["Pdraw"][i] - real["Pdraw"][i])
        mask = np.zeros_like(dP, bool)
        mask[k, ts:] = True
        if np.abs(dP[~mask]).max() > 0:
            fails.append(f"jitter[{i}] changes outside digit k / frames >= t*")
        stats["jitter_offsets"].extend(dP[mask].ravel().tolist())
        # trajectories of a, b, d equal to the real before t*
        for name in ("teleport", "vchange"):
            f = fakes[name]
            ts = int(f["t_star"][i])
            if not np.array_equal(np.nan_to_num(f["P"][i, :, :ts]), np.nan_to_num(real["P"][i, :, :ts])):
                fails.append(f"{name}[{i}] trajectory differs before t*")
    for i in range(len(wr["frames"])):
        # (d) wrong reflection: >= 40 deg off the correct reflection; checked independently from
        # the stored velocities whenever the remainder step had no second bounce
        ts, k = int(wr["t_star"][i]), int(wr["k"][i])
        if wr["extra"][i] < C.WRONG_REFL_MIN_DEG - 1e-9:
            fails.append(f"wrongrefl[{i}] error {wr['extra'][i]:.1f}")
        if rb["B"][i, k, ts] in (1, 2) and wr["B"][i, k, ts] == rb["B"][i, k, ts]:
            e = gen.angle_deg(rb["V"][i, k, ts], wr["V"][i, k, ts])
            stats["wrongrefl_err_indep"].append(e)
            if e < C.WRONG_REFL_MIN_DEG - 1e-6:
                fails.append(f"wrongrefl[{i}] independent error {e:.1f}")
        if abs(np.linalg.norm(wr["V"][i, k, ts]) - np.linalg.norm(rb["V"][i, k, ts])) > 1e-6:
            fails.append(f"wrongrefl[{i}] speed not kept")
        stats["wrongrefl_err"].append(float(wr["extra"][i]))


def occlusion_checks(d, fails, stats):
    for i in range(len(d["frames"])):
        # recompute without the trajectory prefilter, from the stored trajectory
        s = {"imgs": d["_imgs"][i], "P": d["P"][i]}
        if gen.occlusion_run(s, prefilter=False) < 0:
            fails.append(f"occlusion[{i}] rule not met")
    stats["occlusion_attempts"] = d["extra"].tolist()
    stats["occlusion_rel_speed"] = d["extra2"].tolist()


def gallery(test, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = ["real_base", "teleport", "vchange", "jitter", "real_bounce", "wrongrefl",
            "occlusion", "cut", "pan"]
    idx = 3
    fig, axes = plt.subplots(len(rows), C.T, figsize=(C.T * 0.75, len(rows) * 0.85))
    for r, name in enumerate(rows):
        d = test[name]
        ts = int(d["t_star"][idx])
        for t in range(C.T):
            ax = axes[r, t]
            ax.imshow(d["frames"][idx, t], cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([])
            ax.set_yticks([])
            if t == ts:
                for sp in ax.spines.values():
                    sp.set_color("red")
                    sp.set_linewidth(2)
            if t == 0:
                ax.set_ylabel(name, fontsize=7, rotation=0, ha="right", va="center")
            if r == 0:
                ax.set_title(str(t), fontsize=7)
    fig.suptitle("Gate G-D gallery (test item 3 of each set; red box = event frame t*)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="core", choices=["core", "fresh", "tex"])
    mode = ap.parse_args().mode
    os.makedirs(C.DATA_DIR, exist_ok=True)
    os.makedirs(C.RESULTS, exist_ok=True)
    # tag -> (split, RNG root); the test-role tag is last
    plan = {"core": {"val": ("val", C.VAL_SEED), "test": ("test", C.TEST_SEED)},
            "fresh": {"fresh": ("test", C.FRESH_TEST_SEED)},
            "tex": {"tex_val": ("val", C.VAL_SEED), "tex_test": ("test", C.TEST_SEED)}}[mode]
    test_tag = list(plan)[-1]
    if mode == "tex":
        gen.set_background("texture")
    t0 = time.time()
    built = {tag: gen.build(sp, seed=root) for tag, (sp, root) in plan.items()}
    t_build = time.time() - t0
    rebuilt = gen.build("test", workers=2, seed=plan[test_tag][1])   # determinism check
    fails = []
    stats = {k: [] for k in ("teleport_jump", "vchange_dspeed", "jitter_offsets",
                             "wrongrefl_err", "wrongrefl_err_indep")}
    checksums = {sp: sha(s) for sp, s in built.items()}
    if sha(rebuilt) != checksums[test_tag]:
        fails.append("test set rebuild is not bit-identical")
    del rebuilt
    cam_max = None
    if mode == "tex":
        # D11: no pan frame may sample outside the textured world (render also raises if it would)
        cam_max = float(built[test_tag]["pan"]["extra2"].max())
        if cam_max > C.TEX_CAM0 - 1:
            fails.append(f"pan camera offset {cam_max:.1f} px exceeds world margin {C.TEX_CAM0 - 1}")
    for sp, sets in built.items():
        for name in ("real_base", "real_bounce", "ordinary", "valreal", "occlusion"):
            if name in sets:
                natural_checks(sets[name], f"{sp}/{name}", fails)
        for name in C.FAKES:
            real = sets["real_bounce"] if name == "wrongrefl" else sets["real_base"]
            paired_checks(real, sets[name], f"{sp}/{name}", fails)
        fake_specs(sets["real_base"], sets, sets["real_bounce"], sets["wrongrefl"], fails, stats)
        for name, d in sets.items():
            if not np.isfinite(d["frames"].astype(np.float32)).all():
                fails.append(f"{sp}/{name} non-finite frames")
    # occlusion rule, recomputed from stored trajectories with images regenerated from RNG
    occ = built[test_tag]["occlusion"]
    occ["_imgs"] = [gen.occlusion(gen._rng(plan[test_tag][1], gen.G_OCC, i),
                                  gen.pools()["test"])[0]["imgs"] for i in range(len(occ["frames"]))]
    occ_stats = {}
    occlusion_checks(occ, fails, occ_stats)
    del occ["_imgs"]
    for sp, sets in built.items():
        gen.save(sp, sets)
    suffix = "" if mode == "core" else f"_{mode}"
    if mode != "fresh":
        gallery(built[test_tag], os.path.join(C.RESULTS, f"gallery{suffix}.png"))

    def q(x):
        x = np.asarray(x, float)
        return {"n": int(x.size), "min": float(x.min()), "mean": float(x.mean()), "max": float(x.max())}
    summary = {
        "gate": "G-D", "mode": mode, "pan_camera_offset_max_px": cam_max, "pass": not fails, "n_failures": len(fails), "failures_head": fails[:20],
        "build_seconds": round(t_build, 1), "checksums_sha256": checksums,
        "sizes": {sp: {k: int(len(v["frames"])) for k, v in s.items()} for sp, s in built.items()},
        "teleport_jump_px": q(stats["teleport_jump"]),
        "vchange_dspeed": q(stats["vchange_dspeed"]),
        "jitter_offset_std_px": float(np.std(stats["jitter_offsets"])),
        "wrongrefl_err_deg": q(stats["wrongrefl_err"]),
        "wrongrefl_err_indep_deg": q(stats["wrongrefl_err_indep"]),
        "occlusion_attempts": q(occ_stats["occlusion_attempts"]),
        "occlusion_rel_speed": q(occ_stats["occlusion_rel_speed"]),
        "two_digit_share": {sp: {k: float((v["nd"] == 2).mean()) for k, v in s.items()}
                            for sp, s in built.items()},
    }
    with open(os.path.join(C.RESULTS, f"data_gate{suffix}.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "two_digit_share"}, indent=1))
    print("GATE G-D:", "PASS" if not fails else "FAIL")
    sys.exit(0 if not fails else 1)


if __name__ == "__main__":
    main()
