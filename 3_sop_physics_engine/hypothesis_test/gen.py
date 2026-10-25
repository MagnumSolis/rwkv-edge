"""Moving-MNIST generator for the HOFAR hypothesis test (doc 18 §3).

Real motion: constant velocity, exact specular wall bounce, sub-pixel bilinear rendering,
opaque z-order compositing. Fakes (a-d) are one-change copies of a base real sequence;
hard negatives (occlusion, cut, pan) are real but discontinuous. Every sequence comes from its
own RNG stream, keyed by (split seed, group, index), so any item can be rebuilt bit-exactly.

    python3 check_data.py [--mode core|fresh|tex]   # builds, gates and saves the sets
"""
import os
from multiprocessing import Pool

import numpy as np
from scipy import ndimage

import config as C
from mnist_io import pools

M = C.MAXPOS
T = C.T

# group ids used in RNG keys (never reorder)
G_BASE, G_BOUNCE, G_ORD, G_OCC, G_CUT, G_PAN, G_VALREAL = 1, 2, 3, 4, 5, 6, 9
FAKE_KEY = {"teleport": 1000, "vchange": 1001, "jitter": 1002, "wrongrefl": 1003}


# ----------------------------------------------------------------------------- kinematics
def fold(u):
    """Map an unfolded (straight-line) coordinate into [0, M] by mirror reflection."""
    y = np.mod(u, 2 * M)
    return np.where(y > M, 2 * M - y, y)


def advance(p, v, frac=1.0):
    """Move p by frac*v with specular reflection inside the step. Returns (p, v, bounce bitmask)."""
    p = p + frac * v
    v = v.copy()
    mask = 0
    for k in range(2):
        while p[k] < 0 or p[k] > M:
            p[k] = -p[k] if p[k] < 0 else 2 * M - p[k]
            v[k] = -v[k]
            mask |= 1 << k
    return p, v, mask


def rollout(P, V, B, t0):
    """Fill frames t0+1..T-1 of one digit from its state (P[t0], V[t0])."""
    for t in range(t0 + 1, T):
        P[t], V[t], B[t] = advance(P[t - 1], V[t - 1])


def unit(th):
    return np.array([np.sin(th), np.cos(th)])


def rand_velocity(rng):
    return rng.uniform(*C.SPEED) * unit(rng.uniform(0, 2 * np.pi))


def rotate(v, ang):
    c, s = np.cos(ang), np.sin(ang)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def angle_deg(a, b):
    cos = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


def new_scene(rng, pool, nd=None):
    if nd is None:
        nd = 2 if rng.random() < C.P_TWO_DIGITS else 1
    imgs = pool[rng.integers(len(pool), size=nd)]
    P = np.zeros((nd, T, 2))
    V = np.zeros((nd, T, 2))
    B = np.zeros((nd, T), int)
    for k in range(nd):
        P[k, 0] = rng.uniform(0, M, 2)
        V[k, 0] = rand_velocity(rng)
        rollout(P[k], V[k], B[k], 0)
    return {"imgs": imgs, "P": P, "V": V, "B": B, "Pdraw": P.copy()}


def copy_scene(s):
    return {k: v.copy() for k, v in s.items()}


# ----------------------------------------------------------------------------- rendering
def paste(canvas, img, r, c):
    """Add img at float top-left (r, c) with bilinear sub-pixel placement; clipped at edges."""
    ir, ic = int(np.floor(r)), int(np.floor(c))
    fr, fc = r - ir, c - ic
    n = C.DIG
    d = np.zeros((n + 1, n + 1), np.float32)
    d[:-1, :-1] += (1 - fr) * (1 - fc) * img
    d[1:, :-1] += fr * (1 - fc) * img
    d[:-1, 1:] += (1 - fr) * fc * img
    d[1:, 1:] += fr * fc * img
    r0, c0, r1, c1 = max(ir, 0), max(ic, 0), min(ir + n + 1, C.H), min(ic + n + 1, C.W)
    if r1 > r0 and c1 > c0:
        canvas[r0:r1, c0:c1] += d[r0 - ir:r1 - ir, c0 - ic:c1 - ic]


def layer(img, pos):
    L = np.zeros((C.H, C.W), np.float32)
    paste(L, img, pos[0], pos[1])
    return L


def composite(Ls):
    """Opaque z-order: later layers are in front, alpha = min(1, 2 * intensity)."""
    out = Ls[0]
    for L in Ls[1:]:
        A = np.minimum(1.0, C.FRONT_ALPHA_GAIN * L)
        out = L + (1 - A) * out
    return np.clip(out, 0.0, 1.0)


BG = None          # F3 (doc 18 §11, D6/D11): fixed textured world, or None for the black background


def set_background(kind):
    """'texture': one fixed low-contrast Gaussian-smoothed texture for every sequence."""
    global BG
    assert kind == "texture"
    n = ndimage.gaussian_filter(np.random.default_rng(C.TEX_SEED).standard_normal(
        (C.TEX_WORLD, C.TEX_WORLD)), C.TEX_SIGMA, mode="wrap")
    BG = ((n - n.min()) / (n.max() - n.min()) * C.TEX_MAX).astype(np.float32)


def bg_crop(off):
    """64x64 camera view of the texture at float world offset off (bilinear); must stay inside."""
    r, c = C.TEX_CAM0 + off[0], C.TEX_CAM0 + off[1]
    ir, ic = int(np.floor(r)), int(np.floor(c))
    if ir < 0 or ic < 0 or ir + C.H + 1 > C.TEX_WORLD or ic + C.W + 1 > C.TEX_WORLD:
        raise RuntimeError(f"camera left the textured world at offset {off}")
    fr, fc = r - ir, c - ic
    B = BG[ir:ir + C.H + 1, ic:ic + C.W + 1]
    return ((1 - fr) * (1 - fc) * B[:-1, :-1] + fr * (1 - fc) * B[1:, :-1]
            + (1 - fr) * fc * B[:-1, 1:] + fr * fc * B[1:, 1:])


def render(s, cam=None):
    """Frames (T, H, W). cam: optional (T, 2) camera offsets (textured background only)."""
    nd = len(s["imgs"])
    if BG is None:
        return np.stack([composite([layer(s["imgs"][k], s["Pdraw"][k, t]) for k in range(nd)])
                         for t in range(T)])
    cam = np.zeros((T, 2)) if cam is None else cam
    return np.stack([composite([bg_crop(cam[t])] + [layer(s["imgs"][k], s["Pdraw"][k, t] - cam[t])
                                                   for k in range(nd)]) for t in range(T)])


def quant(x):
    return np.round(np.clip(x, 0, 1) * 255).astype(np.uint8)


# ----------------------------------------------------------------------------- fakes
def teleport(base, rng):
    s = copy_scene(base)
    k = int(rng.integers(len(s["imgs"])))
    ts = int(rng.integers(C.TSTAR[0], C.TSTAR[1] + 1))
    p, v, b = advance(s["P"][k, ts - 1], s["V"][k, ts - 1])
    for _ in range(10000):
        mag = rng.uniform(*C.TELEPORT_PX)
        q = p + mag * unit(rng.uniform(0, 2 * np.pi))
        if np.all(q >= 0) and np.all(q <= M):
            break
    else:
        raise RuntimeError("teleport: no in-bounds offset")
    s["P"][k, ts], s["V"][k, ts], s["B"][k, ts] = q, v, b
    rollout(s["P"][k], s["V"][k], s["B"][k], ts)
    s["Pdraw"] = s["P"].copy()
    return s, {"t_star": ts, "k": k, "extra": float(mag)}


def vchange_valid(s):
    lo, hi = C.VCHANGE_WALL_PX, M - C.VCHANGE_WALL_PX
    return [(t, k) for t in range(C.TSTAR[0], C.TSTAR[1] + 1) for k in range(len(s["imgs"]))
            if np.all(s["P"][k, t] >= lo) and np.all(s["P"][k, t] <= hi)]


def vchange(base, rng):
    s = copy_scene(base)
    valid = vchange_valid(s)
    ts_opts = sorted({t for t, _ in valid})
    ts = int(ts_opts[rng.integers(len(ts_opts))])
    ks = [k for t, k in valid if t == ts]
    k = int(ks[rng.integers(len(ks))])
    v = s["V"][k, ts]
    so = np.linalg.norm(v)
    for _ in range(10000):
        sn = float(np.clip(so * rng.uniform(*C.VCHANGE_FACTOR), *C.VCHANGE_SPEED_CLIP))
        if abs(sn - so) >= C.VCHANGE_MIN_DELTA:
            break
    else:
        raise RuntimeError("vchange: no valid speed")
    ang = np.radians(rng.uniform(*C.VCHANGE_ROT_DEG)) * (1 if rng.random() < 0.5 else -1)
    s["V"][k, ts] = rotate(v / so, ang) * sn
    rollout(s["P"][k], s["V"][k], s["B"][k], ts)
    s["Pdraw"] = s["P"].copy()
    return s, {"t_star": ts, "k": k, "extra": float(np.degrees(abs(ang)))}


def jitter(base, rng):
    s = copy_scene(base)
    k = int(rng.integers(len(s["imgs"])))
    ts = int(rng.integers(C.TSTAR[0], C.TSTAR[1] + 1))
    noise = rng.normal(0.0, C.JITTER_SIGMA, (T - ts, 2))
    s["Pdraw"][k, ts:] = np.clip(s["P"][k, ts:] + noise, 0, M)
    return s, {"t_star": ts, "k": k, "extra": float(np.std(noise))}


def refl_candidates(s):
    """(t, k): digit k's first bounce at frame t >= 5 is single-axis and t in the t* range."""
    out = []
    for k in range(len(s["imgs"])):
        ts = [t for t in range(C.WRONG_REFL_TMIN, T) if s["B"][k, t]]
        if ts and C.TSTAR[0] <= ts[0] <= C.TSTAR[1] and s["B"][k, ts[0]] in (1, 2):
            out.append((ts[0], k))
    return out


def wrongrefl(base, rng):
    s = copy_scene(base)
    cands = refl_candidates(s)
    tb, k = cands[rng.integers(len(cands))]
    tb, k = int(tb), int(k)
    p, v = s["P"][k, tb - 1], s["V"][k, tb - 1]
    a = 0 if s["B"][k, tb] == 1 else 1
    w = 0.0 if p[a] + v[a] < 0 else M
    frac = (w - p[a]) / v[a]
    c = p + frac * v
    c[a] = w
    v_ref = v.copy()
    v_ref[a] = -v[a]
    n = np.zeros(2)
    n[a] = 1.0 if w == 0.0 else -1.0
    for _ in range(10000):
        d = rotate(n, rng.uniform(-np.pi / 2, np.pi / 2))
        err = angle_deg(d, v_ref)
        if err >= C.WRONG_REFL_MIN_DEG:
            break
    else:
        raise RuntimeError("wrongrefl: no valid direction")
    q, v2, b2 = advance(c, np.linalg.norm(v) * d, 1.0 - frac)
    s["P"][k, tb], s["V"][k, tb], s["B"][k, tb] = q, v2, b2 | (1 << a)
    rollout(s["P"][k], s["V"][k], s["B"][k], tb)
    s["Pdraw"] = s["P"].copy()
    return s, {"t_star": tb, "k": k, "extra": err}


FAKE_FN = {"teleport": teleport, "vchange": vchange, "jitter": jitter, "wrongrefl": wrongrefl}


# ----------------------------------------------------------------------------- hard negatives
def hidden_fraction(s, t):
    """Share of the back digit's (digit 0) intensity covered by the front digit's alpha."""
    L0 = layer(s["imgs"][0], s["P"][0, t])
    A1 = np.minimum(1.0, C.FRONT_ALPHA_GAIN * layer(s["imgs"][1], s["P"][1, t]))
    return float((L0 * A1).sum() / max(L0.sum(), 1e-9))


def occlusion_run(s, prefilter=True):
    """First frame of a run of >= OCC_FRAMES consecutive frames with hidden >= OCC_HIDDEN, or -1."""
    run = 0
    for t in range(T):
        if prefilter and np.max(np.abs(s["P"][0, t] - s["P"][1, t])) > 6.0:
            run = 0
            continue
        run = run + 1 if hidden_fraction(s, t) >= C.OCC_HIDDEN else 0
        if run >= C.OCC_FRAMES:
            return t - C.OCC_FRAMES + 1
    return -1


def occlusion(rng, pool):
    """Real 2-digit scene, digit 1 aimed to cross digit 0 at frame tc; keep if the rule holds."""
    for attempt in range(1, 1_000_001):
        s = new_scene(rng, pool, nd=2)
        tc = int(rng.integers(C.TSTAR[0], C.TSTAR[1] + 1))
        v1 = rand_velocity(rng)
        u0 = s["P"][0, tc] - tc * v1                       # unfolded start that hits P0[tc] at tc
        sign = np.where(np.mod(u0, 2 * M) > M, -1.0, 1.0)
        s["P"][1, 0], s["V"][1, 0] = fold(u0), v1 * sign
        rollout(s["P"][1], s["V"][1], s["B"][1], 0)
        s["Pdraw"] = s["P"].copy()
        t0 = occlusion_run(s)
        if t0 >= 0:
            rel = float(np.linalg.norm(s["V"][0, t0] - s["V"][1, t0]))
            return s, {"t_star": t0, "k": 0, "extra": float(attempt), "rel_speed": rel}
    raise RuntimeError("occlusion: rule never satisfied")


def pan_frames(F, ts, vcam):
    G = F.copy()
    for t in range(ts, T):
        G[t] = ndimage.shift(F[t], (t - ts + 1) * vcam, order=1, mode="constant", cval=0.0)
    return G


# ----------------------------------------------------------------------------- groups
def _rng(*key):
    return np.random.default_rng(list(key))


def pack(s, frames, meta):
    nd = len(s["imgs"])
    P = np.full((2, T, 2), np.nan)
    Pd, V = P.copy(), P.copy()
    B = np.zeros((2, T), int)
    P[:nd], Pd[:nd], V[:nd], B[:nd] = s["P"], s["Pdraw"], s["V"], s["B"]
    return {"frames": quant(frames), "P": P, "Pdraw": Pd, "V": V, "B": B, "nd": nd,
            "t_star": meta.get("t_star", -1), "k": meta.get("k", -1),
            "extra": meta.get("extra", np.nan), "extra2": meta.get("rel_speed", np.nan)}


def group_base(seed, split, i):
    """Shared base real (must admit a valid fake-(b) frame) + fakes a, b, c."""
    pool = pools()[split]
    for att in range(1000):
        base = new_scene(_rng(seed, G_BASE, i, att), pool)
        if vchange_valid(base):
            break
    out = {"real_base": pack(base, render(base), {})}
    for name in ("teleport", "vchange", "jitter"):
        s, meta = FAKE_FN[name](base, _rng(seed, G_BASE, i, FAKE_KEY[name]))
        out[name] = pack(s, render(s), meta)
    return out


def group_bounce(seed, split, i):
    """Bounce base real (single-axis first bounce at t >= 5 inside the t* range) + fake d."""
    pool = pools()[split]
    for att in range(1000):
        base = new_scene(_rng(seed, G_BOUNCE, i, att), pool)
        if refl_candidates(base):
            break
    s, meta = wrongrefl(base, _rng(seed, G_BOUNCE, i, FAKE_KEY["wrongrefl"]))
    return {"real_bounce": pack(base, render(base), {}), "wrongrefl": pack(s, render(s), meta)}


def group_hard(seed, split, i):
    pool = pools()[split]
    out = {}
    s = new_scene(_rng(seed, G_ORD, i), pool)
    out["ordinary"] = pack(s, render(s), {})
    s, meta = occlusion(_rng(seed, G_OCC, i), pool)
    out["occlusion"] = pack(s, render(s), meta)
    r = _rng(seed, G_CUT, i)
    a, b = new_scene(r, pool), new_scene(r, pool)
    ts = int(r.integers(C.TSTAR[0], C.TSTAR[1] + 1))
    F = np.concatenate([render(a)[:ts], render(b)[ts:]])
    cut = {"imgs": a["imgs"], "P": a["P"], "V": a["V"], "B": a["B"], "Pdraw": a["Pdraw"]}
    out["cut"] = pack(cut, F, {"t_star": ts})
    r = _rng(seed, G_PAN, i)
    a = new_scene(r, pool)
    ts = int(r.integers(C.TSTAR[0], C.TSTAR[1] + 1))
    sp = r.uniform(*C.PAN_SPEED)
    vcam = sp * unit(r.uniform(0, 2 * np.pi))
    if BG is None:
        out["pan"] = pack(a, pan_frames(render(a), ts, vcam), {"t_star": ts, "extra": float(sp)})
    else:
        # textured world: the camera moves, so content (texture + digits) shifts by +(t-ts+1)*vcam
        cam = np.zeros((T, 2))
        cam[ts:] = -(np.arange(ts, T) - ts + 1)[:, None] * vcam[None, :]
        out["pan"] = pack(a, render(a, cam), {"t_star": ts, "extra": float(sp),
                                              "rel_speed": float(np.abs(cam).max())})
    return out


def group_valreal(seed, split, i):
    s = new_scene(_rng(seed, G_VALREAL, i), pools()[split])
    return {"valreal": pack(s, render(s), {})}


def _call(args):
    fn, seed, split, i = args
    return fn(seed, split, i)


def build(split, workers=4, seed=None):
    """Return {set_name: {field: array}} for the split. Deterministic, independent of workers.
    seed overrides the split's RNG root (fresh test set, doc 18 §11)."""
    if split == "test":
        root, n_fake, jobs = C.TEST_SEED, C.N_TEST, [(group_hard, C.N_TEST)]
    else:
        root, n_fake, jobs = C.VAL_SEED, C.N_VAL_FAKE, [(group_valreal, C.N_VAL_REAL)]
    seed = root if seed is None else seed
    jobs = [(group_base, n_fake), (group_bounce, n_fake)] + jobs
    sets = {}
    with Pool(workers) as pool:
        for fn, n in jobs:
            for item in pool.imap(_call, [(fn, seed, split, i) for i in range(n)], chunksize=8):
                for name, rec in item.items():
                    sets.setdefault(name, []).append(rec)
    return {name: {f: np.stack([r[f] for r in recs]) for f in recs[0]} for name, recs in sets.items()}


def save(split, sets):
    for name, d in sets.items():
        np.savez(os.path.join(C.DATA_DIR, f"{split}_{name}.npz"), **d)


def load(split, name):
    with np.load(os.path.join(C.DATA_DIR, f"{split}_{name}.npz")) as z:
        return {k: z[k] for k in z.files}


def train_batch(model_seed, step, n=C.BATCH):
    """Fresh real sequences from the train pool, keyed by (model seed, step): exact resume."""
    r = _rng(C.TRAIN_SEED, model_seed, step)
    pool = pools()["train"]
    return np.stack([quant(render(new_scene(r, pool))) for _ in range(n)])

