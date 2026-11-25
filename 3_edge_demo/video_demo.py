#!/usr/bin/env python3
"""MLEE edge demo, VIDEO version: a short clip through Vision-RWKV-Tiny on the laptop (FP32,
onnxruntime CPU) and on the OnePlus 15R NPU (QNN fp16 context binary) in ONE qnn-net-run call.

    python 3_edge_demo/video_demo.py --clip X.mp4 | --frames-dir DIR  [--n-frames 60] [--fps 30]
           [--route qnn] [--serial S] [--dry-run] [--open] [--out DIR] [--keep-stage] [--first]
    python 3_edge_demo/video_demo.py --from-run DIR [--open]      # rebuild a page, no device
    python 3_edge_demo/video_demo.py --cleanup [--serial S]       # remove /data/local/tmp/qnn/edge_demo

Steps: decode N frames (evenly spaced, or the first N) -> benchmark preprocessing on every frame
(common/preprocess.py::vrwkv_input = build_real_frames.py::preprocess) -> laptop FP32 features ->
phone: one directory push, one qnn-net-run call, one pull (engines/video_phone.py) -> per-frame
cosine, top-1 match, NPU ms -> one offline page (video_page.py) + results.json under
<out> (default ~/rwkv-work/demo_out/video_<ts>/).

--dry-run makes NO device calls: it prints every adb command, writes and validates the raws and the
input list, and simulates the phone (features = laptop features + tiny deterministic noise; NPU
times = the saved Nov 14 15R profile, cycled if N > 50). Every section of that page says DRY RUN.
The image demo (demo.py, run_phone_demo.sh) is not changed by this file. Conda env: esrgan.
"""
import argparse
import datetime
import io
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
for _p in (HERE, HERE / "common", HERE / "engines", REPO / "scripts"):
    sys.path.insert(0, str(_p))
import preprocess as P  # noqa: E402
from eval_outputs import cosine_rows, load_head  # noqa: E402
from phone_engine import PhoneError, decode_outputs, detect_host_os, load_manifest  # noqa: E402
import video_phone as VP  # noqa: E402
from video_page import render_video  # noqa: E402

CKPT = Path("~/rwkv-work/ckpt/vrwkv_t_in1k_224.pth").expanduser()
FIXTURE_CSV = Path("~/rwkv-work/demo_assets/release/eval_runs/eval_run_20261114_015513/fp16_qnn_profile.csv").expanduser()
LABELS = (HERE / "common" / "imagenet_classes.txt").read_text().splitlines()
QAIRT = "QAIRT 2.51 (phone libs 2.51.0.260929)"
MAX_FRAMES = 90
THUMB = 224   # the model input size, so the page player is sharp
NOISE_REL = 1e-3   # dry run: phone = host + N(0, (1e-3 * std(host))^2), seed 0


# ---------------------------------------------------------------- frames
def pick_indices(total, n, first=False):
    n = min(n, total)
    if first:
        return list(range(n))
    return [int(round(v)) for v in np.linspace(0, total - 1, n)]


def read_clip(path, n, first=False):
    """N PIL RGB frames from a video file (imageio-ffmpeg) and their source frame indices."""
    import imageio.v2 as imageio  # only this path needs imageio; --frames-dir does not
    rd = imageio.get_reader(str(path), format="FFMPEG")
    try:
        total = rd.count_frames()
        idx = pick_indices(total, n, first)
        frames = [Image.fromarray(np.asarray(rd.get_data(i))).convert("RGB") for i in idx]
    finally:
        rd.close()
    return frames, idx


def read_frames_dir(d, n, first=False):
    files = sorted([p for p in Path(d).iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg")])
    if not files:
        raise SystemExit(f"no .png/.jpg frames in {d}")
    idx = pick_indices(len(files), n, first)
    return [Image.open(files[i]).convert("RGB") for i in idx], idx


def preprocess_frame(img):
    """The benchmark preprocessing, by the same path demo.py uses (no re-implementation)."""
    return P.vrwkv_input(img)


def thumb_jpeg(img):
    """JPEG bytes of the model's view: the centre square the 256-resize + 224-crop keeps, at THUMB px."""
    w, h = img.size
    s = min(w, h) * 224 / 256
    l, t = (w - s) / 2, (h - s) / 2
    im = img.crop((round(l), round(t), round(l + s), round(t + s))).resize((THUMB, THUMB), Image.BICUBIC)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=82)
    return buf.getvalue()


# ---------------------------------------------------------------- metrics
def head_probs(feats, w, b):
    """Classifier head on (N, 192, 14, 14) features: global average pool over the 14x14 patches,
    then the checkpoint's 1000-way linear layer, then softmax. Returns (N, 1000) probabilities."""
    pooled = feats.reshape(feats.shape[0], 192, -1).mean(axis=2)
    logits = pooled @ w.T + b
    z = logits - logits.max(axis=1, keepdims=True)
    return np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)


def top3(p):
    """[[label, prob], ...] for the three most likely classes of one frame."""
    k = np.argsort(-p)[:3]
    return [[LABELS[j], round(float(p[j]), 4)] for j in k]


def class_evidence(feats, w, k):
    """Per-patch contribution to the score of class k[i] for each frame: the head averages the 196
    patch descriptions and then applies a linear layer, so score = mean over patches of (w_k . f_patch)
    + bias exactly. Returns w_k . f_patch for every patch, shape (N, 196), rounded for the page."""
    f = feats.reshape(feats.shape[0], 192, -1).astype(np.float64)
    return np.round(np.einsum("ncp,nc->np", f, w[k].astype(np.float64)), 3)


def patch_strength(feats):
    """Per-patch feature strength: L2 norm of the 192 values at each of the 14x14 patch positions,
    rounded for the page. Shape (N, 196)."""
    nrm = np.sqrt((feats.reshape(feats.shape[0], 192, -1).astype(np.float64) ** 2).sum(axis=1))
    return np.round(nrm, 3)


def metrics(host, phone, npu_ms, host_ms, w, b, fps, overhead, total_wall_ms, model_bytes):
    n = len(host)
    cos = cosine_rows(phone, host)
    hP, pP = head_probs(host, w, b), head_probs(phone, w, b)
    hk, pk = hP.argmax(axis=1), pP.argmax(axis=1)
    hp, pp = hP[np.arange(n), hk], pP[np.arange(n), pk]
    hmap, pmap = patch_strength(host), patch_strength(phone)
    hcam, pcam = class_evidence(host, w, hk), class_evidence(phone, w, pk)
    budget = 1000.0 / fps
    frames = [{"i": i, "host_class": int(hk[i]), "host_label": LABELS[hk[i]], "host_prob": float(hp[i]),
               "phone_class": int(pk[i]), "phone_label": LABELS[pk[i]], "phone_prob": float(pp[i]),
               "match": bool(hk[i] == pk[i]), "cosine": float(cos[i]), "npu_ms": float(npu_ms[i]),
               "host_ms": float(host_ms[i]), "warmup": i == 0,
               "host_top3": top3(hP[i]), "phone_top3": top3(pP[i]),
               "host_map": hmap[i].tolist(), "phone_map": pmap[i].tolist(),
               "host_cam": hcam[i].tolist(), "phone_cam": pcam[i].tolist()} for i in range(n)]
    steady = np.asarray(npu_ms[1:] if n > 1 else npu_ms, dtype=np.float64)  # frame 0 = warm-up (A2)
    S = {"n": n, "agree": int((hk == pk).sum()), "cos_min": float(cos.min()), "cos_mean": float(cos.mean()),
         "npu_n": int(len(steady)), "npu_mean_ms": float(steady.mean()), "npu_median_ms": float(np.median(steady)),
         "npu_p95_ms": float(np.percentile(steady, 95)), "eff_fps": float(1000.0 / steady.mean()),
         "budget_ms": budget, "within_budget": int((steady <= budget).sum()),
         "host_changes": int((hk[1:] != hk[:-1]).sum()), "phone_changes": int((pk[1:] != pk[:-1]).sum()),
         "host_mean_ms": float(np.mean(host_ms)), "model_bytes": model_bytes, "overhead": overhead,
         "total_wall_ms": total_wall_ms}
    return frames, S


# ---------------------------------------------------------------- page + results
def write_outputs(out, R, thumbs, rebuilt_from=None):
    out.mkdir(parents=True, exist_ok=True)
    (out / "index.html").write_text(render_video(R, thumbs, rebuilt_from=rebuilt_from), encoding="utf-8")
    (out / "results.json").write_text(json.dumps(R, indent=2, default=str))
    print(f"[page] {(out / 'index.html').resolve()}", flush=True)
    try:  # the presentation deck; a deck failure must never break the run
        from deck_page import render_deck
        (out / "deck.html").write_text(render_deck(R, thumbs, rebuilt_from=rebuilt_from), encoding="utf-8")
        print(f"[deck] {(out / 'deck.html').resolve()}", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"[deck] WARNING: deck.html not written: {type(e).__name__}: {e}", flush=True)
    return out / "index.html"


def open_page(page, host_os, ts):
    if host_os == "native":
        if shutil.which("xdg-open"):
            subprocess.Popen(["xdg-open", str(page)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            print(f"[open] xdg-open {page}")
        else:
            print("[open] xdg-open not found; open the page path above in a browser")
        return
    pages = Path("/mnt/c/rwkv-demo-stage/pages")
    pages.mkdir(parents=True, exist_ok=True)
    dst = pages / f"video_{ts}.html"
    dst.write_bytes(Path(page).read_bytes())
    win = subprocess.run(["wslpath", "-w", str(dst)], capture_output=True, text=True).stdout.strip()
    subprocess.run(["/mnt/c/WINDOWS/explorer.exe", win])  # explorer returns 1 even on success
    print(f"[open] explorer.exe {win}")


def load_thumbs(out, n):
    return [(out / "thumbs" / f"frame_{i:03d}.jpg").read_bytes() for i in range(n)]


# ---------------------------------------------------------------- modes
def rebuild(run_dir, do_open):
    """--from-run: recompute everything from the saved files of a previous run. No device calls."""
    run_dir = Path(run_dir).expanduser().resolve()
    R = json.loads((run_dir / "results.json").read_text())
    run, n = R["run"], R["summary"]["n"]
    host = np.load(run_dir / "host_feats.npy")
    host_ms = [f["host_ms"] for f in R["frames"]]
    if run["mode"] == "dry":
        phone = np.load(run_dir / "phone" / "sim_phone_feats.npy")
        lat = VP.fixture_times(Path(R["latency"]["fixture_csv"]), n)
    else:
        a = dict(load_manifest()["assets"]["vrwkv_qnn"])
        phone, _ = decode_outputs(run_dir / "phone" / "pull" / "out", a, n=n)
        lat = VP.npu_times(run_dir / "phone", n, call_ms=R["summary"]["overhead"]["call_ms"], viewer="auto")
    w, b = load_head(CKPT)
    frames, S = metrics(host, phone, lat["ms"], host_ms, w, b, run["fps"], R["summary"]["overhead"],
                        R["summary"]["total_wall_ms"], R["summary"]["model_bytes"])
    lat.update(warmup_ms=lat["ms"][0], fixture_csv=R["latency"].get("fixture_csv"))
    R2 = dict(R, frames=frames, summary=S, latency={k: v for k, v in lat.items() if k != "ms"} | {"per_frame_ms": lat["ms"]},
              rebuilt_from=str(run_dir))
    out = run_dir / f"rebuilt_{datetime.datetime.now():%Y%m%d_%H%M%S}"
    page = write_outputs(out, R2, load_thumbs(run_dir, n), rebuilt_from=run_dir)
    if do_open:
        open_page(page, detect_host_os(), out.name)
    return 0


def main():
    ap = argparse.ArgumentParser(description="Vision-RWKV video demo: laptop FP32 vs OnePlus 15R NPU, one call per clip")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--clip", type=Path, help="video file (mp4; needs imageio-ffmpeg)")
    src.add_argument("--frames-dir", type=Path, help="folder of PNG/JPG frames (no ffmpeg needed)")
    src.add_argument("--from-run", type=Path, help="rebuild the page of a previous run dir (no device)")
    src.add_argument("--cleanup", action="store_true", help="remove /data/local/tmp/qnn/edge_demo on the phone, nothing else")
    ap.add_argument("--n-frames", type=int, default=60, help=f"frames to use (default 60, max {MAX_FRAMES})")
    ap.add_argument("--first", action="store_true", help="take the first N frames instead of N evenly spaced ones")
    ap.add_argument("--fps", type=float, default=30.0, help="clip frame rate; budget = 1000 / fps ms (default 30)")
    ap.add_argument("--route", choices=["qnn", "snpe"], default="qnn", help="qnn only for now (snpe is a hook)")
    ap.add_argument("--serial", default=None, help="adb serial (else $ADB_SERIAL, else the single attached device)")
    ap.add_argument("--adb", default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--keep-stage", action="store_true", help="keep staged raws / the C: stage dir after the run")
    ap.add_argument("--open", action="store_true")
    ap.add_argument("--out", type=Path, default=None, help="run dir (default ~/rwkv-work/demo_out/video_<ts>/)")
    ap.add_argument("--host-os", choices=["auto", "wsl", "native"], default="auto")
    args = ap.parse_args()
    serial = args.serial or __import__("os").environ.get("ADB_SERIAL") or None
    host_os = detect_host_os() if args.host_os == "auto" else args.host_os

    if args.from_run:
        return rebuild(args.from_run, args.open)
    if args.cleanup:
        vp = VP.VideoPhone(adb=args.adb, dry_run=args.dry_run, stage=Path("/tmp"), serial=serial, host_os=host_os)
        try:
            print(vp.cleanup())
        except PhoneError as e:
            print(f"[cleanup] STOP: {e}")
            return 1
        return 0
    if not (args.clip or args.frames_dir):
        ap.error("give --clip or --frames-dir (or --from-run / --cleanup)")
    if not 1 <= args.n_frames <= MAX_FRAMES:
        ap.error(f"--n-frames must be 1..{MAX_FRAMES}")

    t_start = time.perf_counter()
    now = datetime.datetime.now().astimezone()  # local time of the launcher (present.sh sets TZ=Asia/Kolkata)
    ts, tz = now.strftime("%Y%m%d_%H%M%S"), now.strftime("%z")
    out = (args.out or Path(f"~/rwkv-work/demo_out/video_{ts}")).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)

    # 1. frames + benchmark preprocessing
    if args.clip:
        frames, idx = read_clip(args.clip, args.n_frames, args.first)
        clip_name = Path(args.clip).name
    else:
        frames, idx = read_frames_dir(args.frames_dir, args.n_frames, args.first)
        clip_name = Path(args.frames_dir).name + "/ (frames dir)"
    n = len(frames)
    if n < args.n_frames:
        print(f"[frames] source has only {n} frames; using all of them")
    xs = np.stack([preprocess_frame(f) for f in frames])  # (N,1,3,224,224) float32 NCHW
    np.save(out / "inputs.npy", xs)
    (out / "thumbs").mkdir(exist_ok=True)
    thumbs = [thumb_jpeg(f) for f in frames]
    for i, jb in enumerate(thumbs):
        (out / "thumbs" / f"frame_{i:03d}.jpg").write_bytes(jb)
    print(f"[frames] {n} frames from {clip_name} ({'first' if args.first else 'evenly spaced'}: {idx[0]}..{idx[-1]}); "
          f"tensors {xs.shape[1:]} float32", flush=True)

    # 2. laptop FP32 reference
    from host_engine import HostEngine
    host_eng = HostEngine(models=("vrwkv",))
    info = host_eng.info()
    feats, host_ms = [], []
    for i, x in enumerate(xs):
        y, t = host_eng.run("vrwkv", x, repeats=1, warmup=1 if i == 0 else 0)
        feats.append(y[0]); host_ms.append(t[0])
    host = np.stack(feats)
    np.save(out / "host_feats.npy", host)
    print(f"[host] {n} frames, mean {np.mean(host_ms):.1f} ms/frame (onnxruntime CPU)", flush=True)

    # 3. phone (or its dry-run simulation)
    man = load_manifest()
    a = man["assets"]["vrwkv_qnn"]
    try:
        stage = VP.choose_stage(out, host_os, args.dry_run, ts)
        vp = VP.VideoPhone(adb=args.adb, dry_run=args.dry_run, stage=stage, serial=serial, host_os=host_os,
                           manifest=man, tag=ts, keep_stage=args.keep_stage)
        print(f"[phone] {'DRY RUN: no device calls; ' if args.dry_run else ''}stage {stage}; phone dir {vp.run_dev}", flush=True)
        r = vp.run_clip(xs, route=args.route)
        vp.finish_stage(out / "phone")
        if args.dry_run:
            rng = np.random.default_rng(0)
            phone = (host + rng.standard_normal(host.shape).astype(np.float32) * NOISE_REL * host.std()).astype(np.float32)
            (out / "phone").mkdir(exist_ok=True)
            np.save(out / "phone" / "sim_phone_feats.npy", phone)
            lat = VP.fixture_times(FIXTURE_CSV, n)
            lat["fixture_csv"] = str(FIXTURE_CSV)
            device_line = "not run (dry run)"
        else:
            phone = r["outputs"]
            np.save(out / "phone" / "phone_feats.npy", phone)
            lat = VP.npu_times(out / "phone", n, call_ms=r["call_ms"], viewer="auto", log=print)
            device_line = r["doctor"]["device_line"]
    except PhoneError as e:
        print(f"[phone] STOP: {e}")
        (out / "error.txt").write_text(str(e))
        print(f"[phone] fallback: the image demo still works: bash 3_edge_demo/run_phone_demo.sh")
        return 1
    print(f"[phone] timing method: {lat['label']}", flush=True)

    # 4. metrics, page, results.json
    w, b = load_head(CKPT)
    overhead = {"push_ms": r.get("push_ms"), "bin_push_ms": r.get("bin_push_ms"), "call_ms": r.get("call_ms"),
                "pull_ms": r.get("pull_ms"), "binary_pushed": r.get("binary_pushed")}
    total_ms = (time.perf_counter() - t_start) * 1000.0
    frames_m, S = metrics(host, phone, lat["ms"], host_ms, w, b, args.fps, overhead, total_ms, a["bytes"])
    R = {"run": {"timestamp": ts, "tz": tz, "mode": "dry" if args.dry_run else "live", "device_line": device_line,
                 "serial": r.get("serial"), "route": args.route, "asset": a["file"], "qairt": QAIRT,
                 "host_os": host_os, "host_cpu": f"{info['cpu']}, {info['logical_cpus']} logical CPUs, onnxruntime {info['onnxruntime']}",
                 "clip": str(args.clip or args.frames_dir), "clip_name": clip_name, "source_frame_indices": idx,
                 "frame_pick": "first N" if args.first else "evenly spaced", "fps": args.fps, "out_dir": str(out),
                 "phone_dir": r.get("device_run_dir"), "stage": str(stage)},
         "latency": {k: v for k, v in lat.items() if k != "ms"} | {"warmup_ms": lat["ms"][0], "per_frame_ms": lat["ms"]},
         "frames": frames_m, "summary": S, "adb_commands": r["commands"],
         "sources": {"preprocess": "2_qnn_hardware_deployment/build_real_frames.py::preprocess via common/preprocess.py::vrwkv_input",
                     "head": "scripts/eval_outputs.py::load_head", "npu_ms": lat["source"],
                     "reference": "docs/18 run B: 26.66 ms mean NetRun, cosine 0.999995 mean (OnePlus 15R, Nov 14)"}}
    page = write_outputs(out, R, thumbs)
    print(f"[result] agreement {S['agree']}/{S['n']}, min cosine {S['cos_min']:.6f}, NPU mean {S['npu_mean_ms']:.2f} ms "
          f"(warm-up excluded), {S['eff_fps']:.1f} fps, {S['within_budget']}/{S['npu_n']} within {S['budget_ms']:.1f} ms")
    if args.open:
        open_page(page, host_os, ts)
    return 0


if __name__ == "__main__":
    sys.exit(main())
