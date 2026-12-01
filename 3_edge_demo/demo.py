#!/usr/bin/env python3
"""MLEE edge demo: Vision-RWKV-Tiny (our model) + Real-ESRGAN x4 (heavy showcase), host vs phone NPU.

    python 3_edge_demo/demo.py --image X.jpg --engine host|phone [--dry-run] [--models vrwkv,esrgan]
           [--route auto|qnn|snpe] [--repeats 20] [--open] [--out ~/rwkv-work/demo_out] [--adb PATH]

Always runs the host reference (onnxruntime CPU). With --engine phone also runs the OnePlus 15R
NPU through adb.exe (3_edge_demo/engines/phone_engine.py). Writes one static HTML page
(images base64-embedded) + results.json under <out>/<timestamp>/ and opens it with explorer.exe
when --open. Every number on the page carries its source (this run / PLAN.md / docs / release).
Conda env: esrgan.
"""
import argparse
import base64
import datetime
import html
import io
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE / "common"))
sys.path.insert(0, str(HERE / "engines"))
sys.path.insert(0, str(REPO / "scripts"))
import preprocess as P  # noqa: E402
from count_macs import count  # noqa: E402
from eval_outputs import load_head  # noqa: E402
from host_engine import HostEngine  # noqa: E402
from phone_engine import detect_host_os  # noqa: E402

CKPT = Path("~/rwkv-work/ckpt/vrwkv_t_in1k_224.pth").expanduser()
LABELS = (HERE / "common" / "imagenet_classes.txt").read_text().splitlines()
REF = json.loads((HERE / "common" / "reference_numbers.json").read_text())
QAIRT = "QAIRT 2.51 (phone libs 2.51.0.260929; AI Hub 2.51.0.260929181845)"
NOT_RUN = {"host": "not run (host only)", "dry": "not run (dry run)"}


# ---------------------------------------------------------------- metrics
def top5(feats, w, b):
    pooled = feats.reshape(feats.shape[0], 192, -1).mean(axis=2)
    logits = pooled @ w.T + b
    z = logits - logits.max(axis=1, keepdims=True)
    p = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
    idx = np.argsort(-p[0])[:5]
    return [{"class": int(i), "label": LABELS[i], "prob": float(p[0, i])} for i in idx]


def cosine(a, b):
    a = a.astype(np.float64).ravel(); b = b.astype(np.float64).ravel()
    return float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12))


def psnr(ref, dev):
    a = np.clip(ref.astype(np.float64), 0, 1); b = np.clip(dev.astype(np.float64), 0, 1)
    mse = float(np.mean((a - b) ** 2))
    return float("inf") if mse == 0 else 10 * np.log10(1 / mse)


def stats(ms):
    return {"median_ms": float(np.median(ms)), "mean_ms": float(np.mean(ms)), "min_ms": float(np.min(ms)),
            "max_ms": float(np.max(ms)), "n": len(ms), "all_ms": [round(v, 2) for v in ms]}


# ---------------------------------------------------------------- html helpers
def b64(img, scale_to=None, resample=Image.NEAREST):
    if scale_to:
        img = img.resize((scale_to, scale_to), resample)
    buf = io.BytesIO(); img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def fmt(v, unit="", nd=2):
    if v is None:
        return "n/a"
    if isinstance(v, str):
        return html.escape(v)
    return f"{v:,.{nd}f}{unit}"


def top5_rows(h5, p5):
    rows = []
    for i in range(5):
        a = h5[i] if h5 else None
        b = p5[i] if isinstance(p5, list) else None
        rows.append("<tr>"
                    f"<td>{html.escape(a['label'])}</td><td class='num'>{a['prob'] * 100:.1f}%</td>"
                    + (f"<td>{html.escape(b['label'])}</td><td class='num'>{b['prob'] * 100:.1f}%</td>" if b
                       else f"<td colspan='2' class='na'>{html.escape(p5) if isinstance(p5, str) else 'n/a'}</td>")
                    + "</tr>")
    return "\n".join(rows)


CSS = """
body{font-family:Segoe UI,Helvetica,Arial,sans-serif;margin:24px;background:#f6f7f9;color:#1b1f24}
h1{margin:0 0 4px} .sub{color:#555;margin-bottom:18px}
.panel{background:#fff;border:1px solid #d9dde3;border-radius:10px;padding:18px 22px;margin-bottom:22px}
.panel h2{margin:0 0 12px;font-size:1.35em} .row{display:flex;gap:22px;flex-wrap:wrap;align-items:flex-start}
figure{margin:0;text-align:center} figcaption{font-size:.85em;color:#555;margin-top:4px}
.strip{display:flex;gap:1.3%;flex-wrap:nowrap;align-items:flex-start} .strip figure{width:24%}
img.sq{width:100%;height:auto;aspect-ratio:1/1;image-rendering:pixelated;border:1px solid #ccc}
img.sm{width:224px;height:224px;border:1px solid #ccc}
table{border-collapse:collapse;font-size:.95em} th,td{border:1px solid #d9dde3;padding:5px 10px;text-align:left}
th{background:#eef1f5} td.num{text-align:right;font-variant-numeric:tabular-nums} td.na{color:#888;font-style:italic}
.big{font-size:1.6em;font-weight:600} .src{font-size:.8em;color:#777}
.foot{background:#fff8e6;border:1px dashed #d1a640} .warn{color:#8a5a00}
"""


def render(R, imgs):
    v, e, run = R["vrwkv"], R["esrgan"], R["run"]
    ph = R["phone_status"]  # "ok" | "host" | "dry"
    na = NOT_RUN.get(ph, "n/a")
    vp, ep = v.get("phone") or {}, e.get("phone") or {}
    vh, eh = v["host"], e["host"]

    def pval(d, key, unit="", nd=2):
        return fmt(d.get(key), unit, nd) if ph == "ok" and d else f"<span class='na'>{na}</span>"

    s26e, s26v, d18, a15 = REF["esrgan_s26"], REF["vrwkv_s26"], REF["vrwkv_15r_doc18"], REF["esrgan_15r_adi"]
    n_out = vp.get("cosine_n") if ph == "ok" else None
    cos_n = f"{n_out} output{'' if n_out == 1 else 's'}" if isinstance(n_out, int) else "- outputs"
    speedup = (eh["median_ms"] / ep["per_frame_ms"]) if ph == "ok" and ep.get("per_frame_ms") else None
    label = f"<div class='warn'>{html.escape(ep.get('label', ''))}</div>" if ph == "ok" and ep.get("label") else ""
    page = f"""<!DOCTYPE html><html><head><meta charset='utf-8'><title>MLEE edge demo {run['timestamp']}</title>
<style>{CSS}</style></head><body>
<h1>Vision-RWKV on the Hexagon NPU: live demo</h1>
<div class='sub'>Device: <b>{html.escape(run['device_line'])}</b> &nbsp;|&nbsp; {html.escape(QAIRT)} &nbsp;|&nbsp; {run['timestamp']}
&nbsp;|&nbsp; engine: {run['engine']}{' (dry run)' if run['dry_run'] else ''} &nbsp;|&nbsp; input: {html.escape(Path(run['image']).name)}
&nbsp;|&nbsp; host: {html.escape(run['host_cpu'])}</div>

<div class='panel'><h2>Our model: Vision-RWKV-Tiny (MLEE project)</h2>
<div class='row'>
<figure><img class='sm' src='{imgs['vrwkv_in']}'><figcaption>input (centre crop, 224x224 mmcls pipeline)</figcaption></figure>
<div>
<table><tr><th colspan='2'>host FP32 (onnxruntime CPU)</th><th colspan='2'>phone NPU ({html.escape(vp.get('route', 'qnn/snpe'))})</th></tr>
{top5_rows(vh['top5'], vp.get('top5') if ph == 'ok' else na)}</table>
<p class='src'>top-5 ImageNet-1k classes, softmax of the reattached classifier head (GAP + head.fc from the pretrained checkpoint)</p>
</div></div>
<table style='margin-top:12px'>
<tr><th>metric</th><th>phone NPU</th><th>laptop CPU (onnxruntime, {run['host_cpu_threads']} threads)</th><th>source</th></tr>
<tr><td>per-frame time (phone: differential, R={run['repeats']}; laptop: median)</td><td class='num'>{pval(vp, 'per_frame_ms', ' ms')}</td><td class='num'>{fmt(vh['median_ms'], ' ms')} (median of {vh['n']})</td><td class='src'>this run</td></tr>
<tr><td>adb round trip, 1 frame (push-free, single call)</td><td class='num'>{pval(vp, 'round_trip_ms', ' ms', 0)}</td><td class='num'>-</td><td class='src'>this run</td></tr>
<tr><td>cosine phone vs host FP32 features (mean over {cos_n})</td><td class='num'>{pval(vp, 'cosine_mean', '', 6)}</td><td class='num'>-</td><td class='src'>this run</td></tr>
<tr><td>model size on the phone</td><td class='num'>{fmt(vp.get('asset_bytes', REF['model_sizes_bytes']['vrwkv_cumsum_fp16_htp.SM8845.bin']) / 1e6, ' MB')} ({html.escape(vp.get('file', 'vrwkv_cumsum_fp16_htp.SM8845.bin'))})</td><td class='num'>{fmt(REF['model_sizes_bytes']['vrwkv_tiny_cumsum.onnx'] / 1e6, ' MB')} (ONNX)</td><td class='src'>release / local file</td></tr>
<tr><td>graph</td><td colspan='2'>cumsum Bi-WKV graph, 2,288 ONNX ops, fp16 HTP context binary (QNN) or FP32 DLC (SNPE)</td><td class='src'>docs/14, docs/18</td></tr>
</table></div>

<div class='panel'><h2>Heavy showcase: Real-ESRGAN x4 (RRDBNet, 16.7 M params)</h2>
<div class='strip'>
<figure><img class='sq' src='{imgs['esrgan_in']}'><figcaption>input 128x128 (shown x4 nearest)</figcaption></figure>
<figure><img class='sq' src='{imgs['esrgan_phone']}'><figcaption>phone NPU output 512x512{'' if ph == 'ok' else ' (' + na + ')'}</figcaption></figure>
<figure><img class='sq' src='{imgs['esrgan_host']}'><figcaption>host CPU output 512x512 (reference)</figcaption></figure>
<figure><img class='sq' src='{imgs['esrgan_orig']}'><figcaption>original 512x512 (before 4x downsampling)</figcaption></figure>
</div>
<table style='margin-top:12px'>
<tr><th>metric</th><th>phone NPU ({html.escape(ep.get('route', 'snpe/qnn'))})</th><th>laptop CPU (onnxruntime, {run['host_cpu_threads']} threads)</th><th>source</th></tr>
<tr><td>work per frame</td><td class='num' colspan='2'>{fmt(e['gmac_per_frame'], ' GMAC', 1)} ({e['macs']:,} multiply-accumulates, 1x3x128x128 to 1x3x512x512)</td><td class='src'>count_macs.py on the ONNX (= analytic, PLAN.md P1)</td></tr>
<tr><td>per-frame time</td><td class='num'>{pval(ep, 'per_frame_ms', ' ms')}{label}</td><td class='num'>{fmt(eh['median_ms'], ' ms')} (median of {eh['n']}, mean {fmt(eh['mean_ms'], ' ms')})</td><td class='src'>this run</td></tr>
<tr><td>speed-up NPU vs laptop CPU</td><td class='num big'>{fmt(speedup, 'x', 1) if speedup else "<span class='na'>" + na + "</span>"}</td><td class='num'>1x</td><td class='src'>this run</td></tr>
<tr><td>effective throughput</td><td class='num'>{pval(ep, 'gmac_per_s', ' GMAC/s', 0)}</td><td class='num'>{fmt(eh['gmac_per_s'], ' GMAC/s', 0)}</td><td class='src'>GMAC/frame / time</td></tr>
<tr><td>PSNR phone vs host output</td><td class='num'>{pval(ep, 'psnr_db', ' dB')}</td><td class='num'>-</td><td class='src'>this run</td></tr>
<tr><td>adb round trip, 1 frame</td><td class='num'>{pval(ep, 'round_trip_ms', ' ms', 0)}</td><td class='num'>-</td><td class='src'>this run</td></tr>
<tr><td>model size on the phone</td><td class='num'>{fmt(ep.get('asset_bytes', REF['model_sizes_bytes']['esrgan_x4_128_htp.SM8845.bin']) / 1e6, ' MB')} ({html.escape(ep.get('file', 'esrgan_x4_128_htp.SM8845.bin'))})</td><td class='num'>{fmt(REF['model_sizes_bytes']['esrgan_x4_128.onnx'] / 1e6, ' MB')} (ONNX)</td><td class='src'>release edge-demo-esrgan-sm8845-2026-11-17 (qnn) or AI Hub compile jpr7xnneg (snpe) / local</td></tr>
</table></div>

<div class='panel foot'><h2>Cloud reference, different chip: AI Hub Galaxy S26 (SM8850)</h2>
<p class='warn'>These are NOT OnePlus 15R numbers. Same model files' graphs compiled by AI Hub with QAIRT 2.51 and run on a hosted Galaxy S26.</p>
<table>
<tr><th>model</th><th>fastest of 100 (AI Hub estimate)</th><th>median</th><th>layers on NPU</th><th>accuracy vs host</th><th>jobs / source</th></tr>
<tr><td>Real-ESRGAN x4, 128 to 512</td><td class='num'>{s26e['estimated_ms_min_of_100'][0]:.2f} / {s26e['estimated_ms_min_of_100'][1]:.2f} ms</td><td class='num'>{s26e['median_ms'][0]:.2f} / {s26e['median_ms'][1]:.2f} ms</td><td>{s26e['layers_npu']}</td><td>PSNR 68.3 to 69.2 dB (job {s26e['psnr_vs_host_db']['job']})</td><td class='src'>{', '.join(s26e['jobs'])}; {html.escape(s26e['source'])}</td></tr>
<tr><td>Vision-RWKV-Tiny cumsum, 224</td><td class='num'>{s26v['estimated_ms_min_of_100'][0]:.3f} / {s26v['estimated_ms_min_of_100'][1]:.3f} ms</td><td class='num'>{s26v['median_ms'][0]:.3f} / {s26v['median_ms'][1]:.3f} ms</td><td>{s26v['layers_npu']}</td><td>cosine mean {s26v['device_cosine_vs_host']['mean']} / min {s26v['device_cosine_vs_host']['min']} (job {s26v['device_cosine_vs_host']['job']}, 50 frames)</td><td class='src'>{', '.join(s26v['jobs'])}; {html.escape(s26v['source'])}</td></tr>
</table>
<p class='src'>OnePlus 15R record for Vision-RWKV (docs/18, run B 2026-11-14): QNN fp16 {d18['fp16_qnn_mean_ms']} ms mean / {d18['fp16_qnn_p50_ms']} ms p50 per frame, cosine {d18['cosine_mean']} mean / {d18['cosine_min']} min, top-1 {d18['top1_50']}; SNPE FP32 {d18['fp32_snpe_mean_ms']} ms.
Laptop CPU ESRGAN record (PLAN.md P1): {REF['host_cpu_esrgan_p1']['mean_ms']} ms mean. Timing method on the phone: host wall clock around single adb calls, differential (T(R+1) - T(1)) / R, runtime-reported profiles saved for later extraction.</p>
</div>
<div class='panel foot'><h2>Earlier 15R run (Aditya, 17 Nov, release {html.escape(a15['release'])})</h2>
<p>Real-ESRGAN x4 on the OnePlus 15R with the same SM8845 context binary: about <b>{a15['ms_per_frame_approx']} ms/frame</b>, PSNR vs host <b>{a15['psnr_vs_host_db']['kodim23']:.2f} / {a15['psnr_vs_host_db']['kodim19']:.2f} dB</b> (kodim23 / kodim19). <span class='src'>{html.escape(a15['source'])}</span></p></div>
<p class='src'>results.json next to this page holds every number with its source. Branch demo/edge-showcase, 3_edge_demo/demo.py.</p>
</body></html>"""
    return page


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--engine", choices=["host", "phone"], default="host")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--models", default="vrwkv,esrgan")
    ap.add_argument("--route", choices=["auto", "qnn", "snpe"], default="auto")
    ap.add_argument("--repeats", type=int, default=20, help="phone repeats R (and host repeats by default)")
    ap.add_argument("--host-repeats", type=int, default=None, help="host reference repeats (default = --repeats)")
    ap.add_argument("--host-os", choices=["auto", "wsl", "native"], default="auto",
                    help="auto: wsl if /proc/version mentions microsoft, else native")
    ap.add_argument("--open", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("~/rwkv-work/demo_out").expanduser())
    ap.add_argument("--adb", default=None)
    ap.add_argument("--no-sha", action="store_true", help="skip asset sha256 check (phone)")
    args = ap.parse_args()
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    host_os = detect_host_os() if args.host_os == "auto" else args.host_os
    host_reps = args.host_repeats or args.repeats
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out = args.out / ts
    out.mkdir(parents=True, exist_ok=True)
    log_lines = []

    def log(s):
        print(s, flush=True); log_lines.append(s)

    # 1. inputs
    img = P.load_rgb(args.image)
    sq = P.centre_square(img)
    xs, pics = {}, {}
    if "vrwkv" in models:
        xs["vrwkv"] = P.vrwkv_input(sq)
        pics["vrwkv_in"] = sq.resize((224, 224), Image.BICUBIC)
    if "esrgan" in models:
        xs["esrgan"], small, big = P.esrgan_input(sq)
        pics["esrgan_in"], pics["esrgan_orig"] = small, big
    log(f"[input] {args.image} {img.size} -> square {sq.size}; models {models}")

    # 2. host reference (always)
    host = HostEngine(models=tuple(models))
    hinfo = host.info()
    w, b = load_head(CKPT)
    R = {"run": {"timestamp": ts, "engine": args.engine, "dry_run": args.dry_run, "image": str(args.image),
                 "image_size": list(img.size), "models": models, "route": args.route, "repeats": args.repeats, "host_repeats": host_reps, "host_os": host_os,
                 "host_cpu": f"{hinfo['cpu']}, {hinfo['logical_cpus']} logical CPUs, onnxruntime {hinfo['onnxruntime']}",
                 "host_cpu_threads": hinfo["logical_cpus"], "device_line": "host only (no phone)", "qairt": QAIRT},
         "vrwkv": {}, "esrgan": {}, "phone_status": "host", "sources": {}}
    if "vrwkv" in models:
        feats, ms = host.run("vrwkv", xs["vrwkv"], repeats=host_reps)
        R["vrwkv"]["host"] = {**stats(ms), "top5": top5(feats, w, b)}
        R["vrwkv"]["host_feats_shape"] = list(feats.shape)
        log(f"[host vrwkv] median {np.median(ms):.1f} ms; top-1 {R['vrwkv']['host']['top5'][0]['label']} "
            f"{R['vrwkv']['host']['top5'][0]['prob'] * 100:.1f}%")
    if "esrgan" in models:
        import onnx
        macs = count(onnx.load(str(host.paths["esrgan"])))[0]
        sr, ms = host.run("esrgan", xs["esrgan"], repeats=host_reps)
        R["esrgan"]["macs"], R["esrgan"]["gmac_per_frame"] = int(macs), macs / 1e9
        R["esrgan"]["host"] = {**stats(ms), "gmac_per_s": macs / 1e9 / (np.median(ms) / 1000)}
        pics["esrgan_host"] = P.nchw01_to_image(sr)
        pics["esrgan_host"].save(out / "esrgan_host_512.png")
        log(f"[host esrgan] median {np.median(ms):.1f} ms = {R['esrgan']['host']['gmac_per_s']:.0f} GMAC/s")

    # 3. phone
    if args.engine == "phone":
        from phone_engine import MissingAsset, PhoneEngine, PhoneError
        eng = PhoneEngine(adb=args.adb, dry_run=args.dry_run, tag=ts, log=log, host_os=host_os,
                          stage_dir=None if host_os == "wsl" else out / "phone")
        R["run"]["adb"] = eng.adb_w
        R["run"]["stage"] = str(eng.stage)
        try:
            doc = eng.doctor()
            R["doctor"] = doc
            if args.dry_run:
                R["phone_status"] = "dry"
                R["dry_run"] = eng.dry_report(models, args.route, args.repeats, xs, verify_sha=not args.no_sha)
            else:
                R["run"]["device_line"] = doc["device_line"]
                R["phone_status"] = "ok"
                for m in models:
                    try:
                        r = eng.run_model(m, xs[m], route=args.route, repeats=args.repeats,
                                          verify_sha=not args.no_sha)
                    except MissingAsset as ex:
                        log(f"[phone {m}] SKIPPED: {ex}")
                        R[m]["phone"] = {"error": str(ex)}
                        continue
                    outs = r.pop("outputs")
                    outs_all = r.pop("outputs_all", None)
                    if m == "vrwkv":
                        allo = outs_all if outs_all is not None else outs
                        cos = [cosine(feats, o) for o in allo]
                        r.update(cosine_mean=float(np.mean(cos)), cosine_min=float(np.min(cos)), cosine_n=len(cos),
                                 top5=top5(outs[:1], w, b))
                        np.save(out / "vrwkv_phone_features.npy", outs)
                    else:
                        r.update(psnr_db=psnr(sr, outs[:1]),
                                 gmac_per_s=(macs / 1e9 / (r["per_frame_ms"] / 1000)) if r.get("per_frame_ms") else None)
                        pics["esrgan_phone"] = P.nchw01_to_image(outs[:1])
                        pics["esrgan_phone"].save(out / "esrgan_phone_512.png")
                    R[m]["phone"] = r
                    log(f"[phone {m}] {r['route']} {r.get('per_frame_ms', 0):.2f} ms/frame; "
                        + (f"cosine {r['cosine_mean']:.6f}" if m == "vrwkv" else f"PSNR {r['psnr_db']:.2f} dB"))
            R["phone_commands"] = eng.commands
        except PhoneError as ex:
            log(f"[phone] STOP: {ex}")
            R["phone_error"] = str(ex)
            R["phone_commands"] = eng.commands
            R["phone_status"] = "dry" if args.dry_run else "host"

    # 4. page
    blank = Image.new("RGB", (512, 512), (235, 235, 235))
    imgs = {"vrwkv_in": b64(pics.get("vrwkv_in", blank.resize((224, 224)))),
            "esrgan_in": b64(pics.get("esrgan_in", blank), 512, Image.NEAREST),
            "esrgan_host": b64(pics.get("esrgan_host", blank)),
            "esrgan_phone": b64(pics.get("esrgan_phone", blank)),
            "esrgan_orig": b64(pics.get("esrgan_orig", blank))}
    if "vrwkv" not in models:
        R["vrwkv"]["host"] = {"top5": [{"label": "-", "prob": 0, "class": -1}] * 5, "median_ms": None, "n": 0, "mean_ms": None}
    if "esrgan" not in models:
        R["esrgan"].update(host={"median_ms": None, "mean_ms": None, "n": 0, "gmac_per_s": None}, macs=0, gmac_per_frame=0)
    R["reference"] = REF
    R["sources"] = {"this run": "measured by this invocation of demo.py (see run, vrwkv, esrgan)",
                    "PLAN.md": "3_edge_demo/PLAN.md sections 4 and 5", "docs/17": "AI Hub VRWKV baseline",
                    "docs/18": "OnePlus 15R QNN fp16 results", "release": "mlee-s1-artifacts-2026-11-14"}
    R["log"] = log_lines
    (out / "index.html").write_text(render(R, imgs), encoding="utf-8")
    (out / "results.json").write_text(json.dumps(R, indent=2, default=str))
    log(f"[page] {out / 'index.html'}")
    if args.open and host_os == "native":
        subprocess.Popen(["xdg-open", str(out / "index.html")], stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL)
        log(f"[open] xdg-open {out / 'index.html'}")
    elif args.open:
        # copy the page to C: so explorer.exe gets a plain Windows path (not a \\wsl.localhost UNC)
        pages = Path("/mnt/c/rwkv-demo-stage/pages"); pages.mkdir(parents=True, exist_ok=True)
        page_c = pages / f"demo_{ts}.html"
        page_c.write_bytes((out / "index.html").read_bytes())
        win = subprocess.run(["wslpath", "-w", str(page_c)], capture_output=True, text=True).stdout.strip()
        subprocess.run(["/mnt/c/WINDOWS/explorer.exe", win])  # explorer returns 1 even on success
        log(f"[open] explorer.exe {win}")
    return 0 if "phone_error" not in R else 1


if __name__ == "__main__":
    sys.exit(main())
