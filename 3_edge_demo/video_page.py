"""Offline HTML page for the video demo: one file, inline CSS, a small inline JS player and
inline SVG charts drawn here in Python. No CDN, no external file, works without internet.

render_video(R, thumbs, rebuilt_from=None) -> str
  R      = the results dict that video_demo.py also writes as results.json
  thumbs = list of JPEG bytes, one per frame (about 128 px, the model's centre-crop view)
The run-mode badge sits on ONE line, so a page rebuilt with --from-run differs from the
original only in that line. In a dry run a DRY RUN banner opens every section.
"""
import base64
import html
import json

MAX_PAGE_BYTES = 3_000_000

CSS = """
:root{--bg:#f6f7f9;--fg:#1b1f24;--card:#fff;--line:#d9dde3;--mut:#5b6470;--ok:#1a7f37;--bad:#cf222e;--acc:#0969da;--warm:#9a6700}
body{font-family:Segoe UI,Helvetica,Arial,sans-serif;margin:24px;background:var(--bg);color:var(--fg)}
h1{margin:0 0 6px} h2{margin:0 0 12px;font-size:1.3em} .sub{color:var(--mut);margin:6px 0 18px;font-size:.92em}
section{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px 20px;margin-bottom:20px}
.badge{display:inline-block;font-weight:700;padding:4px 10px;border-radius:6px;color:#fff;background:var(--ok)}
.badge.dry{background:#8250df} .badge.rebuilt{background:#57606a}
.drybanner{background:#fbefff;border:2px dashed #8250df;color:#5a2ca0;font-weight:700;padding:6px 10px;border-radius:6px;margin-bottom:10px}
.player{display:flex;gap:24px;align-items:flex-start;flex-wrap:wrap}
.screen{position:relative;width:320px} .screen img{width:320px;height:320px;border-radius:6px;border:1px solid var(--line);display:block}
.ovl{position:absolute;left:0;right:0;bottom:0;padding:6px 8px;background:rgba(0,0,0,.62);color:#fff;font-size:.95em;border-radius:0 0 6px 6px}
.ovl.mis{background:rgba(207,34,46,.85)} .ctl{margin-top:8px;display:flex;gap:10px;align-items:center} .ctl input{flex:1}
button{font-size:1em;padding:4px 14px;border-radius:6px;border:1px solid var(--line);background:#fff;cursor:pointer}
.cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(210px,1fr));gap:12px}
.card{border:1px solid var(--line);border-radius:8px;padding:10px 12px} .card .k{color:var(--mut);font-size:.82em}
.card .v{font-size:1.45em;font-weight:600;font-variant-numeric:tabular-nums} .card .s{color:var(--mut);font-size:.8em}
.card.oh{background:#fff8e6;border-style:dashed}
.strip{display:grid;grid-template-columns:repeat(auto-fill,minmax(132px,1fr));gap:8px}
.fr{border:1px solid var(--line);border-radius:6px;padding:4px;font-size:.74em;line-height:1.3}
.fr img{width:100%;height:auto;display:block;border-radius:4px} .fr.mis{border-color:var(--bad);background:#fff0f0}
.fr.warm{border-color:var(--warm);background:#fff8e6} .num{font-variant-numeric:tabular-nums}
.mut{color:var(--mut)} .bad{color:var(--bad);font-weight:600} .tag{color:var(--warm);font-weight:700}
svg{max-width:100%;height:auto;background:#fff} .foot{font-size:.85em;color:var(--mut)}
"""

JS = """
const D = JSON.parse(document.getElementById('vdata').textContent);
const img = document.getElementById('pimg'), ovl = document.getElementById('povl');
const sl = document.getElementById('pscrub'), btn = document.getElementById('pplay'), info = document.getElementById('pinfo');
let cur = 0, timer = null;
function show(k) {
  cur = k; const f = D.frames[k];
  img.src = document.getElementById('t' + k).src;
  ovl.innerHTML = 'phone: <b>' + f.p + '</b><br>laptop: <b>' + f.h + '</b>';
  ovl.className = 'ovl' + (f.m ? '' : ' mis');
  sl.value = k;
  info.textContent = 'frame ' + k + ' / ' + (D.frames.length - 1) + '   cosine ' + f.c + '   NPU ' + f.ms + ' ms' + (f.w ? ' (warm-up)' : '');
}
function tick() { show((cur + 1) % D.frames.length); }
btn.onclick = function () {
  if (timer) { clearInterval(timer); timer = null; btn.textContent = 'Play'; }
  else { timer = setInterval(tick, 1000 / D.fps); btn.textContent = 'Pause'; }
};
sl.oninput = function (e) { if (timer) { btn.onclick(); } show(+e.target.value); };
show(0);
"""


def _uri(jpeg_bytes):
    return "data:image/jpeg;base64," + base64.b64encode(jpeg_bytes).decode()


def _f(v, nd=2, unit=""):
    return "n/a" if v is None else f"{v:,.{nd}f}{unit}"


def svg_line(vals, wid="chart-cos", title="cosine phone vs laptop per frame"):
    W, H, l, r, t, b = 900, 230, 70, 20, 28, 34
    lo, hi = min(vals), max(vals)
    pad = max((hi - lo) * 0.15, 1e-7)
    lo, hi = lo - pad, hi + pad
    n = len(vals)
    X = lambda i: l + (W - l - r) * (i / max(n - 1, 1))  # noqa: E731
    Y = lambda v: t + (H - t - b) * (1 - (v - lo) / (hi - lo))  # noqa: E731
    pts = " ".join(f"{X(i):.1f},{Y(v):.1f}" for i, v in enumerate(vals))
    g = [f"<svg id='{wid}' viewBox='0 0 {W} {H}' xmlns='http://www.w3.org/2000/svg' role='img' aria-label='{title}'>",
         f"<text x='{l}' y='18' font-size='13' fill='#1b1f24'>{title}</text>",
         f"<line x1='{l}' y1='{H - b}' x2='{W - r}' y2='{H - b}' stroke='#999'/><line x1='{l}' y1='{t}' x2='{l}' y2='{H - b}' stroke='#999'/>"]
    for v in (lo + pad, (lo + hi) / 2, hi - pad):
        g.append(f"<text x='{l - 6}' y='{Y(v) + 4:.1f}' font-size='11' text-anchor='end' fill='#5b6470'>{v:.6f}</text>"
                 f"<line x1='{l}' y1='{Y(v):.1f}' x2='{W - r}' y2='{Y(v):.1f}' stroke='#eee'/>")
    for i in range(0, n, 10):
        g.append(f"<text x='{X(i):.1f}' y='{H - b + 16}' font-size='11' text-anchor='middle' fill='#5b6470'>{i}</text>")
    g.append(f"<text x='{W - r}' y='{H - 4}' font-size='11' text-anchor='end' fill='#5b6470'>frame</text>")
    g.append(f"<polyline points='{pts}' fill='none' stroke='#0969da' stroke-width='2'/>")
    g += [f"<circle cx='{X(i):.1f}' cy='{Y(v):.1f}' r='2.5' fill='#0969da'><title>frame {i}: {v:.6f}</title></circle>"
          for i, v in enumerate(vals)]
    return "".join(g) + "</svg>"


def svg_bars(ms, budget, warm=(0,), wid="chart-ms", title="NPU time per frame (ms)"):
    W, H, l, r, t, b = 900, 250, 70, 20, 28, 34
    n = len(ms)
    hi = max(max(ms), budget) * 1.15
    bw = (W - l - r) / n
    Y = lambda v: t + (H - t - b) * (1 - v / hi)  # noqa: E731
    g = [f"<svg id='{wid}' viewBox='0 0 {W} {H}' xmlns='http://www.w3.org/2000/svg' role='img' aria-label='{title}'>",
         f"<text x='{l}' y='18' font-size='13' fill='#1b1f24'>{title}</text>",
         f"<line x1='{l}' y1='{H - b}' x2='{W - r}' y2='{H - b}' stroke='#999'/><line x1='{l}' y1='{t}' x2='{l}' y2='{H - b}' stroke='#999'/>"]
    step = 10 if hi > 40 else 5
    for v in range(0, int(hi) + 1, step):
        g.append(f"<text x='{l - 6}' y='{Y(v) + 4:.1f}' font-size='11' text-anchor='end' fill='#5b6470'>{v}</text>"
                 f"<line x1='{l}' y1='{Y(v):.1f}' x2='{W - r}' y2='{Y(v):.1f}' stroke='#eee'/>")
    for i, v in enumerate(ms):
        x = l + i * bw
        col = "#bf8700" if i in warm else ("#1a7f37" if v <= budget else "#cf222e")
        g.append(f"<rect x='{x + 0.15 * bw:.1f}' y='{Y(v):.1f}' width='{0.7 * bw:.1f}' height='{H - b - Y(v):.1f}' fill='{col}'>"
                 f"<title>frame {i}: {v:.2f} ms{' (warm-up, excluded)' if i in warm else ''}</title></rect>")
        if i % 10 == 0:
            g.append(f"<text x='{x + bw / 2:.1f}' y='{H - b + 16}' font-size='11' text-anchor='middle' fill='#5b6470'>{i}</text>")
    for i in warm:
        g.append(f"<text x='{l + i * bw + bw / 2:.1f}' y='{Y(ms[i]) - 4:.1f}' font-size='10' text-anchor='start' fill='#9a6700'>warm-up</text>")
    g.append(f"<line x1='{l}' y1='{Y(budget):.1f}' x2='{W - r}' y2='{Y(budget):.1f}' stroke='#cf222e' stroke-dasharray='6 4' stroke-width='1.5'/>"
             f"<text x='{W - r}' y='{Y(budget) - 5:.1f}' font-size='11' text-anchor='end' fill='#cf222e'>budget {budget:.1f} ms</text>")
    g.append(f"<text x='{W - r}' y='{H - 4}' font-size='11' text-anchor='end' fill='#5b6470'>frame</text>")
    return "".join(g) + "</svg>"


def _card(k, v, s="", cls=""):
    return f"<div class='card {cls}'><div class='k'>{k}</div><div class='v'>{v}</div><div class='s'>{s}</div></div>"


def render_video(R, thumbs, rebuilt_from=None):
    run, S, lat, F = R["run"], R["summary"], R["latency"], R["frames"]
    dry = run["mode"] == "dry"
    na = "not run (dry run)" if dry else "n/a"
    ban = ("<div class='drybanner'>DRY RUN - SIMULATED PHONE: no device was used. Phone features = laptop features "
           "+ tiny deterministic noise; NPU times = saved Nov 14 15R profile.</div>") if dry else ""
    mode_txt = "DRY RUN - SIMULATED PHONE" if dry else "LIVE PHONE RUN"
    if rebuilt_from:
        badge = (f"<div class='badgeline'><span class='badge rebuilt'>REBUILT FROM {html.escape(str(rebuilt_from))}</span> "
                 f"<span class='badge{' dry' if dry else ''}'>{mode_txt}</span></div>")
    else:
        badge = f"<div class='badgeline'><span class='badge{' dry' if dry else ''}'>{mode_txt}</span></div>"
    budget = S["budget_ms"]
    oh = S["overhead"]
    data = {"fps": run["fps"], "frames": [{"p": html.escape(f["phone_label"]), "h": html.escape(f["host_label"]),
                                           "m": f["match"], "c": f"{f['cosine']:.6f}", "ms": f"{f['npu_ms']:.2f}",
                                           "w": f["warmup"]} for f in F]}
    js_data = json.dumps(data).replace("</", "<\\/")

    tiles = []
    for f, jb in zip(F, thumbs):
        cls = "fr" + (" mis" if not f["match"] else "") + (" warm" if f["warmup"] else "")
        tiles.append(
            f"<div class='{cls}'><img id='t{f['i']}' src='{_uri(jb)}' alt='frame {f['i']}'>"
            f"<div><b>#{f['i']}</b>{' <span class=tag>warm-up</span>' if f['warmup'] else ''}</div>"
            f"<div>phone: {html.escape(f['phone_label'])}</div>"
            f"<div{'' if f['match'] else ' class=bad'}>laptop: {html.escape(f['host_label'])}</div>"
            f"<div class='num'>cos {f['cosine']:.6f}</div><div class='num'>NPU {f['npu_ms']:.2f} ms</div></div>")

    cards = [
        _card("top-1 agreement, phone vs laptop", f"{S['agree']}/{S['n']}", "frames where the phone's top-1 class = laptop FP32's"),
        _card("cosine, phone vs laptop features", f"{S['cos_min']:.6f}", f"min; mean {S['cos_mean']:.6f}"),
        _card("NPU time per frame (mean)", f"{S['npu_mean_ms']:.2f} ms",
              f"median {S['npu_median_ms']:.2f}, p95 {S['npu_p95_ms']:.2f} ms; over {S['npu_n']} frames (warm-up excluded)"),
        _card("effective frame rate", f"{S['eff_fps']:.1f} fps", f"1000 / mean NPU ms; clip is {run['fps']} fps"),
        _card(f"frames within the {budget:.1f} ms budget", f"{S['within_budget']}/{S['npu_n']}",
              f"budget = 1000 / {run['fps']} fps; warm-up excluded"),
        _card("label stability (top-1 changes)", f"phone {S['phone_changes']} / laptop {S['host_changes']}",
              f"changes between consecutive frames over {S['n']} frames"),
        _card("model on the phone", f"{S['model_bytes'] / 1e6:.2f} MB", html.escape(run["asset"])),
        _card("laptop CPU, FP32 (onnxruntime)", f"{S['host_mean_ms']:.2f} ms", f"mean per frame; {html.escape(run['host_cpu'])}"),
        _card("adb overhead (NOT NPU time)",
              f"{_f(oh['push_ms'], 0, ' ms') if oh['push_ms'] is not None else na}",
              f"push inputs (one call); binary push {_f(oh['bin_push_ms'], 0, ' ms') if oh['bin_push_ms'] is not None else ('skipped (phone copy matched)' if not dry else na)}; "
              f"qnn-net-run call {_f(oh['call_ms'], 0, ' ms') if oh['call_ms'] is not None else na} (load + {S['n']} frames + output writes); "
              f"pull {_f(oh['pull_ms'], 0, ' ms') if oh['pull_ms'] is not None else na}", cls="oh"),
        _card("total wall time, this run", f"{S['total_wall_ms'] / 1000:.1f} s", "decode + preprocess + laptop pass + phone pass", cls="oh"),
    ]
    warm_note = (f"Frame 0 is the warm-up frame (first execute after the context binary loads): it is marked on the chart and "
                 f"filmstrip and excluded from mean / median / p95, the frame rate and the budget count. Its value: "
                 f"{lat['warmup_ms']:.2f} ms.")

    page = f"""<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>
<title>MLEE video demo {run['timestamp']}</title><style>{CSS}</style></head><body>
<h1>Vision-RWKV on the Hexagon NPU: video demo</h1>
{badge}
{ban}<div class='sub'>Device: <b>{html.escape(run['device_line'])}</b> | route: {html.escape(run['route'])} ({html.escape(run['asset'])}) | {html.escape(run['qairt'])} | run {run['timestamp']}<br>
Clip: {html.escape(run['clip_name'])} | {S['n']} frames at {run['fps']} fps ({html.escape(run['frame_pick'])}) | laptop: {html.escape(run['host_cpu'])}</div>

<section>{ban}<h2>Player: phone NPU label vs laptop FP32 label</h2>
<div class='player'><div class='screen'><img id='pimg' alt='current frame'><div id='povl' class='ovl'></div></div>
<div style='flex:1;min-width:260px'><div class='ctl'><button id='pplay'>Play</button>
<input id='pscrub' type='range' min='0' max='{S['n'] - 1}' value='0'></div>
<p id='pinfo' class='num'></p>
<p class='mut'>Plays the model's view of each frame (centre crop) at {run['fps']} fps. The label box turns red when the phone's
top-1 class differs from the laptop's.</p></div></div></section>

<section>{ban}<h2>Summary</h2><div class='cards'>
{''.join(cards)}
</div><p class='foot'>{warm_note}</p></section>

<section>{ban}<h2>Per-frame charts</h2>
{svg_line([f['cosine'] for f in F])}
{svg_bars([f['npu_ms'] for f in F], budget)}
<p class='foot'>Bars: green within budget, red over budget, amber = warm-up frame. Dashed line: {budget:.1f} ms = 1000 / {run['fps']} fps.
Timing method: {html.escape(lat['label'])}.</p></section>

<section>{ban}<h2>Filmstrip</h2><div class='strip'>
{''.join(tiles)}
</div></section>

<section>{ban}<h2>How these numbers were made</h2><ul class='foot'>
<li><b>NPU time:</b> {html.escape(lat['label'])}. Source: {html.escape(lat['source'])}.{(' Note: ' + html.escape(lat['note'])) if lat.get('note') else ''}</li>
<li><b>Warm-up:</b> {warm_note}</li>
<li><b>Cosine:</b> cosine similarity of the phone's 192x14x14 feature map with the laptop FP32 feature map for the same frame.
Top-1: global average pool + the checkpoint's classifier head (scripts/eval_outputs.py::load_head) on both.</li>
<li><b>Preprocessing:</b> every frame through 2_qnn_hardware_deployment/build_real_frames.py::preprocess (resize short edge 256 bicubic,
centre crop 224, ImageNet mean/std), the benchmark function; NHWC raw for the phone as the manifest requires.</li>
<li><b>Phone call:</b> one qnn-net-run call over {S['n']} distinct inputs (adb times above are host wall clock around single adb calls).</li>
<li><b>Reference:</b> docs/18 run B (OnePlus 15R, Nov 14): QNN fp16 26.66 ms mean NetRun per frame, cosine 0.999995 mean.</li>
</ul></section>
<script type='application/json' id='vdata'>{js_data}</script>
<script>{JS}</script>
</body></html>
"""
    size = len(page.encode())
    if size >= MAX_PAGE_BYTES:
        raise ValueError(f"page is {size:,} B, limit {MAX_PAGE_BYTES:,} B (fewer frames or smaller thumbnails)")
    return page
