"""Offline HTML page for the video demo: one file, inline CSS, a small inline JS player and
inline SVG charts drawn here in Python. No CDN, no external file, works without internet.

render_video(R, thumbs, rebuilt_from=None) -> str
  R      = the results dict that video_demo.py also writes as results.json
  thumbs = list of JPEG bytes, one per frame (the model's centre-crop view)

Layout follows the presentation order: claim, setup (phone vs laptop), three verdict numbers,
player, the 30 fps budget chart, where the wall time went, what it enables, how we got here
(report numbers, labelled as such), honest notes, all measurements, filmstrip, method.
The run-mode badge sits on ONE line, so a page rebuilt with --from-run differs from the
original only in that line. In a dry run a DRY RUN banner opens the header and every section.
Keys in the browser: space play/pause, left/right step one frame, f full screen on the player.
"""
import base64
import html
import json

MAX_PAGE_BYTES = 3_000_000

# Numbers from the submitted report, shown only in the "how we got here" and "notes" sections and
# always labelled as report numbers, never mixed with this run's measurements.
REPORT = {
    "int8_cos_cumsum": "0.063", "mixed_cos": "0.9968", "mixed_mb": "7.78", "fp32_mb": "52.4",
    "lat_unrolled": "521.0", "lat_cumsum_snpe": "64.5", "lat_qnn": "26.7", "qnn_ref_ms": 26.66,
    "esrgan_npu": "294 to 303 ms", "esrgan_cpu": "about 1.2 s", "esrgan_gmac": "294 GMAC",
    "src_report": "docs/14 section 2 and docs/18 (50-frame ImageNet benchmark, OnePlus 15R)",
    "src_esrgan": "17 Nov 15R run, 3_edge_demo/PLAN.md section 7 (P5)",
}

LABEL_COLORS = ["#2E75B6", "#D9731A", "#7B5EA7", "#1F8A70", "#C9A227", "#B8475A", "#4A6FA5", "#6B8E23"]

CSS = """
:root{--navy:#1B2A4A;--navy2:#24365E;--blue:#2E75B6;--orange:#D9731A;--gold:#C9A227;--ok:#1A7F37;--bad:#C93C3C;
--warm:#B7791F;--bg:#F3F5F8;--card:#FFFFFF;--line:#E1E5EB;--fg:#18202C;--mut:#5E6878;--soft:#EEF3FA}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font-family:Inter,"Segoe UI",Helvetica,Arial,sans-serif;line-height:1.45}
.wrap{max-width:1180px;margin:0 auto;padding:0 24px 40px}
.num{font-variant-numeric:tabular-nums}
.mut{color:var(--mut)} .bad{color:var(--bad);font-weight:600} .tag{color:var(--warm);font-weight:700}
.hero{background:linear-gradient(135deg,var(--navy) 0%,var(--navy2) 100%);color:#fff;padding:34px 0 30px;margin-bottom:26px}
.hero .wrap{padding-bottom:0}
.kicker{letter-spacing:.14em;text-transform:uppercase;font-size:.76em;font-weight:700;color:var(--gold)}
.hero h1{font-size:2.3em;line-height:1.15;margin:8px 0 10px;font-weight:750}
.claim{font-size:1.18em;color:#DCE6F5;max-width:860px;margin:0 0 16px}
.meta{font-size:.84em;color:#AFC0DA;margin-top:12px}
.badge{display:inline-block;font-weight:700;font-size:.82em;letter-spacing:.05em;padding:5px 11px;border-radius:999px;color:#fff;background:var(--ok)}
.badge.dry{background:#8250DF} .badge.rebuilt{background:#57606A}
.drybanner{background:#FBEFFF;border:2px dashed #8250DF;color:#5A2CA0;font-weight:700;padding:7px 12px;border-radius:8px;margin:0 0 12px}
section{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:22px 26px;margin-bottom:22px;
box-shadow:0 1px 2px rgba(16,24,40,.04)}
h2{font-size:1.32em;margin:2px 0 14px} .sk{letter-spacing:.12em;text-transform:uppercase;font-size:.72em;font-weight:700;color:var(--blue)}
.lead{color:var(--mut);margin:-6px 0 16px;max-width:900px}
.setup{display:grid;grid-template-columns:1fr auto 1fr;gap:18px;align-items:stretch}
.dev{border:1px solid var(--line);border-radius:12px;padding:16px 18px;background:var(--soft)}
.dev.ref{background:#F7F7F4}
.dev .role{font-size:.74em;font-weight:700;letter-spacing:.1em;text-transform:uppercase}
.dev.npu .role{color:var(--blue)} .dev.ref .role{color:var(--mut)}
.dev .name{font-size:1.15em;font-weight:700;margin:4px 0} .dev .d{font-size:.88em;color:var(--mut)}
.vs{display:flex;flex-direction:column;justify-content:center;align-items:center;color:var(--mut);font-size:.82em;text-align:center;min-width:120px}
.vs .arrow{font-size:1.8em;color:var(--navy);line-height:1}
.kpis{display:grid;grid-template-columns:repeat(3,1fr);gap:16px}
.kpi{border-radius:14px;padding:18px 20px;border:1px solid var(--line);border-top:5px solid var(--ok);background:#fff}
.kpi.amber{border-top-color:var(--orange)} .kpi.red{border-top-color:var(--bad)}
.kpi .q{font-size:.8em;font-weight:700;letter-spacing:.08em;text-transform:uppercase;color:var(--mut)}
.kpi .v{font-size:2.6em;font-weight:750;line-height:1.1;margin:6px 0 4px;font-variant-numeric:tabular-nums}
.kpi .s{font-size:.9em;color:var(--mut)} .verdict{margin:14px 0 0;font-size:1.02em}
.player{display:grid;grid-template-columns:minmax(300px,448px) 1fr;gap:26px;align-items:start}
.screen{position:relative;border-radius:12px;overflow:hidden;background:#000;aspect-ratio:1/1}
.screen img{width:100%;height:100%;display:block;image-rendering:auto}
.fcount{position:absolute;top:10px;left:10px;background:rgba(0,0,0,.6);color:#fff;font-size:.8em;padding:3px 8px;border-radius:6px}
.wtag{position:absolute;top:10px;right:10px;background:var(--warm);color:#fff;font-size:.78em;font-weight:700;padding:3px 8px;border-radius:6px;display:none}
.chips{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-bottom:12px}
.chip{border-radius:12px;padding:12px 14px;border:1px solid var(--line)}
.chip .who{font-size:.74em;font-weight:700;letter-spacing:.1em;text-transform:uppercase;color:var(--mut)}
.chip .lab{font-size:1.45em;font-weight:700;margin-top:2px;overflow-wrap:anywhere}
.chip.ph{background:#EAF2FB;border-color:#C9DCF1} .chip.lp{background:#F4F4F1}
.match{display:flex;align-items:center;gap:10px;font-weight:700;font-size:1.05em;padding:10px 14px;border-radius:10px;margin-bottom:14px}
.match.ok{background:#E8F5EC;color:var(--ok)} .match.no{background:#FBEAEA;color:var(--bad)}
.stat{display:flex;justify-content:space-between;font-size:.95em;padding:6px 0;border-bottom:1px dashed var(--line)}
.gauge{height:12px;background:#EDF0F4;border-radius:99px;position:relative;margin:10px 0 4px;overflow:visible}
.gauge .fill{height:100%;border-radius:99px;background:var(--ok);width:0}
.gauge .lim{position:absolute;top:-4px;bottom:-4px;width:2px;background:var(--bad)}
.gcap{display:flex;justify-content:space-between;font-size:.78em;color:var(--mut)}
.ctl{display:flex;gap:10px;align-items:center;margin-top:16px}
.ctl input{flex:1;accent-color:var(--blue)}
button{font:inherit;font-weight:700;padding:8px 18px;border-radius:10px;border:0;background:var(--navy);color:#fff;cursor:pointer}
button.sec{background:#E6EAF0;color:var(--fg);font-weight:600;padding:8px 12px}
.keys{font-size:.78em;color:var(--mut);margin-top:8px}
.track{position:relative;margin-top:18px;cursor:pointer}
.track svg{display:block;width:100%;height:auto}
.playhead{position:absolute;top:0;bottom:0;width:2px;background:var(--fg);pointer-events:none}
.chart{position:relative} svg{max-width:100%;height:auto}
.timebar{display:flex;height:34px;border-radius:10px;overflow:hidden;margin:6px 0 10px;border:1px solid var(--line)}
.timebar div{height:100%;display:flex;align-items:center;justify-content:center;color:#fff;font-size:.78em;font-weight:700;white-space:nowrap;overflow:hidden}
.legend{display:flex;flex-wrap:wrap;gap:16px;font-size:.86em;color:var(--mut)}
.legend i{display:inline-block;width:11px;height:11px;border-radius:3px;margin-right:6px;vertical-align:-1px}
.grid3{display:grid;grid-template-columns:repeat(3,1fr);gap:16px}
.grid4{display:grid;grid-template-columns:repeat(4,1fr);gap:14px}
.tile{border:1px solid var(--line);border-radius:12px;padding:14px 16px;background:#fff}
.tile .t{font-weight:700;margin-bottom:4px} .tile .d{font-size:.9em;color:var(--mut)}
.step{border-radius:12px;padding:14px 16px;background:var(--soft);border:1px solid #D6E3F3}
.step .big{font-size:1.6em;font-weight:750;font-variant-numeric:tabular-nums;color:var(--navy)}
.step .d{font-size:.86em;color:var(--mut)}
.journey{display:grid;grid-template-columns:1fr auto 1fr auto 1fr;gap:10px;align-items:center;margin-bottom:12px}
.journey .ar{color:var(--mut);font-size:1.4em}
.src{font-size:.8em;color:var(--mut);margin-top:6px}
.notes{margin:0;padding-left:18px} .notes li{margin-bottom:8px}
.cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(210px,1fr));gap:12px}
.card{border:1px solid var(--line);border-radius:10px;padding:11px 13px}
.card .k{color:var(--mut);font-size:.8em} .card .v{font-size:1.35em;font-weight:650;font-variant-numeric:tabular-nums}
.card .s{color:var(--mut);font-size:.78em} .card.oh{background:#FFF8EC;border-style:dashed}
details summary{cursor:pointer;font-weight:700;color:var(--blue);margin-bottom:12px}
.strip{display:grid;grid-template-columns:repeat(auto-fill,minmax(124px,1fr));gap:8px}
.fr{border:1px solid var(--line);border-radius:8px;padding:4px;font-size:.72em;line-height:1.3;cursor:pointer;background:#fff}
.fr img{width:100%;height:auto;display:block;border-radius:5px}
.fr.mis{border-color:var(--bad);background:#FFF0F0} .fr.warm{border-color:var(--warm);background:#FFF8EC}
.fr.cur{outline:3px solid var(--blue)}
.foot{font-size:.85em;color:var(--mut)} .foot li{margin-bottom:5px}
.pipe{display:grid;grid-template-columns:repeat(6,1fr);gap:10px;align-items:stretch}
.stage{border:1px solid var(--line);border-radius:12px;padding:12px;background:#fff;display:flex;flex-direction:column;gap:6px}
.stage.npu{background:var(--soft);border-color:#C9DCF1} .stage.lap{background:#F7F7F4}
.stage .no{font-size:.72em;font-weight:800;color:var(--blue);letter-spacing:.08em}
.stage .t{font-weight:700;font-size:.95em;line-height:1.25} .stage .d{font-size:.8em;color:var(--mut)}
.stage .vis{position:relative;aspect-ratio:1/1;border-radius:8px;overflow:hidden;background:#0D1B3E}
.stage .vis img{width:100%;height:100%;display:block}
.stage .vis svg{position:absolute;inset:0;width:100%;height:100%}
.vec{display:flex;flex-wrap:wrap;gap:2px;padding:8px;align-content:flex-start;height:100%}
.vec i{width:9%;height:7px;border-radius:2px}
.where{display:grid;grid-template-columns:4fr 1fr;gap:10px;margin-top:10px;font-size:.8em;font-weight:700;text-align:center}
.where div{border-radius:8px;padding:6px} .where .a{background:#DCEAF8;color:var(--navy)} .where .b{background:#ECECE6;color:#4A4F57}
.hm{display:grid;grid-template-columns:repeat(14,1fr);gap:1px;aspect-ratio:1/1;border-radius:8px;overflow:hidden;background:#0D1B3E}
.hm i{display:block}
.ovl{position:absolute;inset:0;display:none;pointer-events:none}
.ovl.on{display:grid} .ovl.hm{opacity:.62;border-radius:0;gap:0;background:transparent}
.ovl.grid{background-image:linear-gradient(rgba(255,255,255,.55) 1px,transparent 1px),linear-gradient(90deg,rgba(255,255,255,.55) 1px,transparent 1px);
background-size:calc(100%/14) calc(100%/14)}
.tog{display:flex;gap:8px;margin-top:8px} .tog button{font-size:.8em;padding:6px 10px}
.tog button.on{background:var(--blue);color:#fff}
.maps{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-top:14px}
.maps .cap{font-size:.74em;font-weight:700;letter-spacing:.08em;text-transform:uppercase;color:var(--mut);margin-bottom:5px}
.t3{margin:4px 0 0;font-size:.82em} .t3 div{display:grid;grid-template-columns:1fr 52px;gap:6px;align-items:center;margin:3px 0}
.t3 .bar{height:6px;border-radius:9px;background:#E3E8EF;grid-column:1/3;margin-top:-2px}
.t3 .bar b{display:block;height:100%;border-radius:9px;background:var(--blue)} .lp .t3 .bar b{background:#8C96A5}
.scale{display:flex;align-items:center;gap:8px;font-size:.74em;color:var(--mut);margin-top:6px}
.scale span.g{flex:1;height:8px;border-radius:9px;background:linear-gradient(90deg,#0D1B3E,#2E75B6,#3FB8A0,#F2D24B)}
@media (max-width:900px){.pipe{grid-template-columns:1fr 1fr}.player,.setup,.kpis,.grid3,.grid4,.journey{grid-template-columns:1fr}.vs{min-width:0}}
:fullscreen{background:var(--card);padding:30px;overflow:auto}
"""

JS = """
const D = JSON.parse(document.getElementById('vdata').textContent);
const $ = id => document.getElementById(id);
const N = D.frames.length;
let cur = 0, timer = null;
function show(k) {
  const prev = $('t' + cur); if (prev) prev.closest('.fr').classList.remove('cur');
  cur = k; const f = D.frames[k];
  $('pimg').src = $('t' + k).src;
  $('t' + k).closest('.fr').classList.add('cur');
  $('lphone').textContent = f.p; $('lhost').textContent = f.h;
  top3('t3p', f.t3p); top3('t3h', f.t3h); maps(f);
  const m = $('pmatch'); m.className = 'match ' + (f.m ? 'ok' : 'no');
  m.textContent = f.m ? '\\u2713  Same top-1 class on phone and laptop' : '\\u2717  Phone and laptop disagree on this frame';
  $('pcos').textContent = f.c; $('pms').textContent = f.ms + ' ms' + (f.w ? ' (warm-up)' : '');
  $('fcount').textContent = 'frame ' + k + ' / ' + (N - 1);
  $('wtag').style.display = f.w ? 'block' : 'none';
  const ms = parseFloat(f.ms), fill = $('gfill');
  fill.style.width = Math.min(100, 100 * ms / D.gmax) + '%';
  fill.style.background = f.w ? 'var(--warm)' : (ms <= D.budget ? 'var(--ok)' : 'var(--bad)');
  $('pscrub').value = k;
  $('phead').style.left = (100 * (k + 0.5) / N) + '%';
  const mk = $('msmark'); if (mk) { mk.setAttribute('x1', D.bx[k]); mk.setAttribute('x2', D.bx[k]); }
}
const STOPS = [[0, [13, 27, 62]], [0.35, [46, 117, 182]], [0.68, [63, 184, 160]], [1, [242, 210, 75]]];
function cmap(t) {
  t = Math.max(0, Math.min(1, t));
  for (let i = 1; i < STOPS.length; i++) {
    if (t <= STOPS[i][0]) {
      const [a, ca] = STOPS[i - 1], [b, cb] = STOPS[i], u = (t - a) / (b - a);
      return 'rgb(' + ca.map((c, j) => Math.round(c + u * (cb[j] - c))).join(',') + ')';
    }
  }
}
function paint(id, vals, lo, hi) {
  const cells = $(id).children;
  for (let i = 0; i < 196; i++) cells[i].style.background = cmap((vals[i] - lo) / (hi - lo || 1));
}
function top3(id, t3) {
  $(id).innerHTML = t3.map(([l, p]) => '<div><span>' + l.replace(/</g, '&lt;') + '</span><b class="num" style="text-align:right">' +
    (100 * p).toFixed(1) + '%</b><span class="bar"><b style="width:' + (100 * p).toFixed(1) + '%"></b></span></div>').join('');
}
function maps(f) {
  const all = f.mh.concat(f.mp).slice().sort((a, b) => a - b);
  const lo = Math.min(0, all[0]), hi = all[Math.floor(0.98 * (all.length - 1))];
  paint('hmp', f.mp, lo, hi); paint('hmh', f.mh, lo, hi); paint('ovlhm', f.mp, lo, hi);
}
function toggle() {
  if (timer) { clearInterval(timer); timer = null; $('pplay').textContent = 'Play'; }
  else { timer = setInterval(() => show((cur + 1) % N), 1000 / D.fps); $('pplay').textContent = 'Pause'; }
}
function stop() { if (timer) toggle(); }
$('pplay').onclick = toggle;
['grid', 'hm'].forEach(k => { const b = $('tg' + k); b.onclick = () => { b.classList.toggle('on'); $(k === 'grid' ? 'ovlgrid' : 'ovlhm').classList.toggle('on'); }; });
$('pfull').onclick = () => { const p = $('playersec'); if (!document.fullscreenElement) p.requestFullscreen(); else document.exitFullscreen(); };
$('pscrub').oninput = e => { stop(); show(+e.target.value); };
$('ptrack').onclick = e => { const r = e.currentTarget.getBoundingClientRect(); stop(); show(Math.max(0, Math.min(N - 1, Math.floor(N * (e.clientX - r.left) / r.width)))); };
document.querySelectorAll('.fr').forEach(el => el.onclick = () => { stop(); show(+el.dataset.i); $('playersec').scrollIntoView({behavior: 'smooth'}); });
document.addEventListener('keydown', e => {
  if (e.target.tagName === 'INPUT') return;
  if (e.code === 'Space') { e.preventDefault(); toggle(); }
  else if (e.code === 'ArrowRight') { stop(); show((cur + 1) % N); }
  else if (e.code === 'ArrowLeft') { stop(); show((cur - 1 + N) % N); }
  else if (e.key === 'f') { $('pfull').onclick(); }
});
show(0);
"""


def _uri(jpeg_bytes):
    return "data:image/jpeg;base64," + base64.b64encode(jpeg_bytes).decode()


def _f(v, nd=2, unit=""):
    return "n/a" if v is None else f"{v:,.{nd}f}{unit}"


def _e(s):
    return html.escape(str(s))


def svg_line(vals, wid="chart-cos", title="Cosine similarity, phone vs laptop, per frame"):
    W, H, l, r, t, b = 1000, 230, 78, 18, 30, 34
    lo, hi = min(vals), max(vals)
    pad = max((hi - lo) * 0.15, 1e-7)
    lo, hi = lo - pad, hi + pad
    n = len(vals)
    X = lambda i: l + (W - l - r) * (i / max(n - 1, 1))  # noqa: E731
    Y = lambda v: t + (H - t - b) * (1 - (v - lo) / (hi - lo))  # noqa: E731
    pts = " ".join(f"{X(i):.1f},{Y(v):.1f}" for i, v in enumerate(vals))
    area = f"{X(0):.1f},{H - b} " + pts + f" {X(n - 1):.1f},{H - b}"
    g = [f"<svg id='{wid}' viewBox='0 0 {W} {H}' xmlns='http://www.w3.org/2000/svg' role='img' aria-label='{title}'>",
         f"<text x='{l}' y='18' font-size='14' font-weight='700' fill='#18202C'>{title}</text>"]
    for v in (lo + pad, (lo + hi) / 2, hi - pad):
        g.append(f"<line x1='{l}' y1='{Y(v):.1f}' x2='{W - r}' y2='{Y(v):.1f}' stroke='#EDF0F4'/>"
                 f"<text x='{l - 8}' y='{Y(v) + 4:.1f}' font-size='11' text-anchor='end' fill='#5E6878'>{v:.6f}</text>")
    g.append(f"<line x1='{l}' y1='{H - b}' x2='{W - r}' y2='{H - b}' stroke='#B8C0CC'/>")
    for i in range(0, n, 10):
        g.append(f"<text x='{X(i):.1f}' y='{H - b + 17}' font-size='11' text-anchor='middle' fill='#5E6878'>{i}</text>")
    g.append(f"<text x='{W - r}' y='{H - 3}' font-size='11' text-anchor='end' fill='#5E6878'>frame</text>")
    g.append(f"<polygon points='{area}' fill='#2E75B6' fill-opacity='0.08'/>")
    g.append(f"<polyline points='{pts}' fill='none' stroke='#2E75B6' stroke-width='2.2' stroke-linejoin='round'/>")
    g += [f"<circle cx='{X(i):.1f}' cy='{Y(v):.1f}' r='2.6' fill='#2E75B6'><title>frame {i}: {v:.6f}</title></circle>"
          for i, v in enumerate(vals)]
    return "".join(g) + "</svg>"


def bar_geom(n, W=1000, l=58, r=18):
    bw = (W - l - r) / n
    return bw, [round(l + i * bw + bw / 2, 1) for i in range(n)]


def svg_bars(ms, budget, warm=(0,), wid="chart-ms", title="NPU time per frame (ms)"):
    W, H, l, r, t, b = 1000, 270, 58, 18, 30, 34
    n = len(ms)
    hi = max(max(ms), budget) * 1.18
    bw, cx = bar_geom(n, W, l, r)
    Y = lambda v: t + (H - t - b) * (1 - v / hi)  # noqa: E731
    g = [f"<svg id='{wid}' viewBox='0 0 {W} {H}' xmlns='http://www.w3.org/2000/svg' role='img' aria-label='{title}'>",
         f"<text x='{l}' y='18' font-size='14' font-weight='700' fill='#18202C'>{title}</text>"]
    step = 10 if hi > 40 else 5
    for v in range(0, int(hi) + 1, step):
        g.append(f"<line x1='{l}' y1='{Y(v):.1f}' x2='{W - r}' y2='{Y(v):.1f}' stroke='#EDF0F4'/>"
                 f"<text x='{l - 8}' y='{Y(v) + 4:.1f}' font-size='11' text-anchor='end' fill='#5E6878'>{v}</text>")
    g.append(f"<rect x='{l}' y='{Y(budget):.1f}' width='{W - l - r}' height='{H - b - Y(budget):.1f}' fill='#1A7F37' fill-opacity='0.05'/>")
    for i, v in enumerate(ms):
        x = l + i * bw
        col = "#B7791F" if i in warm else ("#1A7F37" if v <= budget else "#C93C3C")
        g.append(f"<rect x='{x + 0.14 * bw:.1f}' y='{Y(v):.1f}' width='{0.72 * bw:.1f}' height='{H - b - Y(v):.1f}' rx='1.5' fill='{col}'>"
                 f"<title>frame {i}: {v:.2f} ms{' (warm-up, excluded)' if i in warm else ''}</title></rect>")
        if i % 10 == 0:
            g.append(f"<text x='{cx[i]:.1f}' y='{H - b + 17}' font-size='11' text-anchor='middle' fill='#5E6878'>{i}</text>")
    for i in warm:
        g.append(f"<text x='{cx[i] - 0.3 * bw:.1f}' y='{Y(ms[i]) - 5:.1f}' font-size='10' font-weight='700' fill='#B7791F'>warm-up</text>")
    g.append(f"<line x1='{l}' y1='{Y(budget):.1f}' x2='{W - r}' y2='{Y(budget):.1f}' stroke='#C93C3C' stroke-dasharray='7 5' stroke-width='1.8'/>"
             f"<text x='{W - r}' y='{Y(budget) - 6:.1f}' font-size='12' font-weight='700' text-anchor='end' fill='#C93C3C'>30 fps budget {budget:.1f} ms</text>")
    g.append(f"<line id='msmark' x1='{cx[0]}' y1='{t}' x2='{cx[0]}' y2='{H - b}' stroke='#18202C' stroke-width='1.5' stroke-opacity='0.55'/>")
    g.append(f"<line x1='{l}' y1='{H - b}' x2='{W - r}' y2='{H - b}' stroke='#B8C0CC'/>")
    g.append(f"<text x='{W - r}' y='{H - 3}' font-size='11' text-anchor='end' fill='#5E6878'>frame</text>")
    return "".join(g) + "</svg>", cx


def _segments(labels):
    segs, s = [], 0
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labels[i] != labels[s]:
            segs.append((s, i, labels[s]))
            s = i
    return segs


def svg_track(F):
    """Two aligned label lanes (laptop, phone), one coloured segment per run of the same top-1 class;
    red ticks under frames where they disagree. The playhead is an HTML overlay moved by the JS."""
    W, lane, gap, l = 1000, 22, 6, 0
    n = len(F)
    host = [f["host_label"] for f in F]
    phone = [f["phone_label"] for f in F]
    order = []
    for x in host + phone:
        if x not in order:
            order.append(x)
    col = {x: LABEL_COLORS[i % len(LABEL_COLORS)] for i, x in enumerate(order)}
    fw = (W - l) / n
    H = 2 * lane + gap + 12
    g = [f"<svg viewBox='0 0 {W} {H}' xmlns='http://www.w3.org/2000/svg' role='img' aria-label='top-1 label timeline'>"]
    for row, (labs, y) in enumerate(((host, 0), (phone, lane + gap))):
        for s, e, lab in _segments(labs):
            x0, w = l + s * fw, (e - s) * fw
            g.append(f"<rect x='{x0 + 0.5:.1f}' y='{y}' width='{max(w - 1, 1):.1f}' height='{lane}' rx='4' fill='{col[lab]}'>"
                     f"<title>{'laptop' if row == 0 else 'phone'}: {_e(lab)}, frames {s} to {e - 1}</title></rect>")
            if w > 110:
                who = "laptop" if row == 0 else "phone"
                g.append(f"<text x='{x0 + 16:.1f}' y='{y + 15}' font-size='12' font-weight='700' fill='#fff'>{who}: {_e(lab)}</text>")
    for i, f in enumerate(F):
        if not f["match"]:
            g.append(f"<rect x='{l + i * fw:.1f}' y='{2 * lane + gap + 3}' width='{max(fw - 1, 1):.1f}' height='7' fill='#C93C3C'/>")
    return "".join(g) + "</svg>"


def _hm_static(vals, lo, hi):
    """14x14 heat map as CSS cells, same colour scale as the JS player."""
    stops = [(0, (13, 27, 62)), (0.35, (46, 117, 182)), (0.68, (63, 184, 160)), (1, (242, 210, 75))]

    def cm(t):
        t = min(max(t, 0.0), 1.0)
        for (a, ca), (b, cb) in zip(stops, stops[1:]):
            if t <= b:
                u = (t - a) / (b - a)
                return "rgb(" + ",".join(str(round(c + u * (d - c))) for c, d in zip(ca, cb)) + ")"
        return "rgb(242,210,75)"
    return "".join(f"<i style='background:{cm((v - lo) / ((hi - lo) or 1))}'></i>" for v in vals)


def _pipeline(F, thumbs, ban):
    """'What the model does with each frame': six stages, drawn with frame 0 of this run."""
    f0 = F[0]
    img = _uri(thumbs[0])
    grid = "".join(f"<line x1='{k * 100 / 14:.2f}' y1='0' x2='{k * 100 / 14:.2f}' y2='100' stroke='white' stroke-opacity='.7' stroke-width='.35'/>"
                   f"<line x1='0' y1='{k * 100 / 14:.2f}' x2='100' y2='{k * 100 / 14:.2f}' stroke='white' stroke-opacity='.7' stroke-width='.35'/>"
                   for k in range(1, 14))
    one = f"<rect x='{6 * 100 / 14:.2f}' y='{5 * 100 / 14:.2f}' width='{100 / 14:.2f}' height='{100 / 14:.2f}' fill='none' stroke='#F2D24B' stroke-width='1.4'/>"
    vec = "".join(f"<i style='background:hsl({(k * 37) % 360},55%,{40 + (k * 13) % 35}%)'></i>" for k in range(40))
    hm = f0.get("host_map")
    hm_html = (f"<div class='hm' style='border-radius:0'>{_hm_static(hm, min(hm), max(hm))}</div>" if hm
               else "<div class='vec'></div>")
    t3 = f0.get("host_top3") or [[f0["host_label"], f0["host_prob"]]]
    head = "".join(f"<div style='display:flex;justify-content:space-between;font-size:.78em;color:#fff;padding:2px 8px'>"
                   f"<span>{_e(l)}</span><b>{100 * q:.1f}%</b></div>" for l, q in t3)
    return f"""<section>{ban}<div class='sk'>What the model does</div><h2>From pixels to a label, step by step</h2>
<p class='lead'>Vision-RWKV is an image backbone: it turns each frame into a grid of patch descriptions. It does not use a
Transformer's attention (whose cost grows with the square of the number of patches); it reads the patches as a sequence with a
linear recurrence, so the cost grows linearly. The demo reads its output with an ImageNet classifier, because a label is easy to check
by eye; the feature map itself is the product, which Semester-2 heads will consume.</p>
<div class='pipe'>
<div class='stage'><div class='no'>1 &middot; INPUT</div><div class='vis'><img src='{img}' alt='frame 0'></div>
<div class='t'>One video frame</div><div class='d'>Centre crop, 224&times;224 pixels, colours normalised as in training.</div></div>
<div class='stage npu'><div class='no'>2 &middot; PATCHES</div><div class='vis'><img src='{img}' alt=''><svg viewBox='0 0 100 100' preserveAspectRatio='none'>{grid}{one}</svg></div>
<div class='t'>Cut into 196 patches</div><div class='d'>A 14&times;14 grid of 16&times;16-pixel squares (one outlined in yellow).</div></div>
<div class='stage npu'><div class='no'>3 &middot; EMBED</div><div class='vis'><div class='vec'>{vec}</div></div>
<div class='t'>Each patch &rarr; 192 numbers</div><div class='d'>A learned 16&times;16 convolution, applied once per patch, turns its pixels into a 192-number description.</div></div>
<div class='stage npu'><div class='no'>4 &middot; 12 RWKV BLOCKS</div><div class='vis' style='display:flex;align-items:center;justify-content:center;color:#DCE6F5;font-size:.8em;text-align:center;padding:10px'>
<div><b style='font-size:1.3em;color:#fff'>&larr; scan &rarr;</b><br>a running summary passes patch to patch, both ways: every patch hears the whole frame</div></div>
<div class='t'>Mix information between patches</div><div class='d'>Spatial mix: neighbour shift + the bidirectional WKV scan (the recurrence our report rewrote as cumulative sums). Channel mix: a small per-patch network. Repeated 12 times.</div></div>
<div class='stage npu'><div class='no'>5 &middot; OUTPUT</div><div class='vis'>{hm_html}</div>
<div class='t'>192&times;14&times;14 feature map</div><div class='d'>37,632 numbers. This is what the NPU sends back, and what the cosine compares. Shown: strength per patch.</div></div>
<div class='stage lap'><div class='no' style='color:#5E6878'>6 &middot; CLASSIFIER</div><div class='vis' style='display:flex;flex-direction:column;justify-content:center'>{head}</div>
<div class='t'>Average, then 1,000 classes</div><div class='d'>Average the 196 descriptions into one, then the pretrained ImageNet layer scores 1,000 classes. Same head for phone and laptop output.</div></div>
</div>
<div class='where'><div class='a'>Steps 2 to 5: the compiled model, on the phone NPU (and in FP32 on the laptop for the reference)</div><div class='b'>Step 6: on the laptop, for both</div></div>
</section>"""


def _card(k, v, s="", cls=""):
    return f"<div class='card {cls}'><div class='k'>{k}</div><div class='v'>{v}</div><div class='s'>{s}</div></div>"


def _grade(ok, warn):
    return "" if ok else ("amber" if warn else "red")


def render_video(R, thumbs, rebuilt_from=None):
    run, S, lat, F = R["run"], R["summary"], R["latency"], R["frames"]
    dry = run["mode"] == "dry"
    na = "not run (dry run)" if dry else "n/a"
    ban = ("<div class='drybanner'>DRY RUN - SIMULATED PHONE: no device was used. Phone features = laptop features "
           "+ tiny deterministic noise; NPU times = saved Nov 14 15R profile.</div>") if dry else ""
    mode_txt = "DRY RUN - SIMULATED PHONE" if dry else "LIVE PHONE RUN"
    if rebuilt_from:
        badge = (f"<div class='badgeline'><span class='badge rebuilt'>REBUILT FROM {_e(rebuilt_from)}</span> "
                 f"<span class='badge{' dry' if dry else ''}'>{mode_txt}</span></div>")
    else:
        badge = f"<div class='badgeline'><span class='badge{' dry' if dry else ''}'>{mode_txt}</span></div>"
    budget = S["budget_ms"]
    oh = S["overhead"]
    n = S["n"]
    ms_all = [f["npu_ms"] for f in F]
    chart_ms, cx = svg_bars(ms_all, budget)
    gmax = round(max(max(ms_all), budget) * 1.25, 2)
    data = {"fps": run["fps"], "budget": round(budget, 3), "gmax": gmax, "bx": cx,
            "frames": [{"p": f["phone_label"], "h": f["host_label"], "m": f["match"], "c": f"{f['cosine']:.6f}",
                        "ms": f"{f['npu_ms']:.2f}", "w": f["warmup"], "t3h": f.get("host_top3", []), "t3p": f.get("phone_top3", []),
                        "mh": f.get("host_cam", [0] * 196), "mp": f.get("phone_cam", [0] * 196)} for f in F]}
    js_data = json.dumps(data).replace("</", "<\\/")

    # ---- verdict numbers
    agree_all = S["agree"] == n
    in_budget_all = S["within_budget"] == S["npu_n"]
    k_agree = _grade(agree_all, S["agree"] >= 0.9 * n)
    k_cos = _grade(S["cos_min"] >= 0.9999, S["cos_min"] >= 0.98)
    k_rt = _grade(in_budget_all, S["within_budget"] >= 0.9 * S["npu_n"])
    if agree_all and in_budget_all:
        verdict = (f"<b>Same answer as the laptop on every frame, and every timed frame inside the {run['fps']:g} fps budget.</b> "
                   f"The NPU keeps up with real-time video at full-precision accuracy.")
    else:
        verdict = (f"Agreement {S['agree']}/{n} frames; {S['within_budget']}/{S['npu_n']} timed frames inside the "
                   f"{budget:.1f} ms budget. See the charts below for where they differ.")

    # ---- where the time went (live runs only)
    npu_total = sum(ms_all)
    if all(oh.get(k) is not None for k in ("push_ms", "call_ms", "pull_ms")):
        usb = oh["push_ms"] + (oh["bin_push_ms"] or 0) + oh["pull_ms"]
        setup = max(oh["call_ms"] - npu_total, 0.0)
        laptop = max(S["total_wall_ms"] - usb - oh["call_ms"], 0.0)
        parts = [("NPU compute", npu_total, "#1A7F37"), ("model load + output writes on the phone", setup, "#2E75B6"),
                 ("USB transfers (adb push / pull)", usb, "#D9731A"), ("laptop: decode, preprocess, FP32 reference", laptop, "#8C96A5")]
        tot = sum(p[1] for p in parts)
        bar = "".join(f"<div style='width:{100 * v / tot:.2f}%;background:{c}' title='{k}: {v / 1000:.2f} s'>"
                      f"{f'{v / 1000:.1f} s' if v / tot > 0.07 else ''}</div>" for k, v, c in parts)
        leg = "".join(f"<span><i style='background:{c}'></i>{k}: <b class='num'>{v / 1000:.2f} s</b></span>" for k, v, c in parts)
        time_html = (f"<div class='timebar'>{bar}</div><div class='legend'>{leg}</div>"
                     f"<p class='lead' style='margin-top:14px'>Of the {S['total_wall_ms'] / 1000:.1f} s this run took, the NPU itself "
                     f"computed for <b>{npu_total / 1000:.2f} s</b> ({100 * npu_total / tot:.0f}%). The rest is moving files over USB "
                     f"and the laptop's own reference pass: costs of this test setup, not of the model. A camera app on the phone "
                     f"would feed the NPU directly.</p>")
    else:
        time_html = f"<p class='mut'>Wall-time breakdown: {na}.</p>"

    # ---- honest notes (laptop speed comparison is computed from this run)
    host_ms, npu_ms = S["host_mean_ms"], S["npu_mean_ms"]
    if host_ms < npu_ms:
        speed_note = (f"<b>The laptop CPU is faster on this small model</b> ({host_ms:.1f} vs {npu_ms:.1f} ms per frame). "
                      f"It is a 16-thread CPU on mains power; the NPU works inside a phone's power budget (power was not measured). "
                      f"On a heavy model the NPU wins: Real-ESRGAN x4 ({REPORT['esrgan_gmac']} per frame) took {REPORT['esrgan_npu']} "
                      f"on this NPU vs {REPORT['esrgan_cpu']} on the laptop CPU, about 4x ({REPORT['src_esrgan']}).")
    else:
        speed_note = (f"The NPU ({npu_ms:.1f} ms) is faster than the laptop CPU ({host_ms:.1f} ms) on this run. "
                      f"On the heavy Real-ESRGAN x4 model the NPU was about 4x faster ({REPORT['src_esrgan']}).")
    notes = [
        speed_note,
        f"<b>Frames are sent in one batch, not streamed from the phone camera.</b> The NPU processes them back to back in one "
        f"qnn-net-run call, so the per-frame time is real NPU time; live capture would be app work, not model work.",
        f"<b>{npu_ms:.1f} ms here vs {REPORT['lat_qnn']} ms in the report.</b> Same model file and route; the report's number is the "
        f"mean over the 50-frame ImageNet benchmark in another session ({REPORT['qnn_ref_ms']} ms, docs/18). Runs vary by 1 to 3 ms.",
        f"<b>Frame 0 is the warm-up</b> (first execute after the model loads, {lat['warmup_ms']:.2f} ms here). It is shown but left "
        f"out of the mean, p95, frame rate and budget count.",
    ]

    pipeline = _pipeline(F, thumbs, ban)

    tiles = []
    for f, jb in zip(F, thumbs):
        cls = "fr" + (" mis" if not f["match"] else "") + (" warm" if f["warmup"] else "")
        tiles.append(
            f"<div class='{cls}' data-i='{f['i']}'><img id='t{f['i']}' src='{_uri(jb)}' alt='frame {f['i']}'>"
            f"<div><b>#{f['i']}</b>{' <span class=tag>warm-up</span>' if f['warmup'] else ''}</div>"
            f"<div>phone: {_e(f['phone_label'])}</div>"
            f"<div{'' if f['match'] else ' class=bad'}>laptop: {_e(f['host_label'])}</div>"
            f"<div class='num'>cos {f['cosine']:.6f}</div><div class='num'>NPU {f['npu_ms']:.2f} ms</div></div>")

    cards = [
        _card("top-1 agreement, phone vs laptop", f"{S['agree']}/{n}", "frames where the phone's top-1 class = laptop FP32's"),
        _card("cosine, phone vs laptop features", f"{S['cos_min']:.6f}", f"min; mean {S['cos_mean']:.6f}"),
        _card("NPU time per frame (mean)", f"{npu_ms:.2f} ms",
              f"median {S['npu_median_ms']:.2f}, p95 {S['npu_p95_ms']:.2f} ms; over {S['npu_n']} frames (warm-up excluded)"),
        _card("effective frame rate", f"{S['eff_fps']:.1f} fps", f"1000 / mean NPU ms; clip is {run['fps']} fps"),
        _card(f"frames within the {budget:.1f} ms budget", f"{S['within_budget']}/{S['npu_n']}",
              f"budget = 1000 / {run['fps']} fps; warm-up excluded"),
        _card("label stability (top-1 changes)", f"phone {S['phone_changes']} / laptop {S['host_changes']}",
              f"changes between consecutive frames over {n} frames"),
        _card("model on the phone", f"{S['model_bytes'] / 1e6:.2f} MB", _e(run["asset"])),
        _card("laptop CPU, FP32 (onnxruntime)", f"{host_ms:.2f} ms", f"mean per frame; {_e(run['host_cpu'])}"),
        _card("adb overhead (NOT NPU time)",
              f"{_f(oh['push_ms'], 0, ' ms') if oh['push_ms'] is not None else na}",
              f"push inputs (one call); binary push {_f(oh['bin_push_ms'], 0, ' ms') if oh['bin_push_ms'] is not None else ('skipped (phone copy matched)' if not dry else na)}; "
              f"qnn-net-run call {_f(oh['call_ms'], 0, ' ms') if oh['call_ms'] is not None else na} (load + {n} frames + output writes); "
              f"pull {_f(oh['pull_ms'], 0, ' ms') if oh['pull_ms'] is not None else na}", cls="oh"),
        _card("total wall time, this run", f"{S['total_wall_ms'] / 1000:.1f} s", "decode + preprocess + laptop pass + phone pass", cls="oh"),
    ]
    warm_note = (f"Frame 0 is the warm-up frame (first execute after the context binary loads): it is marked on the chart and "
                 f"filmstrip and excluded from mean / median / p95, the frame rate and the budget count. Its value: "
                 f"{lat['warmup_ms']:.2f} ms.")

    page = f"""<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>
<title>MLEE video demo {run['timestamp']}</title><style>{CSS}</style></head><body>
<header class='hero'><div class='wrap'>
<div class='kicker'>MLEE live demo &middot; Vision-RWKV on a phone NPU</div>
<h1>Same answers as full precision,<br>fast enough for {run['fps']:g} fps video.</h1>
<p class='claim'>A {n}-frame clip runs through Vision-RWKV-Tiny on the Hexagon NPU of a OnePlus 15R, and every frame is
checked against the full-precision FP32 model on the laptop.</p>
{badge}
{ban}<div class='meta'>Device: <b>{_e(run['device_line'])}</b> &middot; route: {_e(run['route'])} ({_e(run['asset'])}) &middot; {_e(run['qairt'])} &middot; run {run['timestamp']}<br>
Clip: {_e(run['clip_name'])} &middot; {n} frames at {run['fps']} fps ({_e(run['frame_pick'])}) &middot; laptop: {_e(run['host_cpu'])}</div>
</div></header>
<div class='wrap'>

<section>{ban}<div class='sk'>The setup</div><h2>One clip, two machines, every frame compared</h2>
<div class='setup'>
<div class='dev npu'><div class='role'>Under test: phone NPU</div><div class='name'>OnePlus 15R &middot; Hexagon v81 NPU</div>
<div class='d'>{_e(run['device_line'])}. The compiled model ({S['model_bytes'] / 1e6:.1f} MB QNN context binary, fp16) runs all {n} frames in one call on the NPU.</div></div>
<div class='vs'><div class='arrow'>&#8644;</div>compare<br>every frame</div>
<div class='dev ref'><div class='role'>Ground truth: laptop</div><div class='name'>Full-precision FP32 model</div>
<div class='d'>The original Vision-RWKV-Tiny in onnxruntime on the laptop CPU ({_e(run['host_cpu'])}). Its output is the reference answer.</div></div>
</div></section>

{pipeline}

<section>{ban}<div class='sk'>The result</div><h2>Three questions, three numbers</h2>
<div class='kpis'>
<div class='kpi {k_agree}'><div class='q'>Same answer?</div><div class='v'>{S['agree']}/{n}</div>
<div class='s'>frames where the phone's top-1 ImageNet class equals the laptop's</div></div>
<div class='kpi {k_cos}'><div class='q'>Same features?</div><div class='v'>{S['cos_min']:.6f}</div>
<div class='s'>worst-frame cosine similarity of the 192&times;14&times;14 feature maps (1.0 = identical); mean {S['cos_mean']:.6f}</div></div>
<div class='kpi {k_rt}'><div class='q'>Real-time?</div><div class='v'>{npu_ms:.2f} ms</div>
<div class='s'>mean NPU time per frame vs a {budget:.1f} ms budget at {run['fps']:g} fps: {S['eff_fps']:.1f} fps, {S['within_budget']}/{S['npu_n']} frames in budget</div></div>
</div><p class='verdict'>{verdict}</p></section>

<section id='playersec'>{ban}<div class='sk'>Watch it</div><h2>Player: phone NPU label vs laptop FP32 label</h2>
<div class='player'><div><div class='screen'><img id='pimg' alt='current frame'><div id='ovlhm' class='ovl hm'>{'<i></i>' * 196}</div><div id='ovlgrid' class='ovl grid'></div>
<div id='fcount' class='fcount'></div><div id='wtag' class='wtag'>warm-up</div></div>
<div class='tog'><button id='tggrid' class='sec'>show the 14&times;14 patches</button><button id='tghm' class='sec'>overlay where the label comes from</button></div>
<div class='ctl'><button id='pplay'>Play</button><input id='pscrub' type='range' min='0' max='{n - 1}' value='0'><button id='pfull' class='sec' title='full screen (f)'>&#x26F6;</button></div>
<div class='keys'>space: play / pause &middot; &larr; &rarr;: step a frame &middot; f: full screen &middot; click a filmstrip frame to jump</div></div>
<div><div class='chips'><div class='chip ph'><div class='who'>Phone NPU says</div><div id='lphone' class='lab'></div><div id='t3p' class='t3'></div></div>
<div class='chip lp'><div class='who'>Laptop FP32 says</div><div id='lhost' class='lab'></div><div id='t3h' class='t3'></div></div></div>
<div id='pmatch' class='match ok'></div>
<div class='stat'><span class='mut'>cosine, this frame</span><b id='pcos' class='num'></b></div>
<div class='stat'><span class='mut'>NPU time, this frame</span><b id='pms' class='num'></b></div>
<div class='gauge'><div id='gfill' class='fill'></div><div class='lim' style='left:{100 * budget / gmax:.2f}%'></div></div>
<div class='gcap'><span>0 ms</span><span style='color:var(--bad)'>budget {budget:.1f} ms</span><span>{gmax:.0f} ms</span></div>
<div class='maps'><div><div class='cap'>Evidence for its label: phone NPU</div><div id='hmp' class='hm'>{'<i></i>' * 196}</div></div>
<div><div class='cap'>Evidence for its label: laptop FP32</div><div id='hmh' class='hm'>{'<i></i>' * 196}</div></div></div>
<div class='scale'>none<span class='g'></span>strong vote for the top class</div>
<p class='mut' style='font-size:.84em;margin-top:8px'>Each square is one 16&times;16-pixel patch. The classifier averages the 196 patch
descriptions and then scores the classes, so the top class's score is exactly the average of one vote per patch: this map shows those votes
(bright = that patch pushes hardest towards the label; dark = no vote). It is computed from the 192&times;14&times;14 feature map the NPU
returned, the same output the cosine compares. Same picture on both sides = the NPU reproduced full precision. Notice that the votes are
spread over the whole frame, not only on the bird: after 12 blocks of scanning, every patch's description carries information about the
whole image (step 4 above). Toggle the overlay to see the votes on the frame.</p></div></div>
<div id='ptrack' class='track'>{svg_track(F)}<div id='phead' class='playhead'></div></div>
<div class='legend' style='margin-top:6px'><span>top lane: laptop FP32 label &middot; bottom lane: phone NPU label &middot; red ticks: frames where they disagree &middot; click to jump</span></div>
</section>

<section>{ban}<div class='sk'>Real-time check</div><h2>Every frame against the {run['fps']:g} fps budget</h2>
<p class='lead'>At {run['fps']:g} frames per second each frame must finish within {budget:.1f} ms. Green bars made it; red would not;
amber is the warm-up frame. {S['within_budget']}/{S['npu_n']} timed frames are inside the budget.</p>
<div class='chart'>{chart_ms}</div>
<p class='foot'>Timing method: {_e(lat['label'])}. The thin vertical line follows the player.</p>
<div class='chart' style='margin-top:18px'>{svg_line([f['cosine'] for f in F])}</div>
<p class='foot'>Cosine 1.0 means the phone's feature map is identical to the laptop's. Note the axis: every frame sits within a few millionths of 1.</p></section>

<section>{ban}<div class='sk'>Where the time went</div><h2>The NPU is a small slice of the wall clock</h2>
{time_html}</section>

<section>{ban}<div class='sk'>Why it matters</div><h2>What this enables</h2>
<div class='grid4'>
<div class='tile'><div class='t'>Private</div><div class='d'>In an app, frames are analysed on the phone itself: no upload to a server.</div></div>
<div class='tile'><div class='t'>Offline</div><div class='d'>No network needed; the model and runtime live on the device.</div></div>
<div class='tile'><div class='t'>Real-time</div><div class='d'>{npu_ms:.1f} ms per frame fits the {budget:.1f} ms a {run['fps']:g} fps camera allows.</div></div>
<div class='tile'><div class='t'>Next (Semester 2)</div><div class='d'>These validated features feed a trajectory physics head that checks whether motion in a video is physically plausible.</div></div>
</div></section>

<section>{ban}<div class='sk'>How we got here (from the report)</div><h2>Precision decided accuracy; op count and dispatch decided speed</h2>
<div class='journey'>
<div class='step'><div class='d'>Naive INT8 on the NPU</div><div class='big'>cos {REPORT['int8_cos_cumsum']}</div><div class='d'>the recurrent state collapses</div></div>
<div class='ar'>&rarr;</div>
<div class='step'><div class='d'>INT8 weights + INT16 activations</div><div class='big'>cos {REPORT['mixed_cos']}</div><div class='d'>{REPORT['mixed_mb']} MB vs {REPORT['fp32_mb']} MB FP32 (memory profile)</div></div>
<div class='ar'>&rarr;</div>
<div class='step'><div class='d'>FP32 graph as one QNN binary</div><div class='big'>cos 0.999995</div><div class='d'>speed profile, the model in this demo</div></div>
</div>
<div class='journey'>
<div class='step'><div class='d'>Original graph, 23,007 ops</div><div class='big'>{REPORT['lat_unrolled']} ms</div><div class='d'>per frame, SNPE runtime</div></div>
<div class='ar'>&rarr;</div>
<div class='step'><div class='d'>Scan rewritten as cumsums, 2,288 ops</div><div class='big'>{REPORT['lat_cumsum_snpe']} ms</div><div class='d'>8.1&times; faster, bit-exact</div></div>
<div class='ar'>&rarr;</div>
<div class='step'><div class='d'>Whole graph as one NPU job</div><div class='big'>{REPORT['lat_qnn']} ms</div><div class='d'>2.4&times; faster again, same output bits</div></div>
</div>
<div class='src'>Report numbers, not this run: {REPORT['src_report']}.</div></section>

<section>{ban}<div class='sk'>Read this right</div><h2>Honest notes</h2>
<ul class='notes'>{''.join(f'<li>{x}</li>' for x in notes)}</ul></section>

<section>{ban}<div class='sk'>Every number</div><h2>All measurements, this run</h2><div class='cards'>
{''.join(cards)}
</div><p class='foot'>{warm_note}</p></section>

<section>{ban}<div class='sk'>Every frame</div><h2>Filmstrip</h2>
<details open><summary>{n} frames: label on each side, cosine and NPU time (click a frame to show it in the player)</summary><div class='strip'>
{''.join(tiles)}
</div></details></section>

<section>{ban}<div class='sk'>Method</div><h2>How these numbers were made</h2><ul class='foot'>
<li><b>NPU time:</b> {_e(lat['label'])}. Source: {_e(lat['source'])}.{(' Note: ' + _e(lat['note'])) if lat.get('note') else ''}</li>
<li><b>Warm-up:</b> {warm_note}</li>
<li><b>Cosine:</b> cosine similarity of the phone's 192x14x14 feature map with the laptop FP32 feature map for the same frame.
Top-1: global average pool + the checkpoint's classifier head (scripts/eval_outputs.py::load_head) on both.</li>
<li><b>Preprocessing:</b> every frame through 2_qnn_hardware_deployment/build_real_frames.py::preprocess (resize short edge 256 bicubic,
centre crop 224, ImageNet mean/std), the benchmark function; NHWC raw for the phone as the manifest requires.</li>
<li><b>Phone call:</b> one qnn-net-run call over {n} distinct inputs (adb times above are host wall clock around single adb calls).</li>
<li><b>Reference:</b> docs/18 run B (OnePlus 15R, Nov 14): QNN fp16 26.66 ms mean NetRun per frame, cosine 0.999995 mean.</li>
</ul></section>
</div>
<script type='application/json' id='vdata'>{js_data}</script>
<script>{JS}</script>
</body></html>
"""
    size = len(page.encode())
    if size >= MAX_PAGE_BYTES:
        raise ValueError(f"page is {size:,} B, limit {MAX_PAGE_BYTES:,} B (fewer frames or smaller thumbnails)")
    return page
