"""Scene-based presentation deck for the video demo: one offline HTML file that IS the talk.

render_deck(R, thumbs, rebuilt_from=None) -> str
  R      = the results dict video_demo.py writes as results.json (schema: VIDEO_DEMO_DESIGN.md B5)
  thumbs = list of JPEG bytes, one per frame

Design rules (VIDEO_DEMO_DESIGN.md Part B and the P1 brief):
- A fixed 1920x1080 stage, scaled to the window with a CSS transform (letterboxed), so the layout
  never reflows on an unknown projector.
- Blue = laptop FP32 reference, orange = phone NPU, on every scene. Gold = the 33.3 ms budget line.
- Everything run-specific lives in <script type=application/json id=ddata> and is drawn by ONE JS
  function, applyRun(data). A local server can later call applyRun(newRun) without a reload.
  The only run-specific thing outside ddata is the body class 'dry' (a no-JS / print fallback that
  applyRun overrides).
- Report numbers come from video_page.REPORT, always labelled as report numbers.
- Keys: right / space / PageDown next step or scene; left / PageUp back; Home first; 1-9 jump;
  p presenter overlay; b blank; r replay; f full screen. Scene 5: k play / pause, ',' '.' step.
No external src / href, no CDN, no web fonts (Bahnschrift ships with Windows).
"""
import json

from video_page import MAX_PAGE_BYTES, REPORT, _e, _uri

# (id, short title for navigation, presenter notes). Numbering is final (P1 brief, step 4).
SCENES = [
    ("s1", "Title", "Introduce the team. Teach the colour code once: blue is the laptop running the full-precision "
     "model, orange is the phone NPU under test. The gold line is the 33.3 ms one 30 fps frame allows; it returns on every result."),
    ("s2", "Problem and targets", "Vision-RWKV: cost grows linearly with the number of patches, not with its square. "
     "NPUs want integers; RWKV breaks under standard post-training quantization (RWKVQuant). Targets: cosine >= 0.98, about 75% smaller, <= 25 ms."),
    ("s3", "What the model does", "Six stages. Steps 2 to 5 run on the NPU; step 6, the classifier, runs on the laptop for both outputs."),
    ("sP", "Pick a video", "Pick a clip. One live run takes about 16 to 20 s from this laptop (P0b measured 16.3 s)."),
    ("s4", "Run replay", "The adb sequence of this run, one row per call, with its time. One qnn-net-run call for all frames."),
    ("s5", "Watch it", "k pauses, comma and full stop step one frame. Point at the two labels, the cosine, and the gauge against the "
     "gold budget line. The maps are an exact per-patch split of the class score, not attention. Frame 0 is the warm-up."),
    ("s6", "Verdict", "Three numbers first, then press right for the per-frame bars. Frame 0 is the warm-up and is excluded. "
     "If the runtime timer was unavailable, say so: wall-clock time includes model load and output writes, so it is not graded."),
    ("s7", "Precision", "WKV recurrence; why INT8 collapses; INT16 activations + INT8 weights. Report numbers."),
    ("s8", "Speed", "Cumsum rewrite 23,007 to 2,288 ops, bit-exact; SNPE per-op dispatch about 21 us x 2,288; one QNN binary. Report numbers."),
    ("s9", "Results and profiles", "Gates: accuracy pass, memory exceeded, latency near miss (about 7% over 25 ms). Speed and memory profiles."),
    ("s10", "Honest notes", "Laptop faster on this small model; ESRGAN x4 about 4x faster on the NPU; no power measured; batch, not camera."),
    ("s11", "Semester 2", "Q-shift fusion (about 900 ops) toward < 25 ms; fused WKV op; newer QAIRT 16-bit; trajectory head on these features."),
    ("s12", "Thank you", "Recap the three run numbers and the report journey, then take questions. Appendix scenes follow."),
    ("sA1", "All measurements", "Every number of this run, for questions."),
    ("sA2", "Method", "How each number was made, with sources. Examiners ask how it was timed."),
    ("sA3", "Filmstrip", "Every frame of this run."),
]

CSS = r"""
:root{--navy:#1B2A4A;--deep:#24365E;--lap:#2E75B6;--pho:#D9731A;--gold:#C9A227;--ok:#1A7F37;--near:#D9731A;--bad:#C93C3C;
--ink:#FFFFFF;--steel:#C9D3E3;--rule:#3A4E78;--r:6px}
html,body{margin:0;height:100%;background:#0E1626;overflow:hidden}
#stage{position:absolute;left:0;top:0;width:1920px;height:1080px;transform-origin:0 0;background:var(--navy);color:var(--ink);
font-family:Bahnschrift,"DIN Alternate","Segoe UI",system-ui,sans-serif;font-size:28px;line-height:1.35;
font-variant-numeric:tabular-nums;overflow:hidden}
.scene{position:absolute;inset:0;padding:96px 120px 72px;box-sizing:border-box;display:none;overflow:hidden}
.scene.on{display:block}
h1{font-size:120px;line-height:1.0;font-weight:600;margin:0;font-stretch:75%;font-variation-settings:"wdth" 75;letter-spacing:-.5px}
h2{font-size:56px;line-height:1.12;font-weight:600;margin:0 0 44px;max-width:1500px}
p{margin:0}
.lead{font-size:40px;line-height:1.25;color:var(--steel);max-width:1100px}
.sm{font-size:24px;color:var(--steel)}
.big{font-size:120px;line-height:1;font-weight:600;font-stretch:75%;font-variation-settings:"wdth" 75}
.mid{font-size:80px;line-height:1;font-weight:600;font-stretch:75%;font-variation-settings:"wdth" 75}
.lapc{color:#6FA8DC}.phoc{color:#F0A060}
.drybar{display:none;position:absolute;left:0;right:0;top:0;height:44px;background:var(--bad);color:#fff;font-size:24px;
line-height:44px;padding-left:120px;font-weight:600;z-index:5}
body.dry .drybar{display:block}
[data-step]{opacity:0;transition:opacity .4s ease-out}
[data-step].shown{opacity:1}
.pill{display:inline-block;border-radius:var(--r);padding:2px 14px;font-size:24px;font-weight:600;color:#fff;background:var(--rule)}
.pill.ok{background:var(--ok)}.pill.near{background:var(--near)}.pill.bad{background:var(--bad)}
/* scene 1 */
#s1 .phone{position:absolute;right:200px;top:150px;width:330px;height:690px}
#s1 h1{margin-top:40px}
#s1 .sub{font-size:40px;line-height:1.25;color:var(--steel);max-width:1060px;margin-top:40px}
#s1 .budget{position:absolute;left:120px;top:606px;width:1240px;height:60px}
#s1 .chan{position:absolute;left:120px;top:700px;font-size:30px}
#s1 .chan div{display:flex;align-items:center;gap:18px;margin-bottom:10px}
#s1 .chan i{display:inline-block;width:44px;height:10px;border-radius:2px}
#s1 .cred{position:absolute;left:120px;bottom:72px;font-size:30px;line-height:1.4}
#s1 .cred b{font-weight:600}
#s1 .dev{position:absolute;right:120px;bottom:72px;text-align:right;font-size:28px;color:var(--steel);line-height:1.5}
.badge{display:inline-block;border:2px solid var(--gold);color:var(--ink);border-radius:var(--r);padding:4px 16px;font-size:28px;font-weight:600}
body.dry .badge{border-color:var(--bad)}
.go .phone{animation:fadein .6s ease-out both}
.go .budget line.draw{animation:draw .7s ease-out .2s both}
.go .badge{animation:pulse .6s ease-out .9s 1}
@keyframes fadein{from{opacity:0}to{opacity:1}}
@keyframes draw{from{stroke-dashoffset:1240}to{stroke-dashoffset:0}}
@keyframes pulse{0%{box-shadow:0 0 0 0 rgba(201,162,39,.7)}100%{box-shadow:0 0 0 22px rgba(201,162,39,0)}}
/* scene 5 */
#s5 .cols{display:grid;grid-template-columns:460px 1fr 460px;gap:40px;height:700px}
#s5 .chan h3{font-size:28px;font-weight:600;margin:0 0 6px}
#s5 .lapcol h3{color:#6FA8DC}#s5 .phocol h3{color:#F0A060}
#s5 .phocol{text-align:left}
#s5 .lab{font-size:56px;line-height:1.05;font-weight:600;min-height:118px;font-stretch:75%;font-variation-settings:"wdth" 75}
.t3 div{display:grid;grid-template-columns:1fr 110px;font-size:26px;margin-top:6px;color:var(--steel)}
.t3 .tr{grid-column:1/3;height:8px;background:var(--deep);border-radius:2px;margin-top:3px}
.t3 .tr b{display:block;height:100%;border-radius:2px}
.lapcol .t3 .tr b{background:var(--lap)}.phocol .t3 .tr b{background:var(--pho)}
.hm{display:grid;grid-template-columns:repeat(14,20px);grid-auto-rows:20px;width:280px;border:4px solid;border-radius:var(--r);overflow:hidden;margin-top:22px}
.lapcol .hm{border-color:var(--lap)}.phocol .hm{border-color:var(--pho)}
.hmcap{font-size:24px;color:var(--steel);margin-top:8px}
#s5 .mid5{display:flex;flex-direction:column;align-items:center}
#s5 .screen{position:relative;width:520px;height:520px;border-radius:var(--r);overflow:hidden;background:var(--deep)}
#s5 .screen img{width:100%;height:100%;display:block}
#s5 .wtag{position:absolute;left:12px;top:12px;font-size:24px;background:rgba(27,42,74,.85);padding:2px 12px;border-radius:var(--r);display:none}
#s5 .row{display:flex;justify-content:space-between;width:520px;margin-top:18px;font-size:28px;align-items:baseline}
#s5 .row b{font-size:40px;font-weight:600;font-stretch:75%;font-variation-settings:"wdth" 75}
#s5 .gauge{position:relative;width:520px;height:14px;background:var(--deep);border-radius:3px;margin-top:12px}
#s5 .gauge .fill{position:absolute;left:0;top:0;bottom:0;background:var(--pho);border-radius:3px}
#s5 .gauge .lim{position:absolute;top:-10px;bottom:-10px;width:4px;background:var(--gold)}
#s5 .gcap{width:520px;display:flex;justify-content:space-between;font-size:24px;color:var(--steel);margin-top:12px}
#s5 .track{position:absolute;left:120px;right:120px;bottom:64px;height:96px;cursor:pointer}
body.wall #s5 .gauge .fill{background:var(--steel)}
/* scene 6 */
#s6 .kpis{display:grid;grid-template-columns:repeat(3,1fr);gap:60px;margin-top:8px}
#s6 .q{font-size:30px;color:var(--steel);margin-bottom:10px}
#s6 .kpi .big{margin:16px 0 10px}
#s6 .kpi .sub{font-size:28px;color:var(--steel);max-width:480px}
#s6 .kpi .warn{font-size:40px;line-height:1.15;color:#F0A060;margin:16px 0 10px;font-weight:600}
#s6 .chart{position:absolute;left:120px;right:120px;bottom:64px;height:400px}
#s6 .bar{transform-box:fill-box;transform-origin:50% 100%;transition:transform .3s ease-out}
#s6 .chart.pre .bar{transform:scaleY(0)}
/* placeholders and scene 12 */
.coming{font-size:30px;color:var(--steel);border-left:6px solid var(--rule);padding-left:24px;max-width:1100px}
#s12 .rec{display:grid;grid-template-columns:repeat(3,1fr);gap:60px;margin-top:20px}
#s12 .rec .sub{font-size:28px;color:var(--steel);margin-top:8px}
#s12 .rep{margin-top:70px;font-size:30px;color:var(--steel);line-height:1.6}
#s12 .repo{position:absolute;left:120px;bottom:72px;font-size:30px}
/* presenter + blank (window coordinates, not scaled) */
#presenter{display:none;position:fixed;right:16px;bottom:16px;width:560px;max-height:70vh;overflow:auto;background:#0E1626;color:#fff;
border:2px solid var(--gold);border-radius:6px;padding:16px 20px;font:18px/1.45 Bahnschrift,"Segoe UI",system-ui,sans-serif;z-index:20}
#presenter.on{display:block}
#presenter .t{font-size:22px;font-weight:600}#presenter .k{color:#C9D3E3;font-size:15px;margin-top:10px}
#blank{display:none;position:fixed;inset:0;background:#000;z-index:30}#blank.on{display:block}
@media (prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
@media print{
 @page{size:1920px 1080px;margin:0}
 html,body{overflow:visible;height:auto;background:var(--navy);-webkit-print-color-adjust:exact;print-color-adjust:exact}
 #stage{position:static;transform:none!important;height:auto;overflow:visible}
 .scene{display:block!important;position:relative;width:1920px;height:1080px;break-after:page;page-break-after:always;background:var(--navy)}
 [data-step]{opacity:1!important}
 #s6 .chart.pre .bar{transform:none!important}
 #presenter,#blank{display:none!important}
 *{animation:none!important;transition:none!important}
}
"""

JS = r"""
const $ = id => document.getElementById(id);
const RM = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
const stage = $('stage');
const scenes = Array.from(document.querySelectorAll('.scene'));
let idx = 0, step = 0, D = null, cur = 0, timer = null, t0 = Date.now();
const esc = s => String(s).replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
const f2 = v => (v == null ? 'n/a' : (+v).toFixed(2)), f6 = v => (v == null ? 'n/a' : (+v).toFixed(6));
const MON = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];

/* ---------- stage fit ---------- */
function fit() {
  const s = Math.min(innerWidth / 1920, innerHeight / 1080);
  stage.style.transform = 'translate(' + (innerWidth - 1920 * s) / 2 + 'px,' + (innerHeight - 1080 * s) / 2 + 'px) scale(' + s + ')';
}
addEventListener('resize', fit); fit();

/* ---------- scene engine ---------- */
const steps = sc => Array.from(sc.querySelectorAll('[data-step]')).sort((a, b) => a.dataset.step - b.dataset.step);
function setSteps(sc, k) { steps(sc).forEach(el => el.classList.toggle('shown', +el.dataset.step <= k)); if (HOOK[sc.id] && HOOK[sc.id].step) HOOK[sc.id].step(k); }
function maxStep(sc) { const s = steps(sc); return s.length ? Math.max(...s.map(e => +e.dataset.step)) : 0; }
function go(i, k) {
  i = Math.max(0, Math.min(scenes.length - 1, i));
  const old = scenes[idx];
  if (old && HOOK[old.id] && HOOK[old.id].leave) HOOK[old.id].leave();
  scenes.forEach((s, j) => s.classList.toggle('on', j === i));
  idx = i; step = k || 0;
  setSteps(scenes[i], step);
  history.replaceState(null, '', '#' + scenes[i].id);
  enter(scenes[i]);
  presenter();
}
function enter(sc) { if (HOOK[sc.id] && HOOK[sc.id].enter) HOOK[sc.id].enter(); }
function next() { const sc = scenes[idx]; if (step < maxStep(sc)) { step++; setSteps(sc, step); presenter(); } else if (idx < scenes.length - 1) go(idx + 1, 0); }
function prev() { const sc = scenes[idx]; if (step > 0) { step--; setSteps(sc, step); presenter(); } else if (idx > 0) go(idx - 1, maxStep(scenes[idx - 1])); }
function presenter() {
  const p = $('presenter'); if (!p.classList.contains('on')) return;
  const sc = scenes[idx], nx = scenes[idx + 1], e = Math.floor((Date.now() - t0) / 1000);
  p.innerHTML = '<div class="t">' + (idx + 1) + ' / ' + scenes.length + '  ' + esc(sc.dataset.title) + '</div>' +
    '<div>' + esc(sc.dataset.notes) + '</div>' +
    '<div class="k">elapsed ' + Math.floor(e / 60) + ':' + String(e % 60).padStart(2, '0') +
    (maxStep(sc) ? ', step ' + step + ' of ' + maxStep(sc) : '') + '<br>next: ' + (nx ? esc(nx.dataset.title) : 'end') +
    '<br>keys: right/space next, left back, 1-9 jump, b blank, r replay, f full screen' + (sc.id === 's5' ? ', k play, , . step' : '') + '</div>';
}
setInterval(presenter, 1000);
document.addEventListener('keydown', e => {
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  const k = e.key, inW = scenes[idx].id === 's5';
  if (k === 'ArrowRight' || k === 'PageDown' || k === ' ') { e.preventDefault(); next(); }
  else if (k === 'ArrowLeft' || k === 'PageUp') { e.preventDefault(); prev(); }
  else if (k === 'Home') go(0, 0);
  else if (k === 'End') go(scenes.length - 1, 0);
  else if (/^[1-9]$/.test(k)) { const j = scenes.findIndex(s => s.id === 's' + k); if (j >= 0) go(j, 0); }
  else if (k === 'p') { $('presenter').classList.toggle('on'); presenter(); }
  else if (k === 'b') $('blank').classList.toggle('on');
  else if (k === 'r') { setSteps(scenes[idx], step); enter(scenes[idx]); }
  else if (k === 'f') { if (!document.fullscreenElement) document.documentElement.requestFullscreen(); else document.exitFullscreen(); }
  else if (inW && k === 'k') togglePlay();
  else if (inW && k === ',') { stopPlay(); show((cur - 1 + D.frames.length) % D.frames.length); }
  else if (inW && k === '.') { stopPlay(); show((cur + 1) % D.frames.length); }
});

/* ---------- helpers ---------- */
function countUp(el, to, fmt, ms) {
  if (RM) { el.textContent = fmt(to); return; }
  const s = performance.now(), from = 0;
  (function tick(now) {
    const u = Math.min(1, (now - s) / (ms || 700)), e = 1 - Math.pow(1 - u, 3);
    el.textContent = fmt(from + (to - from) * e);
    if (u < 1) requestAnimationFrame(tick);
  })(s);
}
function badgeText(d) {
  const ts = d.run.timestamp || '', y = +ts.slice(0, 4), mo = +ts.slice(4, 6), dd = +ts.slice(6, 8), hh = ts.slice(9, 11), mi = ts.slice(11, 13);
  if (d.run.mode === 'dry') return 'DRY RUN, simulated phone, ' + dd + ' ' + MON[mo - 1] + ' ' + y;
  const now = new Date();
  const today = now.getFullYear() === y && now.getMonth() + 1 === mo && now.getDate() === dd;
  if (today && !d.rebuilt_from) return 'LIVE RUN, 15R, today ' + hh + ':' + mi;
  return 'SAVED RUN, ' + dd + ' ' + MON[mo - 1] + ' ' + y + (d.rebuilt_from ? ', rebuilt' : '');
}
function grade(ok, near) { return ok ? 'ok' : (near ? 'near' : 'bad'); }
const GWORD = {ok: 'pass', near: 'near', bad: 'fail'};
/* evidence ramp: luminance only (navy to steel to white), so blue and orange keep their channel meaning */
const STOPS = [[0, [36, 54, 94]], [0.5, [111, 134, 173]], [1, [255, 255, 255]]];
function cmap(t) {
  t = Math.max(0, Math.min(1, t));
  for (let i = 1; i < STOPS.length; i++) if (t <= STOPS[i][0]) {
    const [a, ca] = STOPS[i - 1], [b, cb] = STOPS[i], u = (t - a) / (b - a);
    return 'rgb(' + ca.map((c, j) => Math.round(c + u * (cb[j] - c))).join(',') + ')';
  }
}
function paint(id, vals, lo, hi) { const c = $(id).children; for (let i = 0; i < 196; i++) c[i].style.background = cmap((vals[i] - lo) / (hi - lo || 1)); }
function segs(labels) { const out = []; let s = 0; for (let i = 1; i <= labels.length; i++) if (i === labels.length || labels[i] !== labels[s]) { out.push([s, i, labels[s]]); s = i; } return out; }

/* ---------- scene 5: player ---------- */
function top3(id, t3) {
  $(id).innerHTML = (t3 || []).map(([l, p]) => '<div><span>' + esc(l) + '</span><b style="text-align:right;font-weight:600">' +
    (100 * p).toFixed(1) + '%</b><span class="tr"><b style="width:' + (100 * p).toFixed(1) + '%"></b></span></div>').join('');
}
function show(k) {
  const f = D.frames[k], S = D.summary; cur = k;
  $('w5img').src = f.img;
  $('w5lh').textContent = f.h; $('w5lp').textContent = f.p;
  top3('w5t3h', f.t3h); top3('w5t3p', f.t3p);
  const all = f.mh.concat(f.mp).slice().sort((a, b) => a - b);
  const lo = Math.min(0, all[0]), hi = all[Math.floor(0.98 * (all.length - 1))];
  paint('w5mh', f.mh, lo, hi); paint('w5mp', f.mp, lo, hi);
  const m = $('w5match'); m.className = 'pill ' + (f.m ? 'ok' : 'bad'); m.textContent = f.m ? 'same class' : 'different class';
  $('w5fr').textContent = 'frame ' + k + ' of ' + (D.frames.length - 1);
  $('w5cos').textContent = f6(f.c);
  $('w5ms').textContent = f2(f.ms) + ' ms';
  $('w5wtag').style.display = f.w ? 'block' : 'none';
  $('w5fill').style.width = Math.min(100, 100 * f.ms / D.gmax) + '%';
  const ph = $('w5head'); if (ph) { const x = D.tx0 + (k + 0.5) * D.tfw; ph.setAttribute('x1', x); ph.setAttribute('x2', x); }
}
function togglePlay() { if (timer) stopPlay(); else timer = setInterval(() => show((cur + 1) % D.frames.length), 1000 / D.run.fps); }
function stopPlay() { if (timer) { clearInterval(timer); timer = null; } }
function trackSVG(d) {
  const W = 1680, lane = 36, gap = 8, n = d.frames.length, x0 = 130, fw = (W - x0) / n;
  d.tx0 = x0; d.tfw = fw;
  const H = 2 * lane + gap + 16;
  const lanes = [['Laptop', d.frames.map(f => f.h), 'var(--lap)', 0], ['Phone', d.frames.map(f => f.p), 'var(--pho)', lane + gap]];
  let g = '<svg viewBox="0 0 ' + W + ' ' + H + '" width="' + W + '" height="' + H + '" role="img" aria-label="top-1 label per frame, laptop and phone">';
  for (const [who, labs, col, y] of lanes) {
    g += '<text x="0" y="' + (y + 27) + '" font-size="26" fill="' + (who === 'Laptop' ? '#6FA8DC' : '#F0A060') + '" font-weight="600">' + who + '</text>';
    for (const [s, e, lab] of segs(labs)) {
      const x = x0 + s * fw, w = (e - s) * fw;
      g += '<rect x="' + (x + 1).toFixed(1) + '" y="' + y + '" width="' + Math.max(w - 2, 1).toFixed(1) + '" height="' + lane + '" rx="4" fill="' + col + '"><title>' + who + ': ' + esc(lab) + ', frames ' + s + ' to ' + (e - 1) + '</title></rect>';
      if (w > 120) g += '<text x="' + (x + 14).toFixed(1) + '" y="' + (y + 26) + '" font-size="24" font-weight="600" fill="#fff">' + esc(lab) + '</text>';
    }
  }
  const hl = d.frames.map(f => f.h);
  for (let i = 1; i < n; i++) if (hl[i] !== hl[i - 1]) g += '<line x1="' + (x0 + i * fw).toFixed(1) + '" y1="-2" x2="' + (x0 + i * fw).toFixed(1) + '" y2="' + (2 * lane + gap + 2) + '" stroke="#fff" stroke-width="4"/>';
  d.frames.forEach((f, i) => { if (!f.m) g += '<rect x="' + (x0 + i * fw).toFixed(1) + '" y="' + (2 * lane + gap + 6) + '" width="' + Math.max(fw - 1, 2).toFixed(1) + '" height="10" fill="var(--bad)"/>'; });
  g += '<line id="w5head" x1="' + (x0 + fw / 2) + '" y1="-4" x2="' + (x0 + fw / 2) + '" y2="' + (2 * lane + gap + 4) + '" stroke="#fff" stroke-width="3" stroke-opacity=".9"/>';
  return g + '</svg>';
}

/* ---------- scene 6: bars ---------- */
function barsSVG(d) {
  const W = 1680, H = 400, l = 70, r = 20, t = 20, b = 44, fr = d.frames, n = fr.length, bud = d.summary.budget_ms, wall = d.latency.method === 'wall';
  const ms = fr.map(f => f.ms), hi = Math.max(Math.max(...ms), bud) * 1.2, bw = (W - l - r) / n, Y = v => t + (H - t - b) * (1 - v / hi);
  let g = '<svg viewBox="0 0 ' + W + ' ' + H + '" width="' + W + '" height="' + H + '" role="img" aria-label="NPU time per frame against the budget">';
  const stepv = hi > 60 ? 20 : 10;
  for (let v = 0; v <= hi; v += stepv) g += '<line x1="' + l + '" y1="' + Y(v).toFixed(1) + '" x2="' + (W - r) + '" y2="' + Y(v).toFixed(1) + '" stroke="#3A4E78" stroke-width="1"/><text x="' + (l - 12) + '" y="' + (Y(v) + 8).toFixed(1) + '" font-size="24" text-anchor="end" fill="#C9D3E3">' + v + '</text>';
  fr.forEach((f, i) => {
    const x = l + i * bw + 0.15 * bw, w = 0.7 * bw, y = Y(f.ms), h = H - b - y, dl = RM ? 0 : Math.round(400 * i / n);
    let fill = wall ? '#C9D3E3' : (f.ms <= bud ? 'var(--pho)' : 'var(--bad)'), extra = '';
    if (f.w) { fill = 'none'; extra = ' stroke="' + (wall ? '#C9D3E3' : 'var(--pho)') + '" stroke-width="3"'; }
    g += '<rect class="bar' + (f.w ? ' warm' : '') + '" x="' + x.toFixed(1) + '" y="' + y.toFixed(1) + '" width="' + w.toFixed(1) + '" height="' + h.toFixed(1) + '" fill="' + fill + '"' + extra + ' style="transition-delay:' + dl + 'ms"><title>frame ' + i + ': ' + f2(f.ms) + ' ms' + (f.w ? ' (warm-up, excluded)' : '') + '</title></rect>';
    if (i % 10 === 0) g += '<text x="' + (l + (i + 0.5) * bw).toFixed(1) + '" y="' + (H - b + 32) + '" font-size="24" text-anchor="middle" fill="#C9D3E3">' + i + '</text>';
  });
  const w0 = fr.findIndex(f => f.w);
  if (w0 >= 0) g += '<text x="' + (l + w0 * bw).toFixed(1) + '" y="' + (Y(fr[w0].ms) - 12).toFixed(1) + '" font-size="24" fill="#C9D3E3">warm-up, excluded</text>';
  g += '<line x1="' + l + '" y1="' + Y(bud).toFixed(1) + '" x2="' + (W - r) + '" y2="' + Y(bud).toFixed(1) + '" stroke="var(--gold)" stroke-width="4"/>';
  g += '<text x="' + (W - r) + '" y="' + (Y(bud) - 14).toFixed(1) + '" font-size="28" font-weight="600" text-anchor="end" fill="var(--gold)">' + bud.toFixed(1) + ' ms budget at ' + d.run.fps + ' fps</text>';
  g += '<text x="' + l + '" y="' + (H - 2) + '" font-size="24" fill="#C9D3E3">' + (wall ? 'wall-clock per frame (ms), incl. model load and output writes; not graded' : 'NPU time per frame (ms), ' + esc(d.latency.method === 'runtime' ? 'runtime timer' : d.latency.method)) + '</text>';
  g += '<text x="' + (W - r) + '" y="' + (H - 2) + '" font-size="24" text-anchor="end" fill="#C9D3E3">frame</text>';
  return g + '</svg>';
}

/* ---------- applyRun: every run-specific thing on every scene ---------- */
function applyRun(d) {
  stopPlay();
  D = d;
  const S = d.summary, n = S.n, bud = S.budget_ms, wall = d.latency.method === 'wall';
  document.body.classList.toggle('dry', d.run.mode === 'dry');
  document.body.classList.toggle('wall', wall);
  d.gmax = Math.max(Math.max(...d.frames.map(f => f.ms)), bud) * 1.25;
  const V = {
    budget: bud.toFixed(1), fps: String(d.run.fps), device: d.run.device_line, clip: d.run.clip_name, n: String(n),
    agree: S.agree + '/' + n, cosmin: f6(S.cos_min), cosmean: f6(S.cos_mean), npumean: f2(S.npu_mean_ms),
    method: d.latency.label, badge: badgeText(d)
  };
  document.querySelectorAll('[data-v]').forEach(el => { if (V[el.dataset.v] != null) el.textContent = V[el.dataset.v]; });
  /* scene 1 */
  $('s1img').setAttribute('href', d.frames[0].img);
  /* scene 5 */
  $('w5h2').textContent = S.agree === n ? 'Phone and laptop name the same class on all ' + n + ' frames'
    : 'Phone and laptop name the same class on ' + S.agree + ' of ' + n + ' frames';
  $('w5track').innerHTML = trackSVG(d);
  $('w5lim').style.left = (100 * bud / d.gmax) + '%';
  $('w5gmax').textContent = d.gmax.toFixed(0) + ' ms';
  $('w5mslab').textContent = wall ? 'wall-clock per frame' : 'NPU time, this frame';
  show(0);
  /* scene 6 */
  const ga = grade(S.agree === n, S.agree >= 0.9 * n), gc = grade(S.cos_min >= 0.9999, S.cos_min >= 0.98);
  $('k6a').className = 'pill ' + ga; $('k6a').textContent = GWORD[ga];
  $('k6c').className = 'pill ' + gc; $('k6c').textContent = GWORD[gc];
  $('v6a').dataset.to = S.agree; $('v6c').dataset.to = S.cos_min; $('v6r').dataset.to = S.npu_mean_ms;
  $('v6a').textContent = S.agree + '/' + n; $('v6c').textContent = f6(S.cos_min);
  $('s6asub').textContent = 'frames where the phone\'s top-1 class equals the laptop\'s';
  $('s6csub').textContent = 'worst-frame cosine of the 192×14×14 feature maps; mean ' + f6(S.cos_mean);
  const kr = $('k6r'), rt = $('rt6'), warn = $('warn6');
  if (wall) {
    kr.className = 'pill near'; kr.textContent = 'not graded';
    rt.style.display = 'none'; warn.style.display = 'block';
    warn.textContent = 'runtime timer unavailable; wall-clock incl. load and writes';
    $('s6rsub').textContent = 'wall-clock ' + f2(S.npu_mean_ms) + ' ms per frame (one call / ' + n + ' frames); the ' + bud.toFixed(1) + ' ms budget is not judged on it';
    $('s6h2').textContent = 'Same answer on ' + S.agree + ' of ' + n + ' frames; NPU time not measured by the runtime this run';
  } else {
    const gr = grade(S.within_budget === S.npu_n, S.within_budget >= 0.9 * S.npu_n);
    kr.className = 'pill ' + gr; kr.textContent = GWORD[gr];
    rt.style.display = 'block'; warn.style.display = 'none';
    $('v6r').textContent = f2(S.npu_mean_ms) + ' ms';
    $('s6rsub').textContent = 'mean NPU time vs ' + bud.toFixed(1) + ' ms; ' + S.within_budget + '/' + S.npu_n + ' frames in budget, ' + S.eff_fps.toFixed(1) + ' fps, warm-up excluded';
    $('s6h2').textContent = 'Same answer on ' + S.agree + ' of ' + n + ' frames, and ' +
      (S.within_budget === S.npu_n ? 'every timed frame' : S.within_budget + ' of ' + S.npu_n + ' timed frames') + ' inside ' + bud.toFixed(1) + ' ms';
  }
  $('c6').innerHTML = barsSVG(d);
  /* scene 12 */
  $('r12a').textContent = S.agree + '/' + n;
  $('r12c').textContent = f6(S.cos_min);
  $('r12r').textContent = wall ? 'not timed' : f2(S.npu_mean_ms) + ' ms';
  $('r12rsub').textContent = wall ? 'runtime timer unavailable this run' : 'mean NPU time per frame, budget ' + bud.toFixed(1) + ' ms';
  if (scenes[idx]) { setSteps(scenes[idx], step); enter(scenes[idx]); }
  document.dispatchEvent(new CustomEvent('deck:run', {detail: d}));
}

/* ---------- scene hooks ---------- */
const HOOK = {
  s1: {enter() { const s = $('s1'); s.classList.remove('go'); void s.offsetWidth; s.classList.add('go'); }},
  s5: {enter() { stopPlay(); show(0); if (!RM) togglePlay(); }, leave: stopPlay},
  s6: {
    enter() {
      const S = D.summary, n = S.n;
      countUp($('v6a'), S.agree, v => Math.round(v) + '/' + n);
      countUp($('v6c'), S.cos_min, v => v.toFixed(6));
      if (D.latency.method !== 'wall') countUp($('v6r'), S.npu_mean_ms, v => v.toFixed(2) + ' ms');
    },
    step(k) {
      const c = $('c6'); if (!c) return;
      if (k >= 1) { c.classList.add('pre'); void c.offsetWidth; requestAnimationFrame(() => c.classList.remove('pre')); }
      else c.classList.add('pre');
    }
  }
};
$('w5track').addEventListener('click', e => {
  if (!D) return; const r = e.currentTarget.getBoundingClientRect(), s = r.width / 1680;
  const k = Math.floor((e.clientX - r.left - D.tx0 * s) / (D.tfw * s)); if (k >= 0 && k < D.frames.length) { stopPlay(); show(k); }
});

applyRun(JSON.parse($('ddata').textContent));
const h = location.hash.slice(1), j0 = scenes.findIndex(s => s.id === h);
go(j0 >= 0 ? j0 : 0, 0);
"""


def deck_data(R, thumbs, rebuilt_from=None):
    """The compact run JSON the deck draws from (and the shape a server passes to applyRun)."""
    run, S, lat, F = R["run"], R["summary"], R["latency"], R["frames"]
    keep = ("timestamp", "mode", "device_line", "route", "asset", "qairt", "clip_name", "fps", "host_os", "host_cpu", "frame_pick")
    skeys = ("n", "agree", "cos_min", "cos_mean", "npu_n", "npu_mean_ms", "npu_median_ms", "npu_p95_ms", "eff_fps", "budget_ms",
             "within_budget", "host_changes", "phone_changes", "host_mean_ms", "model_bytes", "overhead", "total_wall_ms")
    r3 = lambda xs: [round(float(v), 3) for v in xs]  # noqa: E731  evidence maps are display-only
    return {
        "run": {k: run.get(k) for k in keep},
        "summary": {k: S.get(k) for k in skeys},
        "latency": {k: lat.get(k) for k in ("method", "label", "source", "note", "warmup_ms")},
        "adb": [{"what": c.get("what"), "ms": c.get("ms")} for c in R.get("adb_commands", [])],
        "rebuilt_from": str(rebuilt_from) if rebuilt_from else R.get("rebuilt_from"),
        "frames": [{"i": f["i"], "p": f["phone_label"], "h": f["host_label"], "m": f["match"], "c": f["cosine"],
                    "ms": f["npu_ms"], "w": f["warmup"], "t3p": f.get("phone_top3", []), "t3h": f.get("host_top3", []),
                    "mp": r3(f.get("phone_cam", [0] * 196)), "mh": r3(f.get("host_cam", [0] * 196)), "img": _uri(jb)}
                   for f, jb in zip(F, thumbs)],
    }


def _shell(sid, title, notes, body):
    return (f"<section class='scene' id='{sid}' data-title='{_e(title)}' data-notes='{_e(notes)}'>"
            f"<div class='drybar'>DRY RUN: simulated phone. No device was used; phone output = laptop output + tiny noise, "
            f"NPU times from the saved 14 Nov profile.</div>{body}</section>")


def _placeholder(h2, what):
    return f"<h2>{h2}</h2><p class='coming'>Coming in the next build: {what}</p>"


def _scenes():
    rp = REPORT
    budget_svg = ("<svg class='budget' viewBox='0 0 1240 60' width='1240' height='60' aria-hidden='true'>"
                  "<line class='draw' x1='0' y1='40' x2='1240' y2='40' stroke='#C9A227' stroke-width='4' stroke-dasharray='1240'/>"
                  "<text x='1240' y='26' font-size='28' font-weight='600' text-anchor='end' fill='#C9A227'>"
                  "<tspan data-v='budget'></tspan> ms: one frame at <tspan data-v='fps'></tspan> fps</text></svg>")
    phone_svg = ("<svg class='phone' viewBox='0 0 330 690' aria-hidden='true'>"
                 "<rect x='3' y='3' width='324' height='684' rx='44' fill='#24365E' stroke='#D9731A' stroke-width='6'/>"
                 "<rect x='130' y='26' width='70' height='10' rx='5' fill='#1B2A4A'/>"
                 "<clipPath id='scr'><rect x='25' y='205' width='280' height='280' rx='6'/></clipPath>"
                 "<image id='s1img' x='25' y='205' width='280' height='280' clip-path='url(#scr)' preserveAspectRatio='xMidYMid slice'/>"
                 "</svg>")
    body = {
        "s1": f"""{phone_svg}
<h1>Vision-RWKV<br>on a phone NPU</h1>
<p class='sub'>A vision model compiled for the Hexagon NPU of a OnePlus 15R, checked frame by frame against the full-precision model on a laptop.</p>
{budget_svg}
<div class='chan'><div><i style='background:var(--lap)'></i>Blue is the laptop: the full-precision FP32 reference</div>
<div><i style='background:var(--pho)'></i>Orange is the phone NPU: the model under test</div></div>
<div class='cred'><b>Lakshit Tanwar and Aditya Pradhan</b><br>Instructor: Prof. Ritesh Vyas<br>MLEE (EEE G513), BITS Pilani</div>
<div class='dev'><span class='badge' data-v='badge'></span><br>OnePlus 15R, <span data-v='device'></span>, Hexagon v81 NPU</div>""",
        "s2": _placeholder("A linear-cost vision model, and three targets for the phone",
                           "O(N) vs O(N²) as N grows; why NPUs want integers; the three targets (cosine ≥ 0.98, about 75% smaller, ≤ 25 ms)."),
        "s3": _placeholder("From pixels to a label in six steps", "the six-stage pipeline animated on frame 0 of this run."),
        "sP": _placeholder("Pick a video to run on the phone now", "clip tiles; a live run takes about 16 to 20 s from this laptop."),
        "s4": _placeholder("One run, call by call over USB", "the adb sequence of this run with the time of each call."),
        "s5": """<h2 id='w5h2'></h2>
<div class='cols'>
<div class='chan lapcol'><h3>Laptop, FP32 reference</h3><div id='w5lh' class='lab'></div><div id='w5t3h' class='t3'></div>
<div id='w5mh' class='hm'>""" + "<i></i>" * 196 + """</div><div class='hmcap'>where its label comes from, per patch</div></div>
<div class='mid5'><div class='screen'><img id='w5img' alt='current frame'><div id='w5wtag' class='wtag'>warm-up, excluded from stats</div></div>
<div class='row'><span id='w5match' class='pill ok'></span><span id='w5fr' class='sm'></span></div>
<div class='row'><span class='sm'>cosine, this frame</span><b id='w5cos'></b></div>
<div class='row'><span id='w5mslab' class='sm'></span><b id='w5ms'></b></div>
<div class='gauge'><div id='w5fill' class='fill'></div><div id='w5lim' class='lim'></div></div>
<div class='gcap'><span>0 ms</span><span style='color:var(--gold)'><span data-v='budget'></span> ms budget</span><span id='w5gmax'></span></div></div>
<div class='chan phocol'><h3>Phone NPU</h3><div id='w5lp' class='lab'></div><div id='w5t3p' class='t3'></div>
<div id='w5mp' class='hm'>""" + "<i></i>" * 196 + """</div><div class='hmcap'>same split of the class score, from the NPU output</div></div>
</div>
<div id='w5track' class='track'></div>""",
        "s6": """<h2 id='s6h2'></h2>
<div class='kpis'>
<div class='kpi'><div class='q'>Same answer?</div><span id='k6a' class='pill'></span><div id='v6a' class='big'></div><div id='s6asub' class='sub'></div></div>
<div class='kpi'><div class='q'>Same features?</div><span id='k6c' class='pill'></span><div id='v6c' class='big'></div><div id='s6csub' class='sub'></div></div>
<div class='kpi'><div class='q'>Real-time?</div><span id='k6r' class='pill'></span><div id='rt6'><div id='v6r' class='big'></div></div>
<div id='warn6' class='warn' style='display:none'></div><div id='s6rsub' class='sub'></div></div>
</div>
<div id='c6' class='chart pre' data-step='1'></div>""",
        "s7": _placeholder("Precision decided accuracy: INT8 collapses the scan, INT16 activations fix it",
                           f"the WKV recurrence and the error band; report numbers: naive INT8 cosine {rp['int8_cos_cumsum']}, "
                           f"mixed INT16/INT8 {rp['mixed_cos']}."),
        "s8": _placeholder(f"Fewer ops, one dispatch: {rp['lat_unrolled']} to {rp['lat_cumsum_snpe']} to {rp['lat_qnn']} ms",
                           "the op-count bar and the dispatch train, against the 25 ms target and the 33.3 ms budget (report numbers)."),
        "s9": _placeholder("Two profiles: one for speed, one for memory",
                           f"the gates table and the Pareto plot; speed: QNN {rp['lat_qnn']} ms; memory: {rp['mixed_mb']} MB."),
        "s10": _placeholder("What these numbers do not say",
                            f"laptop faster on this small model; Real-ESRGAN x4 {rp['esrgan_npu']} on the NPU vs {rp['esrgan_cpu']} on the laptop; no power measured."),
        "s11": _placeholder("Semester 2: under 25 ms, then a physics head on these features",
                            "Q-shift fusion, a fused WKV op, newer QAIRT 16-bit, the trajectory head."),
        "s12": f"""<h2>Thank you</h2>
<div class='rec'>
<div><div id='r12a' class='mid'></div><div class='sub'>frames with the same answer, this run</div></div>
<div><div id='r12c' class='mid'></div><div class='sub'>worst-frame feature cosine, this run</div></div>
<div><div id='r12r' class='mid'></div><div id='r12rsub' class='sub'></div></div>
</div>
<p class='rep'>From the report: {rp['lat_unrolled']} to {rp['lat_cumsum_snpe']} to {rp['lat_qnn']} ms per frame; naive INT8 cosine {rp['int8_cos_cumsum']},
mixed INT16/INT8 {rp['mixed_cos']} at {rp['mixed_mb']} MB vs {rp['fp32_mb']} MB.</p>
<div class='repo'>Code: github.com/MagnumSolis/rwkv-edge. Questions welcome.</div>""",
        "sA1": _placeholder("All measurements from this run", "every number of this run, with adb overhead kept apart from NPU time."),
        "sA2": _placeholder("How every number was made", "timing method, warm-up rule, cosine, preprocessing, sources."),
        "sA3": _placeholder("Every frame of this run", "the filmstrip, with labels, cosine and time per frame."),
    }
    return "".join(_shell(sid, title, notes, body[sid]) for sid, title, notes in SCENES)


def render_deck(R, thumbs, rebuilt_from=None):
    data = deck_data(R, thumbs, rebuilt_from)
    js_data = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    dry = R["run"]["mode"] == "dry"
    page = (f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
            f"<title>Vision-RWKV on a phone NPU</title><style>{CSS}</style></head>"
            f"<body class='{'dry' if dry else ''}'><div id='stage'>{_scenes()}</div>"
            f"<div id='presenter'></div><div id='blank'></div>"
            f"<script type='application/json' id='ddata'>{js_data}</script><script>{JS}</script></body></html>\n")
    size = len(page.encode())
    if size >= MAX_PAGE_BYTES:
        raise ValueError(f"deck is {size:,} B, limit {MAX_PAGE_BYTES:,} B")
    return page
