"""Scene-based presentation deck for the video demo: one offline HTML file that IS the talk.

render_deck(R, thumbs, rebuilt_from=None, clips=None) -> str
  R      = the results dict video_demo.py writes as results.json (schema: VIDEO_DEMO_DESIGN.md B5)
  thumbs = list of JPEG bytes, one per frame
  clips  = the demo clips manifest (clips.json) for the credits in appendix A2; default: read
           /mnt/c/rwkv-demo-clips/clips.json if it exists. Not run-specific.

Design rules (VIDEO_DEMO_DESIGN.md Part B and the P1/P2 briefs):
- A fixed 1920x1080 stage, scaled to the window with a CSS transform (letterboxed), so the layout
  never reflows on an unknown projector. Scenes 5 and 6 are flex columns and big numbers are fitted
  to their box (fit()), so a wider fallback font pushes content down instead of overlapping it.
- Blue = laptop FP32 reference, orange = phone NPU, on every scene. Gold = the 33.3 ms budget line.
- Everything run-specific lives in <script type=application/json id=ddata> and is drawn by ONE JS
  function, applyRun(data). deck_server.py calls applyRun(newRun) without a reload. The only
  run-specific thing outside ddata is the body class 'dry' (a no-JS / print fallback that applyRun
  overrides).
- Times are shown in Asia/Kolkata. A run's timestamp is read with its results.json 'tz' offset
  (runs without one are taken as +0530).
- Served by deck_server.py (http): scene P lists the clips and starts live runs, following the
  server's stage events. Opened as a file: scene P says how to start the server; the rest works.
- Report numbers come from video_page.REPORT, always labelled as report numbers.
- Keys: right / space / PageDown next step or scene; left / PageUp back; Home first; 1-9 jump (1 then 0 or
  1 within 0.7 s: scenes 10, 11); p presenter overlay; b blank; r replay; f full screen; L load a saved run
  (served only). Scene 5: k play / pause, ',' '.' step. Buttons and sliders inside a scene (scenes 2 and 5)
  never move the slides.
No external src / href, no CDN, no web fonts (Bahnschrift ships with Windows).
"""
import json
import re
from pathlib import Path

import deck_story as ST
from video_page import MAX_PAGE_BYTES, REPORT, _e, _uri

CLIPS_JSON = Path("/mnt/c/rwkv-demo-clips/clips.json")

# (id, short title for navigation, presenter notes). Numbering is final (P1 brief, step 4).
SCENES = [
    ("s1", "Title", "Introduce the team. Teach the colour code once: blue is the laptop running the full-precision "
     "model, orange is the phone NPU under test. The gold line is the 33.3 ms one 30 fps frame allows; it returns on every result."),
    ("s2", "Why Vision-RWKV", "Attention vs Bi-WKV, interactive illustration; three reasons."),
    ("s3", "Pipeline", "Six stages. Steps 2 to 5 run on the NPU; step 6, the classifier, runs on the laptop for both outputs."),
    ("sP", "Pick a video", "Click a clip. A live run takes about 16 to 20 s from this laptop; talk through the stages as they fill. "
     "On an error, press L or pick a saved run from the list."),
    ("s4", "Run replay", "The adb sequence of this run, one row per call, with its time. One qnn-net-run call for all frames; "
     "push and pull are the test setup, not the model."),
    ("s5", "Watch it", "k pauses, comma and full stop step one frame. Point at the two labels, the cosine, and the gauge against the "
     "gold budget line. The maps are an exact per-patch split of the class score, not attention. Frame 0 is the warm-up."),
    ("s6", "Verdict", "Three numbers first, then press right for the per-frame bars. Frame 0 is the warm-up and is excluded. "
     "If the runtime timer was unavailable, say so: wall-clock time includes model load and output writes, so it is not graded."),
    ("s7", "Precision", "WKV recurrence; why INT8 collapses; INT16 activations + INT8 weights. Report numbers."),
    ("s8", "Latency: dispatch, not compute", "Quantized still slow; dispatch-bound; one QNN binary; the journey. Report numbers."),
    ("s9", "Results", "Gates and the two profiles in one table, this run's three numbers, top-1."),
    ("s10", "Impact", "Possibilities, not results: private, offline, real-time, small; possible uses."),
    ("s11", "Thank you and next semester", "Thank you; the trajectory head; Q-shift fusion; questions."),
    ("sA1", "All measurements", "Every number of this run, for questions."),
    ("sA2", "Method", "How each number was made, with sources, and the video credits. Examiners ask how it was timed."),
    ("sA3", "Filmstrip", "Every frame of this run."),
]

CSS = r"""
:root{--navy:#1B2A4A;--deep:#24365E;--lap:#2E75B6;--pho:#D9731A;--gold:#C9A227;--ok:#1A7F37;--near:#D9731A;--bad:#C93C3C;
--ink:#FFFFFF;--steel:#C9D3E3;--rule:#3A4E78;--r:6px;--lapt:#6FA8DC;--phot:#F0A060}
html,body{margin:0;height:100%;background:#0E1626;overflow:hidden}
#stage{position:absolute;left:0;top:0;width:1920px;height:1080px;transform-origin:0 0;background:var(--navy);color:var(--ink);
font-family:Bahnschrift,"DIN Alternate","Segoe UI",system-ui,sans-serif;font-size:28px;line-height:1.35;
font-variant-numeric:tabular-nums;overflow:hidden}
.scene{position:absolute;inset:0;padding:96px 120px 72px;box-sizing:border-box;display:none;overflow:hidden}
.scene.on{display:block}
h1{font-size:120px;line-height:1.0;font-weight:600;margin:0;font-stretch:75%;font-variation-settings:"wdth" 75;letter-spacing:-.5px}
h2{font-size:56px;line-height:1.12;font-weight:600;margin:0 0 44px;max-width:1500px;text-wrap:balance}
p{margin:0;text-wrap:pretty}
.sm{font-size:24px;color:var(--steel)}
.big{font-size:120px;line-height:1.05;font-weight:600;font-stretch:75%;font-variation-settings:"wdth" 75}
.mid{font-size:80px;line-height:1.05;font-weight:600;font-stretch:75%;font-variation-settings:"wdth" 75}
.fit{white-space:nowrap;overflow:hidden}
.u{font-size:.45em;margin-left:.18em;font-weight:600}
.nw{white-space:nowrap}
.hy{display:inline-block}
body.bahn .hy{transform:scaleX(.6);margin:0 -.1em}
.drybar{display:none;position:absolute;left:0;right:0;top:0;height:44px;background:var(--bad);color:#fff;font-size:24px;
line-height:44px;padding-left:120px;font-weight:600;z-index:5}
body.dry .drybar{display:block}
[data-step]{opacity:0;transition:opacity .4s ease-out}
[data-step].shown{opacity:1}
.pill{display:inline-block;border-radius:var(--r);padding:2px 14px;font-size:24px;font-weight:600;color:#fff;background:var(--rule)}
.pill.ok{background:var(--ok)}.pill.near{background:var(--near)}.pill.bad{background:var(--bad)}
button{font:inherit;color:inherit}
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
/* scene P */
#sP .lead{font-size:30px;color:var(--steel);margin:-24px 0 28px;max-width:1500px}
#sP .tiles{display:grid;grid-template-columns:repeat(4,1fr);gap:24px}
.tile{display:block;text-align:left;background:var(--deep);border:2px solid transparent;border-radius:var(--r);padding:0 0 12px;cursor:pointer;overflow:hidden}
.tile:hover,.tile:focus-visible{border-color:var(--gold);outline:none}
.tile img{display:block;width:100%;height:212px;object-fit:cover;background:var(--navy)}
.tile .tt{display:block;font-size:30px;font-weight:600;padding:10px 16px 0;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.tile .cr{display:-webkit-box;-webkit-box-orient:vertical;-webkit-line-clamp:2;font-size:20px;line-height:1.3;min-height:2.6em;color:var(--steel);padding:2px 16px 0;overflow:hidden}
.tile.up{display:flex;flex-direction:column;justify-content:center;align-items:flex-start;border:2px dashed var(--rule);background:none;min-height:300px;box-sizing:border-box}
.tile.up input{position:absolute;opacity:0;width:1px;height:1px}
.tile.up .plus{font-size:80px;line-height:1;padding:0 16px;color:var(--steel)}
#sP .note{font-size:30px;color:var(--steel);border-left:6px solid var(--rule);padding-left:24px;max-width:1200px}
#pRun{display:none;grid-template-columns:640px 1fr;gap:60px}
#sP.running #pRun,#sP.done #pRun{display:grid}
#sP.running #pPick,#sP.done #pPick,#sP.error #pPick{display:none}
#pRun .poster{width:640px;height:360px;object-fit:cover;border-radius:var(--r);background:var(--deep);display:block}
#pRun .who{font-size:30px;font-weight:600;margin-top:14px}
#pRun .el{font-size:120px;line-height:1;font-weight:600;font-stretch:75%;font-variation-settings:"wdth" 75}
#pRun .msg{font-size:30px;color:var(--steel);margin:8px 0 26px;min-height:40px}
.st{display:grid;grid-template-columns:52px 1fr 130px;align-items:baseline;font-size:30px;padding:8px 0;border-bottom:1px solid var(--rule);color:var(--steel)}
.st .n{font-size:24px}
.st b{font-weight:600;text-align:right}
.st.on{color:#fff}.st.on b{color:var(--gold)}
.st.ok{color:#fff}
.st.lap.ok .n,.st.lap.on .n{color:var(--lapt)}.st.pho.ok .n,.st.pho.on .n{color:var(--phot)}
#pBar{position:relative;height:22px;margin-top:44px;background:var(--deep);border-radius:3px;overflow:hidden;display:none}
#sP.running #pBar,#sP.done #pBar{display:block}
#pBar i{position:absolute;top:0;bottom:0}
#pBar i.lap{background:var(--lap)}#pBar i.pho{background:var(--pho)}#pBar i.res{background:var(--steel)}
#pErr{display:none}
#sP.error #pErr{display:grid;grid-template-columns:1fr 620px;gap:60px}
#pErr .why{font-size:40px;font-weight:600;margin-bottom:16px}
#pErr pre{margin:0;font:22px/1.35 Bahnschrift,"Segoe UI",system-ui,sans-serif;white-space:pre-wrap;word-break:break-all;color:var(--steel);
background:var(--deep);border-radius:var(--r);padding:18px 22px;max-height:600px;overflow:hidden}
.again{margin-top:20px;background:none;border:2px solid var(--steel);border-radius:var(--r);padding:6px 20px;font-size:28px;cursor:pointer}
.runs h3{font-size:30px;font-weight:600;margin:0 0 10px}
.runs button{display:grid;grid-template-columns:1fr auto;gap:4px 16px;width:100%;text-align:left;background:var(--deep);border:2px solid transparent;
border-radius:var(--r);padding:10px 16px;margin-bottom:10px;cursor:pointer;font-size:24px}
.runs button:hover,.runs button:focus-visible{border-color:var(--gold);outline:none}
.runs button span{color:var(--steel)}
#runsov{display:none;position:absolute;right:120px;top:96px;width:680px;max-height:880px;overflow:hidden;background:var(--navy);
border:2px solid var(--gold);border-radius:var(--r);padding:24px;z-index:8}
#runsov.on{display:block}
/* scene 4 */
#s4 .wrap4{display:grid;grid-template-columns:1080px 1fr;gap:80px}
#s4 .term{background:var(--deep);border-radius:var(--r);padding:22px 30px;min-height:560px;box-sizing:border-box}
.tl{display:grid;grid-template-columns:56px 1fr 150px;font-size:28px;line-height:1.55;color:var(--steel);opacity:0}
.tl.in{opacity:1}
.tl .n{font-size:24px;color:#8C9BB8}
.tl .ms{text-align:right;color:#fff}
.tl.key .w,.tl.key .ms{color:var(--phot);font-weight:600}
.tot{margin-bottom:26px}
.tot .k{font-size:28px;color:var(--steel)}
.tot .k2{font-size:24px;color:var(--steel)}
/* scene 5 */
#s5{padding-top:76px}
#s5.on{display:flex;flex-direction:column}
#s5 h2{margin-bottom:22px}
#s5 .pl{flex:1 1 auto;min-height:0;display:grid;grid-template-columns:560px 1fr;gap:48px}
#s5 .pleft,#s5 .pright{min-width:0;overflow:hidden}
#w5screen{position:relative;width:560px;height:560px;border-radius:var(--r);overflow:hidden;background:#000}
#w5screen .sq{position:relative;width:100%;height:100%}
#w5screen img{width:100%;height:100%;display:block}
#w5screen:fullscreen .sq{width:100vh;height:100vh;margin:0 auto}
.ovl{position:absolute;inset:0;display:none;pointer-events:none}
.ovl.on{display:grid}
.hmo{grid-template-columns:repeat(14,1fr);opacity:.62}
.gridl{background-image:linear-gradient(rgba(255,255,255,.6) 1px,transparent 1px),linear-gradient(90deg,rgba(255,255,255,.6) 1px,transparent 1px);
background-size:calc(100%/14) calc(100%/14)}
.ovl.gridl.on{display:block}
#s5 .fcount,#s5 .wtag{position:absolute;top:12px;font-size:24px;background:rgba(27,42,74,.88);padding:2px 12px;border-radius:var(--r)}
#s5 .fcount{left:12px}#s5 .wtag{right:12px;display:none}
#s5 .tog{display:flex;gap:12px;margin-top:14px}
#s5 .tog .btn{font-size:22px;padding:7px 12px;flex:1 1 0}
#s5 .ctl{display:grid;grid-template-columns:130px 1fr 58px;gap:18px;align-items:center;margin-top:14px}
#s5 .ctl .play{border-color:var(--gold);color:#fff;font-weight:600}
#s5 .ctl .btn{padding:7px 0;text-align:center}
#s5 .ctl svg{display:block;margin:0 auto}
#s5 .cards{display:grid;grid-template-columns:1fr 1fr;gap:20px}
#s5 .card{background:var(--deep);border-radius:var(--r);padding:12px 20px 14px;border-top:6px solid;min-width:0}
#s5 .lapc{border-top-color:var(--lap)}#s5 .phoc{border-top-color:var(--pho)}
#s5 .who{font-size:23px;color:var(--steel)}
#s5 .lapc .who{color:var(--lapt)}#s5 .phoc .who{color:var(--phot)}
#s5 .lab{font-size:48px;line-height:1.1;font-weight:600;font-stretch:75%;font-variation-settings:"wdth" 75;margin-bottom:4px}
.t3 div{display:grid;grid-template-columns:1fr 100px;font-size:23px;margin-top:4px;color:var(--steel)}
.t3 div span:first-child{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.t3 .tr{grid-column:1/3;height:7px;background:var(--navy);border-radius:2px;margin-top:2px}
.t3 .tr b{display:block;height:100%;border-radius:2px}
.lapc .t3 .tr b{background:var(--lap)}.phoc .t3 .tr b{background:var(--pho)}
#w5match{display:flex;align-items:center;gap:14px;margin-top:14px;font-size:28px;font-weight:600;padding:8px 18px;border-radius:var(--r);
background:rgba(26,127,55,.28);border-left:8px solid var(--ok)}
#w5match.no{background:rgba(201,60,60,.3);border-left-color:var(--bad)}
#s5 .stats{display:grid;grid-template-columns:1fr 1fr;gap:40px;margin-top:12px}
#s5 .stats>div{display:flex;justify-content:space-between;align-items:baseline;border-bottom:1px solid var(--rule);padding-bottom:4px}
#s5 .stats .k{font-size:24px;color:var(--steel)}
#s5 .stats .v{font-size:40px;line-height:1.1;font-weight:600;font-stretch:75%;font-variation-settings:"wdth" 75;white-space:nowrap}
#s5 .gauge{position:relative;height:14px;background:var(--deep);border-radius:3px;margin-top:16px}
#s5 .gauge .fill{position:absolute;left:0;top:0;bottom:0;background:var(--pho);border-radius:3px}
#s5 .gauge .lim{position:absolute;top:-8px;bottom:-8px;width:4px;background:var(--gold)}
#s5 .gcap{display:flex;justify-content:space-between;font-size:22px;color:var(--steel);margin-top:6px;white-space:nowrap}
#s5 .maps{display:grid;grid-template-columns:224px 224px 1fr;gap:22px;margin-top:12px;align-items:start}
#s5 .maps .cap{font-size:21px;margin-bottom:4px;white-space:nowrap}
#s5 .lapm .cap{color:var(--lapt)}#s5 .phom .cap{color:var(--phot)}
.hm{display:grid;grid-template-columns:repeat(14,1fr);grid-auto-rows:1fr;width:224px;height:224px;border:4px solid;border-radius:var(--r);overflow:hidden;box-sizing:border-box}
.lapm .hm{border-color:var(--lap)}.phom .hm{border-color:var(--pho)}
#s5 .mexp{padding-top:30px}
#s5 .scale{display:grid;grid-template-columns:auto 1fr;gap:6px 12px;align-items:center;font-size:21px;color:var(--steel)}
#s5 .scale i{display:block;height:12px;border-radius:6px;background:linear-gradient(90deg,#0D1B3E,#2E75B6,#3FB8A0,#F2D24B);border:1px solid var(--rule)}
#s5 .scale .hi{grid-column:2;text-align:right}
#s5 .mexp p{font-size:24px;line-height:1.3;color:#fff;margin-top:14px}
#s5 .track{flex:none;height:96px;margin-top:14px;cursor:pointer}
body.wall #s5 .gauge .fill{background:var(--steel)}
/* scene 6 */
#s6.on{display:flex;flex-direction:column}
#s6 h2{margin-bottom:36px}
#s6 .kpis{flex:none;display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:60px}
#s6 .q{font-size:30px;color:var(--steel);margin-bottom:10px}
#s6 .kpi .big{margin:14px 0 8px}
#s6 .kpi .sub{font-size:28px;line-height:1.3;color:var(--steel);max-width:480px}
#s6 .kpi .warn{font-size:30px;line-height:1.2;color:var(--phot);margin:16px 0 10px;font-weight:600;max-width:480px}
#s6 .chart{flex:1 1 auto;min-height:220px;margin-top:28px}
#s6 .chart svg{display:block;width:100%;height:100%}
#s6 .bar{transform-box:fill-box;transform-origin:50% 100%;transition:transform .3s ease-out}
#s6 .chart.pre .bar{transform:scaleY(0)}
/* appendix A2 */
#sA2 .two{display:grid;grid-template-columns:1fr 720px;gap:70px}
#sA2 ul{margin:0;padding:0 0 0 26px}
#sA2 .m li{font-size:28px;line-height:1.35;margin-bottom:14px}
#sA2 .m b{font-weight:600}
#sA2 .cr h3{font-size:30px;font-weight:600;margin:0 0 10px}
#sA2 .cr li{font-size:22px;line-height:1.35;color:var(--steel);margin-bottom:10px}
#sA2 .cr li.cur{color:#fff}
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
 #s5.scene,#s6.scene{display:flex!important;flex-direction:column}
 [data-step]{opacity:1!important}
 .tl{opacity:1!important}
 #s6 .chart.pre .bar{transform:none!important}
 #presenter,#blank,#runsov{display:none!important}
 *{animation:none!important;transition:none!important}
}
"""

JS = r"""
const $ = id => document.getElementById(id);
const RM = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
const SERVED = location.protocol === 'http:' || location.protocol === 'https:';
const stage = $('stage');
const scenes = Array.from(document.querySelectorAll('.scene'));
let idx = 0, step = 0, D = null, cur = 0, timer = null, t0 = Date.now();
const esc = s => String(s).replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
const f2 = v => (v == null ? 'n/a' : (+v).toFixed(2)), f6 = v => (v == null ? 'n/a' : (+v).toFixed(6));
const fms = v => (v == null ? 'n/a' : Math.round(v).toLocaleString('en-US'));
const U = (v, u) => v + '<span class="u">' + u + '</span>';

/* ---------- stage fit, font check ---------- */
function fit() {
  const s = Math.min(innerWidth / 1920, innerHeight / 1080);
  stage.style.transform = 'translate(' + (innerWidth - 1920 * s) / 2 + 'px,' + (innerHeight - 1080 * s) / 2 + 'px) scale(' + s + ')';
}
addEventListener('resize', fit); fit();
function hasFont(name) {
  const c = document.createElement('canvas').getContext('2d'), t = 'Vision-RWKV 0123456789 mmmwwwiii';
  c.font = '72px monospace'; const a = c.measureText(t).width;
  c.font = '72px "' + name + '", monospace'; return c.measureText(t).width !== a;
}
window.DECK_FONT_OK = hasFont('Bahnschrift');
document.body.classList.toggle('bahn', window.DECK_FONT_OK);
/* shrink nowrap text (.fit) until it fits its box: a wider fallback font must never overlap */
function fitEl(el) {
  el.style.fontSize = '';
  if (!el.clientWidth) return;
  let s = parseFloat(getComputedStyle(el).fontSize); const min = s * 0.45;
  while (el.scrollWidth > el.clientWidth + 1 && s > min) { s *= 0.94; el.style.fontSize = s.toFixed(1) + 'px'; }
}
function fitAll(root) { root.querySelectorAll('.fit').forEach(fitEl); }
/* SVG labels with a slot (data-max, user units): squeeze any that a wider font pushes past it */
function fitSvg(root) {
  root.querySelectorAll('text[data-max]').forEach(t => {
    t.removeAttribute('textLength'); const m = +t.dataset.max;
    if (m > 0 && t.getComputedTextLength() > m) { t.setAttribute('textLength', m); t.setAttribute('lengthAdjust', 'spacingAndGlyphs'); }
  });
}
function fitSvgAll() { scenes.forEach(s => { const on = s.classList.contains('on'); s.classList.add('on'); fitSvg(s); if (!on) s.classList.remove('on'); }); }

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
  fitAll(scenes[i]);
  setSteps(scenes[i], step);
  history.replaceState(null, '', '#' + scenes[i].id);
  enter(scenes[i]);
  presenter();
}
const goId = id => go(scenes.findIndex(s => s.id === id), 0);
function enter(sc) { sc.classList.remove('go'); void sc.offsetWidth; sc.classList.add('go'); if (HOOK[sc.id] && HOOK[sc.id].enter) HOOK[sc.id].enter(); }
function next() { const sc = scenes[idx]; if (step < maxStep(sc)) { step++; setSteps(sc, step); presenter(); } else if (idx < scenes.length - 1) go(idx + 1, 0); }
function prev() { const sc = scenes[idx]; if (step > 0) { step--; setSteps(sc, step); presenter(); } else if (idx > 0) go(idx - 1, maxStep(scenes[idx - 1])); }
function planned(i) { const s = scenes.slice(0, i + 1).reduce((a, x) => a + (+x.dataset.secs || 0), 0); return Math.floor(s / 60) + ':' + String(s % 60).padStart(2, '0'); }
function presenter() {
  const p = $('presenter'); if (!p.classList.contains('on')) return;
  const sc = scenes[idx], nx = scenes[idx + 1], e = Math.floor((Date.now() - t0) / 1000);
  p.innerHTML = '<div class="t">' + (idx + 1) + ' / ' + scenes.length + '  ' + esc(sc.dataset.title) + '</div>' +
    '<div>' + esc(sc.dataset.notes).replace(/\n/g, '<br>') + '</div>' +
    '<div class="k">target ' + sc.dataset.secs + ' s; planned by the end of this scene ' + planned(idx) + '</div>' +
    '<div class="k">elapsed ' + Math.floor(e / 60) + ':' + String(e % 60).padStart(2, '0') +
    (maxStep(sc) ? ', step ' + step + ' of ' + maxStep(sc) : '') + '<br>next: ' + (nx ? esc(nx.dataset.title) : 'end') +
    '<br>keys: right/space next, left back, 1-9 jump (1 0, 1 1 for 10, 11), b blank, r replay, f full screen, L saved runs' + (sc.id === 's5' ? ', k play, , . step' : '') +
    (window.DECK_FONT_OK ? '' : '<br><b>Bahnschrift not found: layout uses a fallback font</b>') + '</div>';
}
setInterval(presenter, 1000);
let digit = '', digitT = 0;
document.addEventListener('keydown', e => {
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  const k = e.key, tg = e.target.tagName, inW = scenes[idx].id === 's5';
  if ((tg === 'BUTTON' || tg === 'INPUT' || tg === 'LABEL') && (k === ' ' || k === 'Enter')) return;  /* let the control act */
  if (k === 'ArrowRight' || k === 'PageDown' || k === ' ') { e.preventDefault(); next(); }
  else if (k === 'ArrowLeft' || k === 'PageUp') { e.preventDefault(); prev(); }
  else if (k === 'Home') go(0, 0);
  else if (k === 'End') go(scenes.length - 1, 0);
  else if (/^[0-9]$/.test(k)) {   /* 1-9 jump; a second digit within 0.7 s makes 10, 11 */
    const now = Date.now(), two = digit && now - digitT < 700 ? digit + k : '';
    let j = two ? scenes.findIndex(s => s.id === 's' + two) : -1;
    if (j < 0) j = scenes.findIndex(s => s.id === 's' + k);
    digit = two && scenes.some(s => s.id === 's' + two) ? '' : k; digitT = now;
    if (j >= 0) go(j, 0);
  }
  else if (k === 'p') { $('presenter').classList.toggle('on'); presenter(); }
  else if (k === 'b') $('blank').classList.toggle('on');
  else if (k === 'r') { setSteps(scenes[idx], step); enter(scenes[idx]); }
  else if (k === 'f') { if (!document.fullscreenElement) document.documentElement.requestFullscreen(); else document.exitFullscreen(); }
  else if (k === 'l' || k === 'L') toggleRuns();
  else if (k === 'Escape') $('runsov').classList.remove('on');
  else if (inW && k === 'k') togglePlay();
  else if (inW && k === ',') { stopPlay(); show((cur - 1 + D.frames.length) % D.frames.length); }
  else if (inW && k === '.') { stopPlay(); show((cur + 1) % D.frames.length); }
});

/* ---------- helpers ---------- */
function countUp(el, to, fmt, ms) {
  el.innerHTML = fmt(to); fitEl(el);                 /* size for the final text, then count */
  if (RM) return;
  const s = performance.now();
  (function tick(now) {
    const u = Math.min(1, (now - s) / (ms || 700)), e = 1 - Math.pow(1 - u, 3);
    el.innerHTML = fmt(to * e);
    if (u < 1) requestAnimationFrame(tick);
  })(s);
}
/* run time in Asia/Kolkata: the timestamp is local to the launcher, 'tz' gives its offset (+0530 if absent) */
const TZ = 'Asia/Kolkata';
function istParts(date) {
  const o = {};
  new Intl.DateTimeFormat('en-GB', {timeZone: TZ, year: 'numeric', month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit', hourCycle: 'h23'})
    .formatToParts(date).forEach(p => { o[p.type] = p.value; });
  return o;
}
function runDate(run) {
  const ts = run.timestamp || '', tz = run.tz || '+0530', sg = tz[0] === '-' ? -1 : 1, off = sg * (+tz.slice(1, 3) * 60 + +tz.slice(3, 5));
  return new Date(Date.UTC(+ts.slice(0, 4), +ts.slice(4, 6) - 1, +ts.slice(6, 8), +ts.slice(9, 11), +ts.slice(11, 13), +ts.slice(13, 15)) - off * 60000);
}
function badgeText(d) {
  const p = istParts(runDate(d.run)), n = istParts(new Date());
  const day = p.day + ' ' + p.month + ' ' + p.year;
  if (d.run.mode === 'dry') return 'DRY RUN, simulated phone, ' + day;
  if (p.year === n.year && p.month === n.month && p.day === n.day && !d.rebuilt_from) return 'LIVE RUN, 15R, today ' + p.hour + ':' + p.minute;
  return 'SAVED RUN, ' + day + (d.rebuilt_from ? ', rebuilt' : '');
}
function runWhen(r) { const p = istParts(runDate(r)); return p.day + ' ' + p.month + ', ' + p.hour + ':' + p.minute; }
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
/* evidence maps of the player: the old page's scale, navy to blue to teal to gold, one shared scale for both maps */
const ESTOPS = [[0, [13, 27, 62]], [0.35, [46, 117, 182]], [0.68, [63, 184, 160]], [1, [242, 210, 75]]];
function cmapE(t) {
  t = Math.max(0, Math.min(1, t));
  for (let i = 1; i < ESTOPS.length; i++) if (t <= ESTOPS[i][0]) {
    const [a, ca] = ESTOPS[i - 1], [b, cb] = ESTOPS[i], u = (t - a) / (b - a);
    return 'rgb(' + ca.map((c, j) => Math.round(c + u * (cb[j] - c))).join(',') + ')';
  }
}
function paint(id, vals, lo, hi) { const c = $(id).children; for (let i = 0; i < 196; i++) c[i].style.background = cmapE((vals[i] - lo) / (hi - lo || 1)); }
function segs(labels) { const out = []; let s = 0; for (let i = 1; i <= labels.length; i++) if (i === labels.length || labels[i] !== labels[s]) { out.push([s, i, labels[s]]); s = i; } return out; }

/* ---------- scene 5: player ---------- */
function top3(id, t3) {
  $(id).innerHTML = (t3 || []).map(([l, p]) => '<div><span>' + esc(l) + '</span><b style="text-align:right;font-weight:600">' +
    (100 * p).toFixed(1) + '%</b><span class="tr"><b style="width:' + (100 * p).toFixed(1) + '%"></b></span></div>').join('');
}
function show(k) {
  const f = D.frames[k]; cur = k;
  $('w5img').src = f.img;
  const lh = $('w5lh'), lp = $('w5lp'), ch = lh.textContent !== f.h || lp.textContent !== f.p;
  lh.textContent = f.h; lp.textContent = f.p;
  if (ch) { fitEl(lh); fitEl(lp); }
  top3('w5t3h', f.t3h); top3('w5t3p', f.t3p);
  const all = f.mh.concat(f.mp).slice().sort((a, b) => a - b);
  const lo = Math.min(0, all[0]), hi = all[Math.floor(0.98 * (all.length - 1))];
  paint('w5mh', f.mh, lo, hi); paint('w5mp', f.mp, lo, hi); paint('w5ovl', f.mp, lo, hi);
  const m = $('w5match'); m.className = f.m ? '' : 'no';
  m.innerHTML = f.m ? MARK.ok + 'Same top-1 class on phone and laptop' : MARK.no + 'Phone and laptop disagree on this frame';
  $('w5fr').textContent = 'frame ' + k + ' / ' + (D.frames.length - 1);
  $('w5cos').textContent = f6(f.c);
  $('w5ms').innerHTML = U(f2(f.ms), 'ms');
  $('w5wtag').style.display = f.w ? 'block' : 'none';
  const fill = $('w5fill'); fill.style.width = Math.min(100, 100 * f.ms / D.gmax) + '%';
  fill.style.background = D.latency.method === 'wall' || f.w ? 'var(--steel)' : (f.ms <= D.summary.budget_ms ? 'var(--pho)' : 'var(--bad)');
  $('w5scrub').value = k;
  const ph = $('w5head'); if (ph) ph.setAttribute('transform', 'translate(' + (D.tx0 + (k + 0.5) * D.tfw) + ',0)');
}
const MARK = {ok: '<svg width="30" height="30" viewBox="0 0 30 30" aria-hidden="true"><path d="M5 16 l7 7 l13 -15" fill="none" stroke="#7FD08F" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/></svg>',
              no: '<svg width="30" height="30" viewBox="0 0 30 30" aria-hidden="true"><path d="M7 7 l16 16 M23 7 l-16 16" fill="none" stroke="#E8807F" stroke-width="4" stroke-linecap="round"/></svg>'};
function togglePlay() {
  if (timer) stopPlay();
  else { timer = setInterval(() => show((cur + 1) % D.frames.length), 1000 / D.run.fps); $('w5play').textContent = 'Pause'; }
}
function stopPlay() { if (timer) { clearInterval(timer); timer = null; } $('w5play').textContent = 'Play'; }
function trackSVG(d) {
  const W = 1680, lane = 36, gap = 8, n = d.frames.length, x0 = 130, fw = (W - x0) / n;
  d.tx0 = x0; d.tfw = fw;
  const H = 2 * lane + gap + 16;
  const lanes = [['Laptop', d.frames.map(f => f.h), 'var(--lap)', 0], ['Phone', d.frames.map(f => f.p), 'var(--pho)', lane + gap]];
  let g = '<svg viewBox="0 0 ' + W + ' ' + H + '" width="' + W + '" height="' + H + '" role="img" aria-label="top-1 label per frame, laptop and phone">';
  for (const [who, labs, col, y] of lanes) {
    g += '<text x="0" y="' + (y + 27) + '" font-size="26" fill="' + (who === 'Laptop' ? '#6FA8DC' : '#F0A060') + '" font-weight="600">' + who + '</text>';
    for (const [s, e, lab] of segs(labs)) {
      const x = x0 + s * fw, w = (e - s) * fw, gp = s > 0 ? 6 : 0;
      g += '<rect x="' + (x + gp).toFixed(1) + '" y="' + y + '" width="' + Math.max(w - gp, 1).toFixed(1) + '" height="' + lane + '" rx="4" fill="' + col + '"><title>' + who + ': ' + esc(lab) + ', frames ' + s + ' to ' + (e - 1) + '</title></rect>';
      if (w > 120) g += '<text x="' + (x + gp + 12).toFixed(1) + '" y="' + (y + 26) + '" font-size="24" font-weight="600" fill="#fff">' + esc(lab) + '</text>';
    }
  }
  d.frames.forEach((f, i) => { if (!f.m) g += '<rect x="' + (x0 + i * fw).toFixed(1) + '" y="' + (2 * lane + gap + 4) + '" width="' + Math.max(fw - 1, 2).toFixed(1) + '" height="8" fill="var(--bad)"/>'; });
  g += '<g id="w5head" transform="translate(' + (x0 + fw / 2) + ',0)"><line x1="0" y1="0" x2="0" y2="' + (2 * lane + gap) + '" stroke="#fff" stroke-width="3"/>' +
    '<path d="M-9,' + (2 * lane + gap + 14) + ' L9,' + (2 * lane + gap + 14) + ' L0,' + (2 * lane + gap + 2) + ' Z" fill="#fff"/></g>';
  return g + '</svg>';
}

/* ---------- scene 6: bars ---------- */
function barsSVG(d, H) {
  H = H || 400; const W = 1680, l = 70, r = 20, t = 50, b = 44, fr = d.frames, n = fr.length, bud = d.summary.budget_ms, wall = d.latency.method === 'wall';
  const ms = fr.map(f => f.ms), hi = Math.max(Math.max(...ms), bud) * 1.2, bw = (W - l - r) / n, Y = v => t + (H - t - b) * (1 - v / hi);
  let g = '<svg viewBox="0 0 ' + W + ' ' + H + '" preserveAspectRatio="xMinYMax meet" role="img" aria-label="time per frame against the budget">';
  const stepv = hi > 60 ? 20 : 10;
  for (let v = 0; v <= hi; v += stepv) g += '<line x1="' + l + '" y1="' + Y(v).toFixed(1) + '" x2="' + (W - r) + '" y2="' + Y(v).toFixed(1) + '" stroke="#3A4E78" stroke-width="1"/><text x="' + (l - 12) + '" y="' + (Y(v) + 8).toFixed(1) + '" font-size="24" text-anchor="end" fill="#C9D3E3">' + v + '</text>';
  fr.forEach((f, i) => {
    const x = l + i * bw + 0.15 * bw, w = 0.7 * bw, y = Y(f.ms), h = H - b - y, dl = RM ? 0 : Math.round(400 * i / n);
    let fill = wall ? '#C9D3E3' : (f.ms <= bud ? 'var(--pho)' : 'var(--bad)'), extra = '';
    if (f.w) { fill = 'none'; extra = ' stroke="' + (wall ? '#C9D3E3' : 'var(--pho)') + '" stroke-width="3"'; }
    g += '<rect class="bar' + (f.w ? ' warm' : '') + '" x="' + x.toFixed(1) + '" y="' + y.toFixed(1) + '" width="' + w.toFixed(1) + '" height="' + h.toFixed(1) + '" fill="' + fill + '"' + extra + ' style="transition-delay:' + dl + 'ms"><title>frame ' + i + ': ' + f2(f.ms) + ' ms' + (f.w ? ' (warm-up, excluded)' : '') + '</title></rect>';
    if (i % 10 === 0) g += '<text x="' + (l + (i + 0.5) * bw).toFixed(1) + '" y="' + (H - b + 32) + '" font-size="24" text-anchor="middle" fill="#C9D3E3">' + i + '</text>';
  });
  g += '<line x1="' + l + '" y1="' + Y(bud).toFixed(1) + '" x2="' + (W - r) + '" y2="' + Y(bud).toFixed(1) + '" stroke="var(--gold)" stroke-width="4"/>';
  /* captions live in the strip above the plot: nothing can sit on a bar or on the KPI text */
  const w0 = fr.findIndex(f => f.w);
  const capL = (wall ? 'Wall-clock ms per frame, incl. model load and output writes; not graded'
                     : (d.latency.method === 'runtime' ? 'NPU ms per frame, runtime timer' : 'NPU ms per frame, ' + esc(d.latency.method))) +
               (w0 >= 0 && !wall ? '. Hollow bar: frame ' + w0 + ', the warm-up, excluded' : '');
  g += '<text x="0" y="26" font-size="24" fill="#C9D3E3">' + capL + '</text>';
  g += '<text x="' + (W - r) + '" y="26" font-size="26" font-weight="600" text-anchor="end" fill="var(--gold)">Gold line: ' + bud.toFixed(1) + ' ms budget at ' + d.run.fps + ' fps</text>';
  g += '<text x="' + (W - r) + '" y="' + (H - 2) + '" font-size="24" text-anchor="end" fill="#C9D3E3">frame</text>';
  return g + '</svg>';
}

/* ---------- scene 4: run replay ---------- */
const KEYROW = /^(push inputs|qnn-net-run|pull outputs)/;
function replayHTML(d) {
  return d.adb.map((c, i) => '<div class="tl' + (KEYROW.test(c.what) ? ' key' : '') + '"><span class="n">' + String(i + 1).padStart(2, '0') +
    '</span><span class="w" data-t="' + esc(c.what) + '">' + esc(c.what) + '</span><span class="ms">' + (c.ms == null ? 'dry' : fms(c.ms) + ' ms') + '</span></div>').join('');
}
let typeT = [];
function typeRows() {
  typeT.forEach(clearTimeout); typeT = [];
  const rows = Array.from(document.querySelectorAll('#r4 .tl'));
  rows.forEach((r, i) => {
    const w = r.querySelector('.w'), t = w.dataset.t;
    if (RM) { r.classList.add('in'); w.textContent = t; return; }
    r.classList.remove('in'); w.textContent = '';
    typeT.push(setTimeout(() => {
      r.classList.add('in'); const s = performance.now();
      (function tick(now) { const u = Math.min(1, (now - s) / 140); w.textContent = t.slice(0, Math.ceil(t.length * u)); if (u < 1) requestAnimationFrame(tick); })(s);
    }, i * 55));
  });
}

/* ---------- applyRun: every run-specific thing on every scene ---------- */
function applyRun(d) {
  stopPlay();
  D = d;
  const S = d.summary, n = S.n, bud = S.budget_ms, wall = d.latency.method === 'wall', dry = d.run.mode === 'dry', oh = S.overhead || {};
  document.body.classList.toggle('dry', dry);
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
  /* scene 4 */
  const nadb = d.adb.length;
  $('s4h2').textContent = dry ? 'Dry run: the ' + nadb + ' adb calls a live run sends; no device was used'
    : 'All ' + n + ' frames ran in one NPU call of ' + (oh.call_ms / 1000).toFixed(2) + ' s, model load included';
  $('r4').innerHTML = replayHTML(d);
  const npuSum = d.frames.reduce((a, f) => a + f.ms, 0);
  $('t4push').innerHTML = oh.push_ms == null ? 'not run' : U(fms(oh.push_ms + (oh.bin_push_ms || 0)), 'ms');
  $('t4call').innerHTML = oh.call_ms == null ? 'not run' : U(fms(oh.call_ms), 'ms');
  $('t4pull').innerHTML = oh.pull_ms == null ? 'not run' : U(fms(oh.pull_ms), 'ms');
  $('t4wall').innerHTML = U((S.total_wall_ms / 1000).toFixed(1), 's');
  $('t4callsub').textContent = dry ? 'no device in a dry run' : (wall ? 'load, ' + n + ' executes and output writes; per-frame timer unavailable'
    : 'load, ' + n + ' executes and output writes; the executes alone: ' + fms(npuSum) + ' ms (runtime timer)');
  $('t4pushsub').textContent = oh.binary_pushed ? 'inputs plus the model binary' : (dry ? '' : n + ' raw frames and the list, one call; model already on the phone');
  /* scene 5 */
  $('w5h2').textContent = S.agree === n ? 'Phone and laptop agree on all ' + n + ' frames' : 'Phone and laptop agree on ' + S.agree + ' of ' + n + ' frames';
  $('w5track').innerHTML = trackSVG(d);
  $('w5lim').style.left = (100 * bud / d.gmax) + '%';
  $('w5gmax').textContent = d.gmax.toFixed(0) + ' ms';
  $('w5mslab').textContent = wall ? 'wall-clock / frame' : 'NPU time, this frame';
  $('w5scrub').max = d.frames.length - 1;
  show(0);
  /* scene 6 */
  const ga = grade(S.agree === n, S.agree >= 0.9 * n), gc = grade(S.cos_min >= 0.9999, S.cos_min >= 0.98);
  $('k6a').className = 'pill ' + ga; $('k6a').textContent = GWORD[ga];
  $('k6c').className = 'pill ' + gc; $('k6c').textContent = GWORD[gc];
  $('v6a').innerHTML = S.agree + '/' + n; $('v6c').innerHTML = f6(S.cos_min);
  $('s6asub').textContent = 'frames where the phone\'s top-1 class equals the laptop\'s';
  $('s6csub').textContent = 'worst-frame cosine of the 192×14×14 feature maps; mean ' + f6(S.cos_mean);
  const kr = $('k6r'), rt = $('rt6'), warn = $('warn6');
  if (wall) {
    kr.className = 'pill near'; kr.textContent = 'not graded';
    rt.style.display = 'none'; warn.style.display = 'block';
    warn.textContent = 'runtime timer unavailable; wall-clock incl. load and writes';
    $('s6rsub').textContent = 'wall-clock ' + f2(S.npu_mean_ms) + ' ms per frame (one call / ' + n + ' frames)';
    $('s6h2').textContent = 'Same answer on ' + S.agree + ' of ' + n + ' frames; NPU time not measured by the runtime this run';
  } else {
    const gr = grade(S.within_budget === S.npu_n, S.within_budget >= 0.9 * S.npu_n);
    kr.className = 'pill ' + gr; kr.textContent = GWORD[gr];
    rt.style.display = 'block'; warn.style.display = 'none';
    $('v6r').innerHTML = U(f2(S.npu_mean_ms), 'ms');
    $('s6rsub').textContent = 'mean NPU time vs ' + bud.toFixed(1) + ' ms; ' + S.within_budget + '/' + S.npu_n + ' frames in budget, ' + S.eff_fps.toFixed(1) + ' fps, warm-up excluded';
    $('s6h2').textContent = 'Same answer on ' + S.agree + ' of ' + n + ' frames, and ' +
      (S.within_budget === S.npu_n ? 'every timed frame' : S.within_budget + ' of ' + S.npu_n + ' timed frames') + ' inside ' + bud.toFixed(1) + ' ms';
  }
  $('c6').innerHTML = barsSVG(d);
  /* appendix A2 */
  const L = d.latency;
  const base = s => String(s || 'n/a').replace(/(?:~|\/)[^\s,;()]*\/([^\/\s,;()]+)/g, '$1');
  $('m2t').innerHTML = '<b>NPU time:</b> ' + esc(L.label) + '. Source: ' + esc(base(L.source)) + (L.note ? ' (' + esc(base(L.note)) + ')' : '') + '.';
  $('m2w').innerHTML = '<b>Warm-up:</b> frame 0 (' + f2(L.warmup_ms) + ' ms) is shown but left out of the mean, p95, frame rate and budget count.';
  document.querySelectorAll('#sA2 .cr li').forEach(li => li.classList.toggle('cur', li.dataset.f === d.run.clip_name));
  applyStory(d);
  if (scenes[idx]) { fitAll(scenes[idx]); setSteps(scenes[idx], step); enter(scenes[idx]); }
  document.dispatchEvent(new CustomEvent('deck:run', {detail: d}));
}

/* ---------- scene P: pick a video, live run through deck_server.py ---------- */
const STAGES = [['decode', 'Decode the frames', 'lap'], ['laptop', 'Laptop FP32 reference', 'lap'], ['push', 'Push to the phone', 'pho'],
                ['npu', 'Phone NPU, one call', 'pho'], ['pull', 'Pull the outputs', 'pho'], ['results', 'Compare and build', 'res']];
let RUN = null, ES = null, tickT = null;
function setP(state) { const sc = $('sP'); ['running', 'done', 'error'].forEach(c => sc.classList.toggle(c, c === state)); }
async function api(path, opt) {
  const r = await fetch(path, opt); let j = null; try { j = await r.json(); } catch (e) { j = {error: 'bad reply (' + r.status + ')'}; }
  if (!r.ok) { const er = new Error(j.error || ('HTTP ' + r.status)); er.status = r.status; throw er; }
  return j;
}
async function initPick() {
  if (!SERVED) {
    $('pNote').innerHTML = 'Start deck_server.py for live runs: <b>bash 3_edge_demo/present.sh</b>. The rest of the deck works from this file.';
    $('pTiles').style.display = 'none'; return;
  }
  try {
    const j = await api('/api/clips');
    $('pNote').textContent = j.dry ? 'Rehearsal server: every run is a dry run (no phone).'
      : (j.timer === 'wall' ? 'NPU timer unavailable on this laptop: live runs will be wall-clock, shown but not graded.' : '');
    $('pTiles').innerHTML = j.clips.map(c => '<button class="tile" data-clip="' + esc(c.file) + '"><img src="/clips/' + encodeURIComponent(c.poster) +
      '" alt=""><span class="tt">' + esc(c.title || c.subject) + '</span><span class="cr">' + esc(c.credit) + '</span></button>').join('') +
      '<label class="tile up" id="pUp"><input type="file" accept="video/mp4" id="pFile"><span class="plus">+</span><span class="tt">Choose another video</span><span class="cr">an mp4 from this laptop</span></label>';
    $('pTiles').querySelectorAll('button.tile').forEach(b => b.addEventListener('click', e => {
      e.stopPropagation(); b.blur();
      const c = j.clips.find(x => x.file === b.dataset.clip);
      startRun({clip: c.file}, {subject: c.title || c.subject, poster: '/clips/' + encodeURIComponent(c.poster)});
    }));
    $('pFile').addEventListener('change', e => {
      const f = e.target.files[0]; e.target.blur(); if (!f) return;
      const fd = new FormData(); fd.append('file', f, f.name);
      startRun(fd, {subject: f.name, poster: null}); e.target.value = '';
    });
  } catch (e) { $('pNote').textContent = 'deck_server.py did not answer: ' + e.message; }
}
function stageRows() {
  $('pStages').innerHTML = STAGES.map(([k, name, ch], i) => '<div class="st ' + ch + '" id="st_' + k + '"><span class="n">' + String(i + 1).padStart(2, '0') +
    '</span><span>' + name + '</span><b id="sm_' + k + '"></b></div>').join('');
  $('pBar').innerHTML = STAGES.map(([k, , ch]) => '<i id="sb_' + k + '" class="' + ch + '" style="left:0;width:0"></i>').join('');
}
function drawStages() {
  if (!RUN) return;
  const now = RUN.ended != null ? RUN.ended : RUN.srvBase + (performance.now() - RUN.cliBase);
  $('pEl').innerHTML = U((now / 1000).toFixed(1), 's');
  const T = Math.max(20000, now * 1.08);
  STAGES.forEach(([k]) => {
    const s = RUN.st[k], row = $('st_' + k), bar = $('sb_' + k);
    row.className = row.className.replace(/ (on|ok)/g, '');
    if (!s) { $('sm_' + k).textContent = ''; bar.style.width = '0'; return; }
    const end = s.end != null ? s.end : now;
    row.className += s.end != null ? ' ok' : ' on';
    $('sm_' + k).textContent = ((end - s.start) / 1000).toFixed(1) + ' s';
    bar.style.left = (100 * s.start / T) + '%'; bar.style.width = (100 * (end - s.start) / T) + '%';
  });
}
async function startRun(body, meta) {
  if (RUN && RUN.ended == null) return;
  const isForm = body instanceof FormData;
  try {
    const j = await api('/api/run', {method: 'POST', body: isForm ? body : JSON.stringify(body),
                                     headers: isForm ? {} : {'Content-Type': 'application/json'}});
    RUN = {job: j.job, st: {}, srvBase: 0, cliBase: performance.now(), ended: null, meta: meta};
  } catch (e) {
    return showErr(e.status === 409 ? 'A run is already going. Wait for it to finish.' : 'The server refused the run: ' + e.message, []);
  }
  $('pPoster').style.visibility = meta.poster ? 'visible' : 'hidden'; if (meta.poster) $('pPoster').src = meta.poster;
  $('pWho').textContent = meta.subject; $('pMsg').textContent = 'Starting';
  stageRows(); setP('running'); drawStages();
  clearInterval(tickT); tickT = setInterval(drawStages, 100);
  if (ES) ES.close();
  ES = new EventSource('/api/stream');
  ES.onmessage = ev => onEvent(JSON.parse(ev.data));
}
const MSG = {decode: 'Reading the clip and preparing 224 × 224 inputs', laptop: 'Full-precision reference on the laptop CPU',
             push: 'Sending the frames to the phone over USB', npu: 'The NPU runs every frame in one call',
             pull: 'Bringing the features back', results: 'Comparing every frame and building the scenes'};
async function onEvent(ev) {
  if (!RUN || ev.job !== RUN.job) return;
  RUN.srvBase = ev.ms; RUN.cliBase = performance.now();
  if (ev.type === 'stage') {
    const s = RUN.st[ev.stage] || (RUN.st[ev.stage] = {start: ev.ms});
    if (ev.state === 'done') s.end = ev.ms; else $('pMsg').textContent = MSG[ev.stage] || '';
    drawStages();
  } else if (ev.type === 'done') {
    ES.close(); RUN.ended = ev.ms; clearInterval(tickT); drawStages();
    $('pMsg').textContent = 'Done in ' + (ev.ms / 1000).toFixed(1) + ' s. Loading the results.';
    setP('done');
    try {
      const d = await api('/api/run/' + encodeURIComponent(ev.run) + '/data');
      applyRun(d);
      setTimeout(() => { if (scenes[idx].id === 'sP') goId('s4'); }, RM ? 300 : 1500);
    } catch (e) { showErr('The run finished but its results could not be loaded: ' + e.message, []); }
  } else if (ev.type === 'error') {
    ES.close(); RUN.ended = ev.ms; clearInterval(tickT);
    showErr(ev.message || 'The run stopped.', ev.tail || []);
  }
}
function showErr(msg, tail) {
  $('pWhy').textContent = msg;
  $('pTail').textContent = tail.length ? tail.join('\n') : '(no log lines)';
  setP('error'); loadRunList($('pRuns'));
}
async function loadRunList(box) {
  if (!SERVED) { box.innerHTML = '<h3>Saved runs</h3><p class="sm">Start deck_server.py to load saved runs.</p>'; return; }
  try {
    const j = await api('/api/runs');
    /* one run per clip: the newest runtime-timed one if there is one (runs arrive newest first), in clip order */
    const best = {};
    j.runs.forEach(r => { const b = best[r.clip_name]; if (!b || (b.method !== 'runtime' && r.method === 'runtime')) best[r.clip_name] = r; });
    const runs = Object.values(best).sort((a, b) => a.clip_name.localeCompare(b.clip_name)).slice(0, 9);
    box.innerHTML = '<h3>Load a saved run</h3>' + (runs.length ? runs.map(r =>
      '<button data-run="' + esc(r.id) + '"><b>' + esc(r.title || r.clip_name.replace(/\.mp4$/, '').replace(/_/g, ' ')) + '</b><b>' + r.agree + '/' + r.n + '</b><span>' + runWhen(r) + ', ' +
      (r.method === 'wall' ? 'wall-clock, not timed' : f2(r.npu_mean_ms) + ' ms, runtime timer') + '</span><span>cos ' + f6(r.cos_min) + '</span></button>').join('')
      : '<p class="sm">No saved live runs.</p>');
    box.querySelectorAll('button').forEach(b => b.addEventListener('click', async e => {
      e.stopPropagation(); b.blur();
      try { applyRun(await api('/api/run/' + encodeURIComponent(b.dataset.run) + '/data')); $('runsov').classList.remove('on'); setP(''); goId('s4'); }
      catch (er) { b.querySelector('span').textContent = 'could not load: ' + er.message; }
    }));
  } catch (e) { box.innerHTML = '<h3>Saved runs</h3><p class="sm">' + esc(e.message) + '</p>'; }
}
function toggleRuns() { const o = $('runsov'); o.classList.toggle('on'); if (o.classList.contains('on')) loadRunList(o); }
$('pAgain').addEventListener('click', e => { e.stopPropagation(); e.target.blur(); RUN = null; setP(''); });

/* ---------- scene hooks ---------- */
const HOOK = {
  s4: {enter: typeRows},
  s5: {enter() { stopPlay(); if (pendingFrame != null) { show(pendingFrame); pendingFrame = null; return; } show(0); if (!RM) togglePlay(); }, leave: stopPlay},
  s6: {
    enter() {
      const S = D.summary, n = S.n;
      countUp($('v6a'), S.agree, v => Math.round(v) + '/' + n);
      countUp($('v6c'), S.cos_min, v => v.toFixed(6));
      if (D.latency.method !== 'wall') countUp($('v6r'), S.npu_mean_ms, v => U(v.toFixed(2), 'ms'));
    },
    step(k) {
      const c = $('c6'); if (!c) return;
      if (c.clientWidth && c.clientHeight) c.innerHTML = barsSVG(D, Math.max(260, Math.round(1680 * c.clientHeight / c.clientWidth)));
      if (k >= 1) { c.classList.add('pre'); void c.offsetWidth; requestAnimationFrame(() => c.classList.remove('pre')); }
      else c.classList.add('pre');
    }
  }
};
$('w5track').addEventListener('click', e => {
  e.stopPropagation();
  if (!D) return; const r = e.currentTarget.getBoundingClientRect(), s = r.width / 1680;
  const k = Math.floor((e.clientX - r.left - D.tx0 * s) / (D.tfw * s)); if (k >= 0 && k < D.frames.length) { stopPlay(); show(k); }
});
/* scene 5 controls (the old page's player): toggles, play, scrubber, full screen; none of them moves the slides */
$('w5tgrid').addEventListener('click', e => { const b = e.currentTarget; b.classList.toggle('on'); b.setAttribute('aria-pressed', b.classList.contains('on')); $('w5grid').classList.toggle('on'); b.blur(); });
$('w5tovl').addEventListener('click', e => { const b = e.currentTarget; b.classList.toggle('on'); b.setAttribute('aria-pressed', b.classList.contains('on')); $('w5ovl').classList.toggle('on'); b.blur(); });
$('w5play').addEventListener('click', e => { togglePlay(); e.currentTarget.blur(); });
$('w5scrub').addEventListener('input', e => { stopPlay(); show(+e.target.value); });
$('w5full').addEventListener('click', e => { e.currentTarget.blur(); const s = $('w5screen'); if (document.fullscreenElement) document.exitFullscreen(); else s.requestFullscreen(); });

/*STORY*/
guard($('s5'));
applyRun(JSON.parse($('ddata').textContent));
initPick();
fitSvgAll();
if (document.fonts) document.fonts.ready.then(fitSvgAll);
const h = location.hash.slice(1), j0 = scenes.findIndex(s => s.id === h);
go(j0 >= 0 ? j0 : 0, 0);
"""


def _hy(text):
    """Hyphenated words in display text: keep them on one line, and narrow Bahnschrift's long hyphen glyph
    (the character stays U+002D)."""
    return re.sub(r"(\w+)-(\w+)", r"<span class='nw'>\1<span class='hy'>-</span>\2</span>", text)


def load_clips(path=CLIPS_JSON):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def clip_credit(c):
    """Short tile credit and the full A2 credit line for one clips.json entry."""
    srcs = c.get("sources") or [c.get("source", {})]
    who = [re.sub(r"\s*\(.*?\)", "", s.get("author", "?")) for s in srcs]  # "X (Youtube account)" -> "X"
    short = "; ".join(f"{w}, {s.get('licence', '?')}" for w, s in zip(who, srcs))
    full = "; ".join(f"'{s.get('page', '').rsplit('File:', 1)[-1].replace('_', ' ')}' by {s.get('author', '?')}, "
                     f"{s.get('licence', '?')}, Wikimedia Commons" for s in srcs)
    return short, full + "."


def deck_data(R, thumbs, rebuilt_from=None):
    """The compact run JSON the deck draws from (and the shape deck_server.py passes to applyRun)."""
    run, S, lat, F = R["run"], R["summary"], R["latency"], R["frames"]
    keep = ("timestamp", "tz", "mode", "device_line", "route", "asset", "qairt", "clip_name", "fps", "host_os", "host_cpu", "frame_pick")
    skeys = ("n", "agree", "cos_min", "cos_mean", "npu_n", "npu_mean_ms", "npu_median_ms", "npu_p95_ms", "eff_fps", "budget_ms",
             "within_budget", "host_changes", "phone_changes", "host_mean_ms", "model_bytes", "overhead", "total_wall_ms")
    r3 = lambda xs: [round(float(v), 3) for v in xs]  # noqa: E731  evidence maps are display-only
    return {
        "run": {k: run.get(k) for k in keep},
        "summary": {k: S.get(k) for k in skeys},
        "latency": {k: lat.get(k) for k in ("method", "label", "source", "note", "warmup_ms")},
        "adb": [{"what": c.get("what"), "ms": c.get("ms")} for c in R.get("adb_commands", [])],
        "rebuilt_from": str(rebuilt_from) if rebuilt_from else R.get("rebuilt_from"),
        "map0": r3(F[0].get("host_map") or F[0].get("host_cam") or [0] * 196),
        "frames": [{"i": f["i"], "p": f["phone_label"], "h": f["host_label"], "m": f["match"], "c": f["cosine"],
                    "ms": f["npu_ms"], "w": f["warmup"], "t3p": f.get("phone_top3", []), "t3h": f.get("host_top3", []),
                    "mp": r3(f.get("phone_cam", [0] * 196)), "mh": r3(f.get("host_cam", [0] * 196)), "img": _uri(jb)}
                   for f, jb in zip(F, thumbs)],
    }


def _shell(sid, title, notes, body):
    notes = ST.NOTES.get(sid, notes)
    return (f"<section class='scene' id='{sid}' data-title='{_e(title)}' data-secs='{ST.SECS.get(sid, 0)}' data-notes='{_e(notes)}'>"
            f"<div class='drybar'>DRY RUN: simulated phone. No device was used; phone output = laptop output + tiny noise, "
            f"NPU times from the saved 14 Nov profile.</div>{body}</section>")



def _credits_html(clips):
    items = []
    for c in (clips or {}).get("clips", []):
        _, full = clip_credit(c)
        items.append(f"<li data-f='{_e(c['file'])}'><b>{_e(c['file'])}</b>: {_e(full)}</li>")
    items.append("<li data-f='parrot_pan_30fps.mp4'><b>parrot_pan_30fps.mp4</b>: a synthetic 60-frame pan over the Kodak test image "
                 "kodim23 (make_test_clip.py).</li>")
    if clips:
        items.append("<li>All Commons clips were trimmed, scaled to a 360 px short side, resampled to 30 fps and re-encoded without "
                     "audio; the label-change clip joins two of them.</li>")
    return "".join(items)


def _scenes(clips):
    rp = REPORT
    budget_svg = ("<svg class='budget' viewBox='0 0 1240 60' width='1240' height='60' aria-hidden='true'>"
                  "<line class='draw' x1='0' y1='40' x2='1240' y2='40' stroke='#C9A227' stroke-width='4' stroke-dasharray='1240'/>"
                  "<text x='1240' y='26' font-size='28' font-weight='600' text-anchor='end' fill='#C9A227'>"
                  "<tspan data-v='budget'></tspan> ms: one frame at <tspan data-v='fps'></tspan> fps</text></svg>")
    phone_svg = ("<svg class='phone' viewBox='0 0 330 690' aria-hidden='true'>"
                 "<rect x='3' y='3' width='324' height='684' rx='44' fill='#24365E' stroke='#D9731A' stroke-width='6'/>"
                 "<clipPath id='scr'><rect x='25' y='205' width='280' height='280' rx='6'/></clipPath>"
                 "<image id='s1img' x='25' y='205' width='280' height='280' clip-path='url(#scr)' preserveAspectRatio='xMidYMid slice'/>"
                 "</svg>")
    body = {
        "s1": f"""{phone_svg}
<h1>{_hy('Vision-RWKV')}<br>on a phone NPU</h1>
<p class='sub'>{_hy('A vision model compiled for the Hexagon NPU of a OnePlus 15R, checked frame by frame against the full-precision model on a laptop.')}</p>
{budget_svg}
<div class='chan'><div><i style='background:var(--lap)'></i><span>{_hy('Blue is the laptop: the full-precision FP32 reference')}</span></div>
<div><i style='background:var(--pho)'></i><span>Orange is the phone NPU: the model under test</span></div></div>
<div class='cred'><b>Lakshit Tanwar and Aditya Pradhan</b><br>Instructor: Prof. Ritesh Vyas<br>MLEE (EEE G513), BITS Pilani</div>
<div class='dev'><span class='badge' data-v='badge'></span><br>OnePlus 15R, <span data-v='device'></span>, Hexagon v81 NPU</div>""",
        "sP": """<h2>Pick a video to run on the phone now</h2>
<p class='lead'>Each clip runs twice: on the laptop in full precision, and on the phone NPU in one call. A live run takes about 20&nbsp;s.</p>
<div id='pPick'><div id='pTiles' class='tiles'></div><p id='pNote' class='note'></p></div>
<div id='pRun'><div><img id='pPoster' class='poster' alt=''><div id='pWho' class='who'></div></div>
<div><div id='pEl' class='el'></div><div id='pMsg' class='msg'></div><div id='pStages'></div></div></div>
<div id='pBar'></div>
<div id='pErr'><div><div id='pWhy' class='why'></div><pre id='pTail'></pre><button id='pAgain' class='again'>Back to the clips</button></div>
<div id='pRuns' class='runs'></div></div>""",
        "s4": """<h2 id='s4h2'></h2>
<div class='wrap4'><div class='term' id='r4'></div>
<div><div class='tot'><div class='k'>Push inputs</div><div id='t4push' class='mid fit'></div><div id='t4pushsub' class='k2'></div></div>
<div class='tot'><div class='k'>NPU call (qnn-net-run)</div><div id='t4call' class='mid fit' style='color:var(--phot)'></div><div id='t4callsub' class='k2'></div></div>
<div class='tot'><div class='k'>Pull outputs</div><div id='t4pull' class='mid fit'></div></div>
<div class='tot'><div class='k'>Whole run, wall clock</div><div id='t4wall' class='mid fit'></div><div class='k2'>decode, laptop pass, phone pass and page</div></div></div></div>""",
        "s5": """<h2 id='w5h2'></h2>
<div class='pl'>
<div class='pleft'><div id='w5screen'><div class='sq'><img id='w5img' alt='current frame'>
<div id='w5ovl' class='ovl hmo'>""" + "<i></i>" * 196 + """</div><div id='w5grid' class='ovl gridl'></div>
<div id='w5fr' class='fcount'></div><div id='w5wtag' class='wtag'>warm-up, excluded from stats</div></div></div>
<div class='tog'><button id='w5tgrid' class='btn' aria-pressed='false'>Show the 14×14 patches</button>
<button id='w5tovl' class='btn' aria-pressed='false'>Overlay where the label comes from</button></div>
<div class='ctl'><button id='w5play' class='btn play'>Play</button><input id='w5scrub' class='rng' type='range' min='0' max='59' value='0' aria-label='frame'>
<button id='w5full' class='btn' title='full screen' aria-label='full screen'><svg width='28' height='28' viewBox='0 0 28 28' aria-hidden='true'>
<path d='M3 10 V3 H10 M18 3 H25 V10 M25 18 V25 H18 M10 25 H3 V18' fill='none' stroke='#C9D3E3' stroke-width='3'/></svg></button></div></div>
<div class='pright'>
<div class='cards'><div class='card lapc'><div class='who'>Laptop FP32 says</div><div id='w5lh' class='lab fit'></div><div id='w5t3h' class='t3'></div></div>
<div class='card phoc'><div class='who'>Phone NPU says</div><div id='w5lp' class='lab fit'></div><div id='w5t3p' class='t3'></div></div></div>
<div id='w5match'></div>
<div class='stats'><div><span class='k'>cosine, this frame</span><b id='w5cos' class='v'></b></div>
<div><span id='w5mslab' class='k'></span><b id='w5ms' class='v'></b></div></div>
<div class='gauge'><div id='w5fill' class='fill'></div><div id='w5lim' class='lim'></div></div>
<div class='gcap'><span>0 ms</span><span style='color:var(--gold)'><span data-v='budget'></span> ms budget</span><span id='w5gmax'></span></div>
<div class='maps'><div class='lapm'><div class='cap'>Laptop FP32</div><div id='w5mh' class='hm'>""" + "<i></i>" * 196 + """</div></div>
<div class='phom'><div class='cap'>Phone NPU</div><div id='w5mp' class='hm'>""" + "<i></i>" * 196 + """</div></div>
<div class='mexp'><div class='scale'><span>none</span><i></i><span class='hi'>strong vote for the top class</span></div>
<p>Each square is one 16×16 patch's vote for the label. Same picture on both sides = the NPU reproduced full precision.</p></div></div>
</div></div>
<div id='w5track' class='track'></div>""",
        "s6": """<h2 id='s6h2'></h2>
<div class='kpis'>
<div class='kpi'><div class='q'>Same answer?</div><span id='k6a' class='pill'></span><div id='v6a' class='big fit'></div><div id='s6asub' class='sub'></div></div>
<div class='kpi'><div class='q'>Same features?</div><span id='k6c' class='pill'></span><div id='v6c' class='big fit'></div><div id='s6csub' class='sub'></div></div>
<div class='kpi'><div class='q'>Real-time?</div><span id='k6r' class='pill'></span><div id='rt6'><div id='v6r' class='big fit'></div></div>
<div id='warn6' class='warn' style='display:none'></div><div id='s6rsub' class='sub'></div></div>
</div>
<div id='c6' class='chart pre' data-step='1'></div>""",
        "sA2": f"""<h2>How every number was made</h2>
<div class='two'><ul class='m'>
<li id='m2t'></li><li id='m2w'></li>
<li><b>Cosine:</b> the phone's 192×14×14 feature map against the laptop FP32 feature map of the same frame. Top-1: average pool,
then the checkpoint's classifier head, on both.</li>
<li><b>Preprocessing:</b> short edge 256 (bicubic), centre crop 224, ImageNet mean and std: the benchmark function.</li>
<li><b>Model on the phone:</b> the same FP32 graph, compiled to a QNN context binary (runs in fp16 on the NPU).</li>
<li><b>Phone call:</b> one qnn-net-run over all frames; adb times are the laptop's clock around single adb calls. Times shown in IST.</li>
<li><b>Report reference:</b> docs/18 run B, {rp['qnn_ref_ms']} ms mean NetRun, cosine 0.999995 (OnePlus 15R, 14 Nov).</li>
</ul>
<div class='cr'><h3>Video credits</h3><ul>{_credits_html(clips)}</ul></div></div>""",
    }
    body.update(ST.bodies(_hy))
    return "".join(_shell(sid, title, notes, body[sid]) for sid, title, notes in SCENES)


def render_deck(R, thumbs, rebuilt_from=None, clips=None):
    data = deck_data(R, thumbs, rebuilt_from)
    js_data = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    dry = R["run"]["mode"] == "dry"
    clips = clips if clips is not None else load_clips()
    page = (f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
            f"<title>Vision-RWKV on a phone NPU</title><style>{CSS}{ST.CSS}</style></head>"
            f"<body class='{'dry' if dry else ''}'><div id='stage'>{_scenes(clips)}<div id='runsov' class='runs'></div></div>"
            f"<div id='presenter'></div><div id='blank'></div>"
            f"<script type='application/json' id='ddata'>{js_data}</script>"
            f"<script>const RP = {json.dumps(ST.RP)};\n{JS.replace('/*STORY*/', ST.JS)}</script></body></html>\n")
    size = len(page.encode())
    if size >= MAX_PAGE_BYTES:
        raise ValueError(f"deck is {size:,} B, limit {MAX_PAGE_BYTES:,} B")
    return page
