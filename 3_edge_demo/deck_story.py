"""Story scenes of the presentation deck (2, 3, 7, 8, 9, 10, 11, A1, A3): HTML, CSS, JS and presenter notes.

deck_page.render_deck puts these into the same single offline file. Report numbers come from RP below
(video_page.REPORT plus the VIDEO_DEMO_DESIGN.md A10 numbers it does not carry) and are always labelled
"report" on screen. Anything drawn to explain rather than measured says "illustration" on screen.
Run-specific parts (scenes 3, 10, A1, A3) are drawn by applyStory(d), which applyRun calls.
"""
import math

from video_page import REPORT

# Report numbers: docs/14 section 2 and docs/18 (VIDEO_DEMO_DESIGN.md A10). Strings, exactly as quoted there.
RP = dict(REPORT,
          int8_cos_unrolled="0.283", ops_unrolled="23,007", ops_cumsum="2,288", cumsum_speedup="8.1",
          dispatch_us="21", dispatch_ms="48", qnn_mb="26.7", qnn_cos="0.999995", qnn_speedup="2.4",
          mixed_ms="118.2", fp32_cumsum_mb="26.0", top1="33/50", same_class="50/50", mem_cut="85%",
          over="about 7%", qshift_ops="about 900", target_cos="0.98", target_size="about 75%", target_ms="25")

# Target talk time per scene (seconds) and presenter notes: what to say, then the likely question and its answer.
SECS = {"s1": 30, "s2": 50, "s3": 50, "sP": 30, "s4": 30, "s5": 50, "s6": 50, "s7": 55, "s8": 55, "s9": 45,
        "s10": 40, "s11": 30, "s12": 15, "sA1": 0, "sA2": 0, "sA3": 0}
NOTES = {
    "s1": "We put Vision-RWKV on the Hexagon NPU of a OnePlus 15R and checked it frame by frame against the laptop.\n"
          "Colours: blue is the laptop reference, orange is the phone. The gold line is 33.3 ms, one frame at 30 fps.\n"
          "Q: Is this run live? A: The badge says LIVE only for a run made today; otherwise SAVED RUN and its date.",
    "s2": "Vision-RWKV reads the patches with a linear recurrence, so its cost grows with N, not N squared.\n"
          "A phone NPU is fastest on integers, but naive post-training quantization breaks RWKV; RWKVQuant reports the same.\n"
          "Press right three times for the targets: cosine 0.98, about 75% smaller, 25 ms per frame.\n"
          "Q: Why not a Transformer? A: Attention's cost grows with the square of the patch count.",
    "s3": "Walk the six steps on frame 0 of this run. Steps 2 to 5 are the compiled model on the NPU; step 6 runs on the laptop.\n"
          "The scan sweep is an illustration; the binary does not expose its internal state.\n"
          "Q: Is the label the product? A: No, the feature map is; the label is how we check it by eye.",
    "sP": "Click a clip; a live run takes about 20 s. Talk through the stages as they fill.\n"
          "On an error, press L and load a saved run.\n"
          "Q: Is the phone really doing the work? A: Yes, one qnn-net-run call on the NPU; the next scene lists every adb call.",
    "s4": "Every adb call of this run, with its time. One qnn-net-run call for all frames.\n"
          "Push and pull are the test setup, not the model.\n"
          "Q: Why so much overhead? A: USB copies and model load; a camera app would feed the NPU directly.",
    "s5": "k pauses, comma and full stop step a frame. Point at both labels, the cosine, and the gauge against the gold line.\n"
          "The maps split the class score exactly per patch.\n"
          "Q: Is the map attention? A: No, it is an exact decomposition of average pool plus the linear head.",
    "s6": "Three numbers first, then press right for the bars. Frame 0 is the warm-up and is excluded.\n"
          "If the runtime timer was unavailable, say so: wall-clock is not graded.\n"
          "Q: Why about 29 ms here but 26.7 in the report? A: Same binary and timer, different session and frames; runs vary by 1 to 3 ms.",
    "s7": "The recurrence reuses its state at every step, so rounding error compounds along the scan. The band is an illustration.\n"
          "Press right for the measured numbers: naive INT8 collapsed; INT16 activations with INT8 weights reached 0.9968 at 7.78 MB.\n"
          "Q: Why not INT8 everywhere? A: Tiny decay factors and large exponentials cannot share 256 levels.",
    "s8": "The cumsum rewrite cut 23,007 ops to 2,288, bit-exact. On SNPE each op costs about 21 microseconds to dispatch.\n"
          "Press right: one QNN context binary removes the train. Press again: 521.0 to 64.5 to 26.7 ms, about 7% over 25.\n"
          "Q: Why not under 25 ms? A: About 900 Q-shift ops remain; fusing them is the Semester-2 step.",
    "s9": "Accuracy passed, memory beat its target, latency is a near miss.\n"
          "Two profiles: QNN fp16 for speed, mixed INT16/INT8 for memory. Press right for the plot.\n"
          "Q: Why is the small model slower? A: This QAIRT has no native 16-bit NPU path, so 16-bit activations take the slow route.",
    "s10": "The laptop CPU is faster on this small model; it is the accuracy reference, not a race.\n"
           "On the heavy Real-ESRGAN x4 model the NPU was about 4 times faster. Power was not measured.\n"
           "Q: The laptop is faster; why the NPU? A: The NPU works inside a phone's power budget, and wins on heavy models.",
    "s11": "Four steps, in order. Press right for each. Nothing here is measured yet.\n"
           "Q: Does the physics head work? A: It is not built yet; this semester validated the features it will read.",
    "s12": "Recap the three numbers of this run, thank the examiners, take questions.\n"
           "Appendix: A1 every measurement, A2 method and credits, A3 every frame.\n"
           "Q: What is the single next step? A: Fuse the Q-shift ops to get under 25 ms (scene 11).",
    "sA1": "For questions: every number of the run on screen, adb overhead kept apart from NPU time.\n"
           "Q: How did you time it? A: The runtime's own per-execute timer; wall-clock is shown separately and never mixed.",
    "sA2": "For questions about method and credits.\n"
           "Q: Why is frame 0 slower? A: It is the warm-up, the first execute after the model loads; it is excluded.",
    "sA3": "Every frame of the run; click one to open it in the player.\n"
           "Q: Did any frame disagree? A: Disagreements would show in red here and on the player timeline.",
}

CSS = r"""
.rlab{font-size:22px;color:var(--steel)}
.illu{font-size:22px;color:var(--steel);font-style:normal}
.illu b{color:#fff;font-weight:600}
.draw1,.draw2{stroke-dasharray:1}
.go .draw1{animation:dash .7s ease-out .1s both}
.go .draw2{animation:dash .7s ease-out .5s both}
@keyframes dash{from{stroke-dashoffset:1}to{stroke-dashoffset:0}}
/* scene 2 */
#s2 .row2{display:grid;grid-template-columns:900px 1fr;gap:70px}
#s2 .why{margin:0;padding:0;list-style:none}
#s2 .why li{font-size:30px;line-height:1.3;margin-bottom:26px;padding-left:22px;border-left:6px solid var(--rule)}
#s2 .why li b{display:block;font-weight:600;color:#fff}
#s2 .why li>span{color:var(--steel)}
#s2 .tg{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:60px;margin-top:26px;border-top:2px solid var(--rule);padding-top:22px}
#s2 .tg .k{font-size:28px;color:var(--steel)}
#s2 .tg .sub{font-size:26px;color:var(--steel)}
/* scene 3 */
#s3 .six{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:22px}
#s3 .stg .vis{position:relative;width:240px;height:240px;border-radius:var(--r);overflow:hidden;background:var(--deep)}
#s3 .stg .vis img{width:100%;height:100%;display:block}
#s3 .stg .n{font-size:24px;color:var(--steel);margin-top:12px}
#s3 .stg .t{font-size:28px;font-weight:600;line-height:1.2;margin-top:2px}
#s3 .stg .d{font-size:22px;line-height:1.3;color:var(--steel);margin-top:6px}
#s3.go .stg{animation:fadein .4s ease-out both}
#s3.go .stg:nth-child(2){animation-delay:.08s}#s3.go .stg:nth-child(3){animation-delay:.16s}#s3.go .stg:nth-child(4){animation-delay:.24s}
#s3.go .stg:nth-child(5){animation-delay:.32s}#s3.go .stg:nth-child(6){animation-delay:.4s}
#s3 .zoom{position:absolute;left:12px;top:12px;width:96px;height:96px;border:3px solid #fff;border-radius:4px;background-repeat:no-repeat}
#s3 .vec{position:absolute;left:12px;right:12px;bottom:14px;height:96px}
#s3 .cells{display:grid;grid-template-columns:repeat(14,1fr);grid-auto-rows:1fr;width:240px;height:240px}
#s3 .grid4{gap:2px;background:var(--navy)}
#s3 .grid4 i{background:#3A5283}
#s3 .sweep{position:absolute;top:0;bottom:0;width:34px;background:linear-gradient(90deg,rgba(255,255,255,0),rgba(255,255,255,.75),rgba(255,255,255,0));left:-34px}
#s3.go .sweep{animation:sweep 1.2s ease-in-out .5s both}
@keyframes sweep{0%{left:-34px}50%{left:240px}100%{left:-34px}}
#s3 .t3s div{display:grid;grid-template-columns:1fr auto;font-size:22px;margin:10px 12px 0;color:#fff}
#s3 .t3s i{grid-column:1/3;display:block;height:10px;background:var(--lap);border-radius:2px;margin-top:3px}
#s3 .band{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:22px;margin-top:24px}
#s3 .band div{font-size:24px;line-height:1.3;padding:8px 14px;border-radius:var(--r)}
#s3 .band .np{grid-column:2/6;background:rgba(217,115,26,.22);border-top:6px solid var(--pho)}
#s3 .band .lp{background:rgba(46,117,182,.25);border-top:6px solid var(--lap)}
/* scene 7 */
#s7 .row7{display:grid;grid-template-columns:960px 1fr;gap:80px}
#s7 .eq{font-size:56px;font-weight:600;line-height:1.2;margin-bottom:12px}
#s7 .eq sub,#s7 .eq sup{font-size:.55em}
#s7 .ex{font-size:28px;line-height:1.35;color:var(--steel);margin-bottom:18px}
#s7 .ms .k{font-size:28px;color:var(--steel);margin-top:18px}
#s7 .ms .pair{display:flex;gap:44px}
#s7 .ms .sub{font-size:24px;color:var(--steel)}
#s7 .ms .bad{color:#E8807F}
/* scene 8 */
#s8 .row8{display:grid;grid-template-columns:800px 1fr;gap:80px}
#s8 .k{font-size:28px;color:var(--steel);margin:0 0 8px}
#s8 .ob{display:grid;grid-template-columns:240px 1fr;align-items:center;font-size:26px;margin-bottom:10px}
#s8 .ob i{display:block;height:30px;background:var(--pho);border-radius:3px}
#s8 .trainbox{position:relative;width:792px;height:234px;margin-top:8px}
#s8 .train{position:absolute;inset:0;transform-origin:0 50%;transition:transform .6s ease-out,opacity .6s ease-out;
background-image:linear-gradient(90deg,var(--navy) 2px,transparent 2px),linear-gradient(0deg,var(--navy) 2px,transparent 2px);
background-size:9px 9px;background-color:var(--pho)}
#s8 .one{position:absolute;left:0;top:0;width:792px;height:234px;background:var(--pho);border-radius:var(--r);opacity:0;
display:flex;align-items:center;justify-content:center;font-size:32px;font-weight:600;transition:opacity .5s ease-out .2s}
#s8 .trainbox.joined .train{transform:scaleX(.02);opacity:0}
#s8 .trainbox.joined .one{opacity:1}
#s8 .cap{font-size:24px;color:var(--steel);margin-top:10px}
/* scene 9 */
#s9 .row9{display:grid;grid-template-columns:860px 1fr;gap:70px}
#s9 table{border-collapse:collapse;width:100%}
#s9 td,#s9 th{text-align:left;font-size:28px;padding:14px 12px 14px 0;border-bottom:1px solid var(--rule);vertical-align:top}
#s9 th{font-size:24px;color:var(--steel);font-weight:400}
#s9 td .sub{display:block;font-size:22px;color:var(--steel)}
#s9 .pill{white-space:nowrap}
#s9 .top1{font-size:28px;color:var(--steel);margin-top:26px}
#s9 .top1 b{color:#fff;font-weight:600}
/* scene 10 */
#s10 .row10{display:grid;grid-template-columns:900px 1fr;gap:80px}
#s10 .notes{margin:0;padding:0;list-style:none}
#s10 .notes li{font-size:28px;line-height:1.35;margin-bottom:24px;padding-left:22px;border-left:6px solid var(--rule)}
#s10 .notes li b{font-weight:600;display:block;color:#fff}
#s10 .notes li>span{color:var(--steel)}
#s10 .tbar{display:flex;height:64px;border-radius:var(--r);overflow:hidden;margin:14px 0 18px}
#s10 .tbar i{display:block;height:100%;transform-origin:0 50%}
#s10.go .tbar i{animation:grow .6s ease-out both}
@keyframes grow{from{transform:scaleX(0)}to{transform:scaleX(1)}}
#s10 .tleg div{display:grid;grid-template-columns:28px 1fr auto;align-items:center;font-size:26px;margin-bottom:10px}
#s10 .tleg i{width:18px;height:18px;border-radius:3px;display:block}
/* scene 11 */
#s11 .line{position:relative;display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:40px;margin-top:40px}
#s11 .line:before{content:'';position:absolute;left:0;right:0;top:19px;height:4px;background:var(--rule)}
#s11 .node{position:relative}
#s11 .node .dot{width:42px;height:42px;border-radius:50%;background:var(--navy);border:4px solid var(--steel);box-sizing:border-box}
#s11 .node .n{font-size:24px;color:var(--steel);margin-top:16px}
#s11 .node .t{font-size:32px;font-weight:600;line-height:1.2;margin-top:4px}
#s11 .node .d{font-size:26px;line-height:1.3;color:var(--steel);margin-top:8px}
#s11 .node.shown .dot{border-color:var(--gold)}
#s11 .now{margin-top:60px}
/* A1, A3 */
#sA1 .kv{display:grid;grid-template-columns:1fr 1fr;gap:0 80px}
#sA1 .kv div{display:grid;grid-template-columns:1fr auto;gap:20px;font-size:28px;padding:11px 0;border-bottom:1px solid var(--rule)}
#sA1 .kv span{color:var(--steel)}
#sA1 .kv b{font-weight:600;text-align:right}
#sA3 .strip{display:grid;gap:10px 14px}
#sA3 .fr{display:grid;grid-template-columns:64px 1fr;gap:10px;align-items:center;cursor:pointer;border-radius:4px;padding:2px}
#sA3 .fr:hover{background:var(--deep)}
#sA3 .fr img{width:64px;height:64px;border-radius:4px;display:block}
#sA3 .fr div{font-size:19px;line-height:1.3;color:var(--steel);white-space:nowrap;overflow:hidden}
#sA3 .fr b{color:#fff;font-weight:600}
#sA3 .fr.mis b{color:#E8807F}
#sA3 .fr.warm img{outline:3px solid var(--steel)}
@media print{#s8 .trainbox .train{opacity:1!important;transform:none!important}#s8 .trainbox .one{opacity:0!important}#s3 .sweep{left:110px}}
"""

JS = r"""
/* ---------- story scenes drawn from the run ---------- */
let pendingFrame = null;
function goFrame(k) { pendingFrame = k; goId('s5'); }
function applyStory(d) {
  const f0 = d.frames[0], S = d.summary, oh = S.overhead || {}, n = S.n, wall = d.latency.method === 'wall', dry = d.run.mode === 'dry';
  /* scene 3: frame 0 of this run */
  document.querySelectorAll('.f0img').forEach(im => { im.src = f0.img; });
  const z = $('s3zoom'); z.style.backgroundImage = 'url(' + f0.img + ')'; z.style.backgroundSize = (96 * 14) + 'px ' + (96 * 14) + 'px';
  z.style.backgroundPosition = (-96 * 6) + 'px ' + (-96 * 5) + 'px';
  const mp = d.map0 || f0.mh, lo = Math.min(...mp), hi = Math.max(...mp);
  $('s3map').innerHTML = mp.map(v => '<i style="background:' + cmap((v - lo) / (hi - lo || 1)) + '"></i>').join('');
  $('s3top').innerHTML = (f0.t3h || []).map(([l, p]) => '<div><span>' + esc(l) + '</span><b>' + (100 * p).toFixed(1) + '%</b><i style="width:' +
    (100 * p).toFixed(1) + '%"></i></div>').join('');
  /* scene 10: where this run's time went */
  const box = $('s10time');
  if (oh.call_ms == null) {
    box.innerHTML = '<p class="sm" style="font-size:26px">A dry run sends nothing to the phone, so it has no push, call or pull times.</p>';
  } else {
    const push = oh.push_ms + (oh.bin_push_ms || 0), rest = Math.max(S.total_wall_ms - push - oh.call_ms - oh.pull_ms, 0);
    const parts = [['Laptop: decode, FP32 reference, page', rest, 'var(--lap)'], ['Push to the phone (USB)', push, '#F0A060'],
                   ['NPU call: load, ' + n + ' frames, writes', oh.call_ms, 'var(--pho)'], ['Pull from the phone (USB)', oh.pull_ms, '#F0A060']];
    const tot = parts.reduce((a, p) => a + p[1], 0);
    box.innerHTML = '<div class="tbar">' + parts.map(p => '<i style="width:' + (100 * p[1] / tot).toFixed(2) + '%;background:' + p[2] + '"></i>').join('') +
      '</div><div class="tleg">' + parts.map(p => '<div><i style="background:' + p[2] + '"></i><span>' + p[0] + '</span><b>' +
      (p[1] / 1000).toFixed(2) + ' s</b></div>').join('') + '</div>';
  }
  const lap = S.host_mean_ms;
  $('s10lap').textContent = wall || dry
    ? 'This run: ' + f2(lap) + ' ms per frame on the laptop CPU. ' + (dry ? 'A dry run has no NPU time.' : 'The NPU per-frame time was not timed this run.') +
      ' The report measured ' + RP.lat_qnn + ' ms on the NPU (report).'
    : 'This run: ' + f2(lap) + ' ms per frame on the laptop CPU vs ' + f2(S.npu_mean_ms) + ' ms on the NPU (runtime timer). ' +
      (lap < S.npu_mean_ms ? 'The laptop is faster here.' : 'The NPU is faster here.');
  /* A1: every number of this run */
  const L = d.latency, p = istParts(runDate(d.run));
  const rows = [
    ['Clip', d.run.clip_name], ['Run', (dry ? 'dry, ' : 'live, ') + p.day + ' ' + p.month + ' ' + p.year + ', ' + p.hour + ':' + p.minute + ' IST'],
    ['Device', d.run.device_line], ['Frames, agree', S.agree + ' / ' + n],
    ['Cosine, min', f6(S.cos_min)], ['Cosine, mean', f6(S.cos_mean)],
    ['Timing method', wall ? 'wall-clock (not graded)' : (L.method === 'runtime' ? 'runtime timer' : L.method)],
    [wall ? 'Wall-clock per frame' : 'NPU mean / median', wall ? f2(S.npu_mean_ms) + ' ms' : f2(S.npu_mean_ms) + ' / ' + f2(S.npu_median_ms) + ' ms'],
    [wall ? 'Budget' : 'NPU p95', wall ? S.budget_ms.toFixed(1) + ' ms, not judged' : f2(S.npu_p95_ms) + ' ms'],
    [wall ? 'Frame rate' : 'Frames in ' + S.budget_ms.toFixed(1) + ' ms', wall ? 'not graded' : S.within_budget + ' / ' + S.npu_n + ', ' + S.eff_fps.toFixed(1) + ' fps'],
    ['Warm-up frame 0', f2(L.warmup_ms) + ' ms, excluded'], ['Label changes, phone / laptop', S.phone_changes + ' / ' + S.host_changes],
    ['Laptop FP32 per frame', f2(S.host_mean_ms) + ' ms'], ['Model on the phone', (S.model_bytes / 1e6).toFixed(1) + ' MB'],
    ['Push / NPU call / pull', oh.call_ms == null ? 'not run (dry)' : fms(oh.push_ms) + ' / ' + fms(oh.call_ms) + ' / ' + fms(oh.pull_ms) + ' ms'],
    ['Whole run, wall clock', (S.total_wall_ms / 1000).toFixed(1) + ' s']];
  $('a1kv').innerHTML = rows.map(r => '<div><span>' + esc(r[0]) + '</span><b>' + esc(r[1]) + '</b></div>').join('');
  /* A3: filmstrip */
  const cols = Math.max(6, Math.ceil(d.frames.length / 10));
  $('a3strip').style.gridTemplateColumns = 'repeat(' + cols + ',minmax(0,1fr))';
  $('a3strip').innerHTML = d.frames.map((f, i) => '<div class="fr' + (f.m ? '' : ' mis') + (f.w ? ' warm' : '') + '" data-i="' + i + '"><img src="' + f.img +
    '" alt=""><div><b>' + i + ' ' + esc(f.m ? f.h : f.h + ' / ' + f.p) + '</b>' + (f.w ? ' warm-up' : '') + '<br>' + f6(f.c) + ', ' + f2(f.ms) + ' ms</div></div>').join('');
  $('a3strip').querySelectorAll('.fr').forEach(el => el.addEventListener('click', e => { e.stopPropagation(); goFrame(+el.dataset.i); }));
}
HOOK.s8 = {step(k) { $('s8train').classList.toggle('joined', k >= 1); }};
"""


def _svg_curves():
    """Scene 2 illustration: relative cost of attention (N^2) vs a linear scan (N), both 1 at N = 196."""
    W, H, l, r, t, b = 900, 470, 70, 210, 30, 64  # right margin holds the end labels of the two curves
    nmax, ymax = 1024, (1024 / 196) ** 2 * 1.05
    X = lambda n: l + (W - l - r) * n / nmax  # noqa: E731
    Y = lambda v: t + (H - t - b) * (1 - v / ymax)  # noqa: E731
    quad = " ".join(f"{X(n):.1f},{Y((n / 196) ** 2):.1f}" for n in range(0, nmax + 1, 16))
    lin = " ".join(f"{X(n):.1f},{Y(n / 196):.1f}" for n in range(0, nmax + 1, 16))
    g = [f"<svg viewBox='0 0 {W} {H}' width='{W}' height='{H}' role='img' aria-label='illustration: cost against the number of patches'>"]
    for v in (0, 10, 20):
        g.append(f"<line x1='{l}' y1='{Y(v):.1f}' x2='{W - r}' y2='{Y(v):.1f}' stroke='#3A4E78'/>"
                 f"<text x='{l - 12}' y='{Y(v) + 8:.1f}' font-size='24' text-anchor='end' fill='#C9D3E3'>{v}×</text>")
    for n in (196, 1024):
        g.append(f"<text x='{X(n):.1f}' y='{H - b + 32}' font-size='24' text-anchor='middle' fill='#C9D3E3'>{n:,}</text>")
    g.append(f"<line x1='{X(196):.1f}' y1='{t}' x2='{X(196):.1f}' y2='{H - b}' stroke='#C9D3E3' stroke-dasharray='4 6'/>"
             f"<text x='{X(196) + 10:.1f}' y='{t + 24}' font-size='24' fill='#C9D3E3'>this model: 14×14 = 196 patches</text>")
    g.append(f"<polyline class='draw1' pathLength='1' points='{quad}' fill='none' stroke='#C9D3E3' stroke-width='4' stroke-dasharray='1'/>"
             f"<polyline class='draw2' pathLength='1' points='{lin}' fill='none' stroke='#FFFFFF' stroke-width='6'/>")
    xe = W - r + 14  # end labels sit past the curve ends, never on a curve
    g.append(f"<text x='{xe}' y='{Y((1024 / 196) ** 2) + 2:.1f}' font-size='26' fill='#C9D3E3'>attention</text>"
             f"<text x='{xe}' y='{Y((1024 / 196) ** 2) + 32:.1f}' font-size='24' fill='#C9D3E3'>grows with N²</text>"
             f"<text x='{xe}' y='{Y(1024 / 196) - 4:.1f}' font-size='26' font-weight='600' fill='#FFFFFF'>Vision-RWKV</text>"
             f"<text x='{xe}' y='{Y(1024 / 196) + 26:.1f}' font-size='24' fill='#FFFFFF'>grows with N</text>")
    g.append(f"<text x='{l}' y='{H - 4}' font-size='22' fill='#C9D3E3'>patches N (cost relative to N = 196)</text>")
    return "".join(g) + "</svg>"


def _vec_strip():
    """Scene 3 illustration: 192 numbers as thin bars (values made up, labelled illustration)."""
    bars = []
    for i in range(192):
        h = 18 + 70 * abs(math.sin(i * 1.7) * math.cos(i * 0.31))
        bars.append(f"<rect x='{i * 1.125:.2f}' y='{96 - h:.1f}' width='0.8' height='{h:.1f}' fill='#C9D3E3'/>")
    return f"<svg class='vec' viewBox='0 0 216 96' preserveAspectRatio='none' aria-hidden='true'>{''.join(bars)}</svg>"


def _svg_band():
    """Scene 7 illustration: rounding-error band along the scan, INT8 widening, INT16 flat."""
    W, H, l, r, t, b = 960, 356, 70, 20, 20, 92
    X = lambda s: l + (W - l - r) * s / 196  # noqa: E731
    Y = lambda v: t + (H - t - b) * (1 - (v + 50) / 100)  # noqa: E731

    def band(f):
        up = [f"{X(s):.1f},{Y(f(s)):.1f}" for s in range(0, 197, 4)]
        dn = [f"{X(s):.1f},{Y(-f(s)):.1f}" for s in range(196, -1, -4)]
        return " ".join(up + dn)
    g = [f"<svg viewBox='0 0 {W} {H}' width='{W}' height='{H}' role='img' aria-label='illustration of rounding error along the scan'>",
         f"<line x1='{l}' y1='{Y(0):.1f}' x2='{W - r}' y2='{Y(0):.1f}' stroke='#3A4E78' stroke-width='2'/>",
         f"<polygon points='{band(lambda s: 2 + 44 * (s / 196) ** 0.8)}' fill='#C93C3C' fill-opacity='.55'/>",
         f"<polygon points='{band(lambda s: 2.2)}' fill='#1A7F37' fill-opacity='.95'/>",
         f"<text x='{X(196) - 6:.1f}' y='{Y(40):.1f}' font-size='26' font-weight='600' fill='#E8807F' text-anchor='end'>naive INT8: error compounds</text>",
         f"<text x='{X(196) - 6:.1f}' y='{Y(-8) + 26:.1f}' font-size='26' font-weight='600' fill='#7FD08F' text-anchor='end'>INT16 activations: stays flat</text>",
         f"<text x='{l}' y='{H - b + 28}' font-size='22' fill='#C9D3E3'>scan step 0</text>",
         f"<text x='{W - r}' y='{H - b + 28}' font-size='22' fill='#C9D3E3' text-anchor='end'>step 196</text>",
         f"<text x='{l}' y='{H - 6}' font-size='22' fill='#C9D3E3'>Illustration, not measured: the shape of the problem, not data.</text>"]
    return "".join(g) + "</svg>"


def _svg_journey():
    """Scene 8: report latencies 521.0 -> 64.5 -> 26.7 ms against the 25 ms target and the 33.3 ms budget line."""
    W, H, l, r, t, b = 760, 560, 70, 150, 60, 96
    ymax = 80.0
    Y = lambda v: t + (H - t - b) * (1 - min(v, ymax) / ymax)  # noqa: E731
    rp = RP
    bars = [(float(rp["lat_unrolled"]), rp["lat_unrolled"], "original", "SNPE"),
            (float(rp["lat_cumsum_snpe"]), rp["lat_cumsum_snpe"], "cumsum", "SNPE"),
            (float(rp["lat_qnn"]), rp["lat_qnn"], "one binary", "QNN fp16")]
    bw, gap = 130, (W - l - r - 3 * 130) / 4
    g = [f"<svg viewBox='0 0 {W} {H}' width='{W}' height='{H}' role='img' aria-label='latency per frame, report numbers'>"]
    for v in (0, 20, 40, 60, 80):
        g.append(f"<line x1='{l}' y1='{Y(v):.1f}' x2='{W - r}' y2='{Y(v):.1f}' stroke='#3A4E78'/>"
                 f"<text x='{l - 12}' y='{Y(v) + 8:.1f}' font-size='24' text-anchor='end' fill='#C9D3E3'>{v}</text>")
    for i, (v, s, lab, rt) in enumerate(bars):
        x = l + gap + i * (bw + gap)
        g.append(f"<rect x='{x:.1f}' y='{Y(v):.1f}' width='{bw}' height='{H - b - Y(v):.1f}' fill='#D9731A'/>")
        if v > ymax:  # off scale: a break, and the value above it
            g.append(f"<path d='M{x - 6:.1f},{Y(70):.1f} l{bw + 12},-14 v12 l-{bw + 12},14 z' fill='#1B2A4A'/>")
        g.append(f"<text x='{x + bw / 2:.1f}' y='{Y(min(v, 58)) + 44:.1f}' font-size='32' font-weight='600' text-anchor='middle' fill='#FFFFFF'>{s}</text>"
                 f"<text x='{x + bw / 2:.1f}' y='{H - b + 32}' font-size='24' text-anchor='middle' fill='#C9D3E3'>{lab}</text>"
                 f"<text x='{x + bw / 2:.1f}' y='{H - b + 60}' font-size='22' text-anchor='middle' fill='#C9D3E3'>{rt}</text>")
    g.append(f"<line x1='{l}' y1='{Y(33.3):.1f}' x2='{W - r + 10}' y2='{Y(33.3):.1f}' stroke='#C9A227' stroke-width='4'/>"
             f"<text x='{W - r + 18}' y='{Y(33.3) - 4:.1f}' font-size='24' font-weight='600' fill='#C9A227'>33.3 ms</text>"
             f"<text x='{W - r + 18}' y='{Y(33.3) + 20:.1f}' font-size='20' fill='#C9A227'>30 fps frame</text>"
             f"<line x1='{l}' y1='{Y(25):.1f}' x2='{W - r + 10}' y2='{Y(25):.1f}' stroke='#FFFFFF' stroke-width='3' stroke-dasharray='10 8'/>"
             f"<text x='{W - r + 18}' y='{Y(25) + 26:.1f}' font-size='24' fill='#FFFFFF'>25 ms</text>"
             f"<text x='{W - r + 18}' y='{Y(25) + 50:.1f}' font-size='20' fill='#FFFFFF'>target</text>")
    g.append(f"<text x='0' y='24' font-size='22' fill='#C9D3E3'>ms per frame on the phone (report; axis cut at 80 ms)</text>")
    return "".join(g) + "</svg>"


def _svg_profiles():
    """Scene 9: size vs latency of the three report points."""
    W, H, l, r, t, b = 760, 540, 80, 30, 40, 70
    xmax, ymax = 30.0, 130.0
    X = lambda v: l + (W - l - r) * v / xmax  # noqa: E731
    Y = lambda v: t + (H - t - b) * (1 - v / ymax)  # noqa: E731
    rp = RP
    g = [f"<svg viewBox='0 0 {W} {H}' width='{W}' height='{H}' role='img' aria-label='size against latency, report numbers'>"]
    for v in (0, 40, 80, 120):
        g.append(f"<line x1='{l}' y1='{Y(v):.1f}' x2='{W - r}' y2='{Y(v):.1f}' stroke='#3A4E78'/>"
                 f"<text x='{l - 12}' y='{Y(v) + 8:.1f}' font-size='24' text-anchor='end' fill='#C9D3E3'>{v}</text>")
    for v in (0, 10, 20, 30):
        g.append(f"<text x='{X(v):.1f}' y='{H - b + 32}' font-size='24' text-anchor='middle' fill='#C9D3E3'>{v}</text>")
    g.append(f"<text x='{W - r}' y='{H - 6}' font-size='22' text-anchor='end' fill='#C9D3E3'>model size on the phone (MB)</text>"
             f"<text x='0' y='24' font-size='22' fill='#C9D3E3'>ms per frame (report)</text>")
    g.append(f"<line x1='{l}' y1='{Y(33.3):.1f}' x2='{W - r}' y2='{Y(33.3):.1f}' stroke='#C9A227' stroke-width='4'/>"
             f"<text x='{l + 8}' y='{Y(33.3) - 10:.1f}' font-size='22' font-weight='600' fill='#C9A227'>33.3 ms</text>"
             f"<line x1='{l}' y1='{Y(25):.1f}' x2='{W - r}' y2='{Y(25):.1f}' stroke='#FFFFFF' stroke-width='2' stroke-dasharray='10 8'/>"
             f"<text x='{l + 8}' y='{Y(25) + 26:.1f}' font-size='22' fill='#FFFFFF'>25 ms target</text>")
    pts = [(float(rp["qnn_mb"]), float(rp["lat_qnn"]), "#D9731A", "speed profile: QNN fp16",
            f"{rp['lat_qnn']} ms, {rp['qnn_mb']} MB, cos {rp['qnn_cos']}", "end", -16),
           (float(rp["mixed_mb"]), float(rp["mixed_ms"]), "none", "memory profile: mixed INT16/INT8",
            f"{rp['mixed_ms']} ms, {rp['mixed_mb']} MB, cos {rp['mixed_cos']}", "start", 18),
           (float(rp["fp32_cumsum_mb"]), float(rp["lat_cumsum_snpe"]), "#C9D3E3", "for context: FP32 cumsum on SNPE",
            f"{rp['lat_cumsum_snpe']} ms, {rp['fp32_cumsum_mb']} MB", "end", -16)]
    for k, (x, y, fill, lab, sub, anchor, dx) in enumerate(pts):
        stroke = "#D9731A" if fill == "none" else fill
        ty = Y(y) + 58 if k == 0 else Y(y) - 8  # the speed point sits on the reference lines: label it below them
        g.append(f"<circle cx='{X(x):.1f}' cy='{Y(y):.1f}' r='13' fill='{fill}' stroke='{stroke}' stroke-width='4'/>"
                 f"<text x='{X(x) + dx:.1f}' y='{ty:.1f}' font-size='24' font-weight='600' text-anchor='{anchor}' fill='#FFFFFF'>{lab}</text>"
                 f"<text x='{X(x) + dx:.1f}' y='{ty + 30:.1f}' font-size='22' text-anchor='{anchor}' fill='#C9D3E3'>{sub}</text>")
    return "".join(g) + "</svg>"


def bodies(hy):
    """Scene bodies keyed by scene id. hy = deck_page._hy (keeps hyphenated words whole in display text)."""
    rp = RP
    return {
        "s2": f"""<h2>A linear-cost vision model that standard quantization breaks</h2>
<div class='row2'><div>{_svg_curves()}<p class='illu'><b>Illustration</b>, not measured: cost relative to the 196 patches of this model.</p></div>
<ul class='why'>
<li><b>Vision-RWKV scans the patches once</b><span>A linear recurrence passes a running summary from patch to patch: cost grows with N, not N².</span></li>
<li><b>A phone NPU is fastest on integers</b><span>INT8 and INT16 arithmetic, instead of 32-bit floats.</span></li>
<li><b>RWKV breaks under naive {hy('post-training')} quantization</b><span>The recurrent state amplifies rounding error; RWKVQuant reports the same for the RWKV family.</span></li>
</ul></div>
<div class='tg'>
<div data-step='1'><div class='k'>Accuracy</div><div class='mid'>≥ {rp['target_cos']}</div><div class='sub'>cosine of the NPU features against FP32</div></div>
<div data-step='2'><div class='k'>Size</div><div class='mid'>{rp['target_size']}</div><div class='sub'>smaller than the {rp['fp32_mb']} MB FP32 model (report)</div></div>
<div data-step='3'><div class='k'>Speed</div><div class='mid'>≤ {rp['target_ms']}<span class='u'>ms</span></div><div class='sub'>per frame on the NPU; 30 fps allows 33.3</div></div>
</div>""",
        "s3": f"""<h2>From pixels to a label in six steps, on frame 0 of this run</h2>
<div class='six'>
<div class='stg'><div class='vis'><img class='f0img' alt='frame 0'></div><div class='n'>1</div><div class='t'>One frame</div>
<div class='d'>Centre crop, 224 × 224 pixels, colours normalised as in training.</div></div>
<div class='stg'><div class='vis'><img class='f0img' alt=''><svg viewBox='0 0 14 14' preserveAspectRatio='none' style='position:absolute;inset:0;width:100%;height:100%'>
{''.join(f"<line x1='{k}' y1='0' x2='{k}' y2='14' stroke='#fff' stroke-opacity='.75' stroke-width='.06'/><line x1='0' y1='{k}' x2='14' y2='{k}' stroke='#fff' stroke-opacity='.75' stroke-width='.06'/>" for k in range(1, 14))}
<rect x='6' y='5' width='1' height='1' fill='none' stroke='#fff' stroke-width='.18'/></svg></div><div class='n'>2</div><div class='t'>196 patches</div>
<div class='d'>A 14 × 14 grid of 16 × 16-pixel squares.</div></div>
<div class='stg'><div class='vis'><div id='s3zoom' class='zoom'></div>{_vec_strip()}</div><div class='n'>3</div><div class='t'>Each patch becomes 192 numbers</div>
<div class='d'>One learned 16 × 16 convolution. Bars: <b>illustration</b>.</div></div>
<div class='stg'><div class='vis'><div class='cells grid4'>{"<i></i>" * 196}</div><div class='sweep'></div></div>
<div class='n'>4</div><div class='t'>12 RWKV blocks</div>
<div class='d'>Spatial mix: Q-shift and a bidirectional scan (sweep: <b>illustration</b>). Channel mix: a small per-patch network.</div></div>
<div class='stg'><div class='vis'><div id='s3map' class='cells'></div></div><div class='n'>5</div><div class='t'>192 × 14 × 14 features</div>
<div class='d'>What the NPU returns and the cosine compares. Shown: strength per patch.</div></div>
<div class='stg'><div class='vis'><div id='s3top' class='t3s' style='padding-top:16px'></div></div><div class='n'>6</div><div class='t'>Average, then 1,000 classes</div>
<div class='d'>Average pool over the 196 patches, then the linear head. Top 3 shown.</div></div>
</div>
<div class='band' data-step='1'><div class='lp'>Laptop: decode and crop</div><div class='np'>Steps 2 to 5: the compiled model on the phone NPU (and in FP32 on the laptop, as the reference)</div>
<div class='lp'>Step 6: on the laptop, for both outputs</div></div>""",
        "s7": f"""<h2>Precision decided accuracy: INT8 collapses the scan, INT16 activations fix it</h2>
<div class='row7'><div>
<div class='eq'>a<sub>t</sub> = e<sup>−w</sup> · a<sub>t−1</sub> + e<sup>k<sub>t</sub></sup> · v<sub>t</sub></div>
<p class='ex'>The WKV state a carries a running sum from patch to patch: every step reuses the last one, so a rounding error is carried
and grown along the whole scan. Decay factors e<sup>−w</sup> are small and e<sup>k</sup> can be huge; one INT8 scale has only 256 levels for both.</p>
<div data-step='1'>{_svg_band()}</div></div>
<div class='ms' data-step='2'>
<div class='k'>Naive INT8, measured on the phone</div>
<div class='pair'><div><div class='mid bad'>{rp['int8_cos_unrolled']}</div><div class='sub'>cosine, unrolled graph</div></div>
<div><div class='mid bad'>{rp['int8_cos_cumsum']}</div><div class='sub'>cosine, cumsum graph</div></div></div>
<div class='k' style='margin-top:40px'>INT16 activations + INT8 weights</div>
<div class='mid'>{rp['mixed_cos']}</div><div class='sub'>cosine; {rp['mixed_mb']} MB, {rp['mem_cut']} smaller than {rp['fp32_mb']} MB FP32</div>
<p class='rlab' style='margin-top:30px'>All three: report numbers, device outputs ({rp['src_report']}).</p>
</div></div>""",
        "s8": f"""<h2>One rewrite and one dispatch took {rp['lat_unrolled']} ms to {rp['lat_qnn']} ms, a near miss of 25 ms</h2>
<div class='row8'><div>
<p class='k'>Ops in the graph (report)</p>
<div class='ob'><span>original</span><span><i style='width:100%'></i></span></div>
<div class='ob'><span>cumsum rewrite</span><span><i style='width:{100 * 2288 / 23007:.2f}%'></i></span></div>
<p class='cap'>{rp['ops_unrolled']} ops became {rp['ops_cumsum']}, bit-exact; {rp['lat_unrolled']} to {rp['lat_cumsum_snpe']} ms ({rp['cumsum_speedup']}×, report).</p>
<p class='k' style='margin-top:26px'>SNPE dispatches the {rp['ops_cumsum']} ops one at a time</p>
<div id='s8train' class='trainbox'><div class='train'></div><div class='one'>one QNN context binary: one NPU job</div></div>
<p class='cap'>One box per op. About {rp['dispatch_us']} µs each: about {rp['dispatch_ms']} of the {rp['lat_cumsum_snpe']} ms (report).</p>
</div>
<div data-step='2'>{_svg_journey()}
<p class='cap' style='font-size:26px;color:#F0A060'>{rp['lat_qnn']} ms is a near miss: {rp['over']} over the 25 ms target (report).</p></div></div>
<span data-step='1' style='display:none'></span>""",
        "s9": f"""<h2>Accuracy passed, memory beat its target, latency is a near miss</h2>
<div class='row9'><div><table>
<tr><th>Gate</th><th>Target</th><th>Result (report)</th><th></th></tr>
<tr><td>Accuracy</td><td>cosine ≥ {rp['target_cos']}</td><td>{rp['mixed_cos']}<span class='sub'>mixed INT16/INT8; QNN fp16 {rp['qnn_cos']}</span></td><td><span class='pill ok'>pass</span></td></tr>
<tr><td>Memory</td><td>{rp['target_size']} smaller</td><td>{rp['mem_cut']} smaller<span class='sub'>{rp['mixed_mb']} MB vs {rp['fp32_mb']} MB</span></td><td><span class='pill ok'>exceeded</span></td></tr>
<tr><td>Latency</td><td>≤ {rp['target_ms']} ms</td><td>{rp['lat_qnn']} ms<span class='sub'>{rp['over']} over the target</span></td><td><span class='pill near'>near miss</span></td></tr>
</table>
<p class='top1'>Top-1 on the phone: <b>{rp['top1']}</b> ImageNet frames correct, the same class as the laptop on <b>{rp['same_class']}</b> (report, 50-frame benchmark).</p></div>
<div data-step='1'>{_svg_profiles()}</div></div>""",
        "s10": f"""<h2>What these numbers do not say</h2>
<div class='row10'><ul class='notes'>
<li><b>The laptop CPU is faster on this small model</b><span id='s10lap'></span> <span>The laptop is the accuracy reference, not a race.</span></li>
<li><b>On a heavy model the NPU wins</b><span>Real-ESRGAN x4 ({rp['esrgan_gmac']} per frame): {rp['esrgan_npu']} on the NPU vs {rp['esrgan_cpu']} on the
laptop CPU, about 4× ({rp['src_esrgan']}, report).</span></li>
<li><b>Power was not measured</b><span>No energy claim is made.</span></li>
<li><b>Frames go over USB as one batch</b><span>Not a camera stream: a camera app would feed the NPU directly, without push and pull.</span></li>
</ul>
<div><p class='k' style='font-size:28px;color:var(--steel)'>Where this run's time went</p><div id='s10time'></div></div></div>""",
        "s11": f"""<h2>Semester 2: get under 25 ms, then put a physics head on these features</h2>
<div class='line'>
<div class='node' data-step='1'><div class='dot'></div><div class='n'>1</div><div class='t'>Fuse the Q-shift ops</div>
<div class='d'>{rp['qshift_ops'].capitalize()} Slice and Transpose ops remain (report). Target: under 25 ms.</div></div>
<div class='node' data-step='2'><div class='dot'></div><div class='n'>2</div><div class='t'>A fused WKV op</div>
<div class='d'>One custom NPU op for the scan, if fusion alone is not enough.</div></div>
<div class='node' data-step='3'><div class='dot'></div><div class='n'>3</div><div class='t'>A newer QAIRT</div>
<div class='d'>Native 16-bit runtime support, so the memory profile need not be slow.</div></div>
<div class='node' data-step='4'><div class='dot'></div><div class='n'>4</div><div class='t'>A trajectory head</div>
<div class='d'>A HOFAR-style head with second-order supervision, reading these 192 × 14 × 14 features.</div></div>
</div>
<p class='sm now' style='font-size:28px'>Planned work: nothing on this scene is measured yet. Today: {rp['lat_qnn']} ms per frame (report) against the 25 ms target.</p>""",
        "sA1": """<h2>Every number of this run</h2><div id='a1kv' class='kv'></div>""",
        "sA3": """<h2>Every frame of this run: click one to open it in the player</h2><div id='a3strip' class='strip'></div>""",
    }
