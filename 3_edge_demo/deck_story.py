"""Story scenes of the presentation deck (2, 3, 7, 8, 9, 10, 11, A1, A3): HTML, CSS, JS and presenter notes.

deck_page.render_deck puts these into the same single offline file. Report numbers come from RP below
(video_page.REPORT plus the VIDEO_DEMO_DESIGN.md A10 / docs/14 numbers it does not carry) and are always
labelled "report" on screen. Anything drawn to explain rather than measured says "illustration" on screen.
Run-specific parts (scenes 3, 9, A1, A3) are drawn by applyStory(d), which applyRun calls.
Scene 2 is an interactive illustration (attention vs Bi-WKV); its controls never move the slides.
"""
import math

from video_page import REPORT

# Report numbers: docs/14 section 2 and docs/18 (VIDEO_DEMO_DESIGN.md A10). Strings, exactly as quoted there.
RP = dict(REPORT,
          int8_cos_unrolled="0.283", ops_unrolled="23,007", ops_cumsum="2,288",
          dispatch_us="21", dispatch_ms="48", compute_ms="16", int8_ms="56.8", int8_saved="12%",
          qnn_mb="26.7", qnn_cos="0.999995", mixed_ms="118.2", top1="33/50", same_class="50/50", mem_cut="85%",
          over="about 7%", target_cos="0.98", target_size="about 75%", target_ms="25")

# Target talk time per scene (seconds) and presenter notes: what to say, then likely questions with answers
# (one "Q: ... A: ..." per line).
SECS = {"s1": 30, "s2": 55, "s3": 45, "sP": 30, "s4": 30, "s5": 60, "s6": 50, "s7": 50, "s8": 70, "s9": 50,
        "s10": 40, "s11": 30, "sA1": 0, "sA2": 0, "sA3": 0}
NOTES = {
    "s1": "We put Vision-RWKV on the Hexagon NPU of a OnePlus 15R and checked it frame by frame against the laptop.\n"
          "Colours: blue is the laptop reference, orange is the phone. The gold line is 33.3 ms, one frame at 30 fps.\n"
          "Q: Is this run live? A: The badge says LIVE only for a run made today; otherwise SAVED RUN and its date.",
    "s2": "Bi-WKV is on, p5 is the query: each patch weighs the others by distance, through two running sums, one each way.\n"
          "Click Attention: every pair gets its own score, so the work grows with N squared. The attention weights here are made up: an illustration.\n"
          "Drag the image side to 1024 px: 4,096 patches, about 16.8 million attention pairs against 8,192 scan steps.\n"
          "Right side: linear cost; a phone NPU wants integers; but naive post-training quantization breaks RWKV (RWKVQuant).\n"
          "Q: Why not a Transformer? A: Attention's cost grows with the square of the patch count; at higher resolutions that dominates.\n"
          "Q: Is the weight exactly e^(-w(distance-1))? A: The real Bi-WKV also scales each patch by e^k; the slider shows the distance decay alone.",
    "s3": "Walk the six steps on frame 0 of this run. The braces say where each runs: decode and crop on the laptop, steps 2 to 5 on the "
          "phone NPU, the classifier head on the laptop for both outputs.\n"
          "The 192 bars and the scan sweep are illustrations; the binary does not expose its internal state.\n"
          "Q: Why is the classifier on the laptop? A: The NPU returns the feature map; one shared head makes the two labels directly comparable.\n"
          "Q: What exactly does the cosine compare? A: The 192 x 14 x 14 feature map from the phone against the laptop's, per frame.",
    "sP": "Click a clip; a live run takes about 20 s. Talk through the stages as they fill.\n"
          "On an error, press L and load a saved run.\n"
          "Q: Is the phone really doing the work? A: Yes, one qnn-net-run call on the NPU; the next scene lists every adb call.",
    "s4": "Every adb call of this run, with its time. One qnn-net-run call for all frames.\n"
          "Push and pull are the test setup, not the model.\n"
          "Q: Why so much overhead? A: USB copies and model load; a camera app would feed the NPU directly.",
    "s5": "k pauses, comma and full stop step a frame. Point at the two label cards, the banner, the cosine and the gauge against the gold line.\n"
          "Toggle the patches, then the overlay: the phone's votes drawn on the frame. Both maps share one colour scale.\n"
          "Q: Is the map attention? A: No. It is an exact split of the class score per patch: average pool plus the linear head.\n"
          "Q: Why are the votes spread over the whole frame? A: After 12 blocks of scanning, every patch carries information about the whole image.",
    "s6": "Three numbers first, then press right for the bars. Frame 0 is the warm-up and is excluded.\n"
          "If the runtime timer was unavailable, say so: wall-clock is not graded.\n"
          "Q: Why about 30 ms here but 26.7 in the report? A: Same binary and timer, different session and frames; runs vary by 1 to 3 ms.\n"
          "Q: Is the laptop faster? A: Yes, on this small model the laptop CPU is faster. It is the accuracy reference, not a race.\n"
          "Q: Is this a camera stream? A: No. The frames go over USB as one batch; a camera app would feed the NPU directly, without push and pull.",
    "s7": "The recurrence reuses its state at every step, so rounding error compounds along the scan. The band is an illustration.\n"
          "Press right for the measured numbers: naive INT8 collapsed; INT16 activations with INT8 weights reached 0.9968 at 7.78 MB.\n"
          "Q: Why not INT8 everywhere? A: Tiny decay factors and large exponentials cannot share 256 levels.",
    "s8": "The problem: naive INT8 ran 56.8 ms against 64.5 ms for FP32; four times fewer bits saved at most 12%. The mixed model was slower still.\n"
          "Press right, the diagnosis: SNPE launches the 2,288 ops one at a time, about 21 microseconds each, so about 48 of the 64.5 ms is "
          "launching, not maths. Like a checkout where each item takes one second to scan but three to hand over.\n"
          "Press right, the fix: the same FP32 graph, compiled ahead of time to a QNN context binary (runs in fp16 on the NPU), is one NPU job. "
          "26.7 ms, and the outputs are byte-identical to SNPE FP32 on 50 of 50 frames.\n"
          "Press right, the journey: 521.0 to 64.5 to 26.7 ms. A near miss: about 7% over the 25 ms target, inside the 33.3 ms frame.\n"
          "Q: Why did quantization not help speed? A: The time went to launches, not arithmetic; fewer bits do not reduce the number of launches.\n"
          "Q: Why not under 25 ms? A: About 900 Q-shift ops remain; fusing them is next semester's latency step.\n"
          "Q: Is it FP32 or fp16? A: Same FP32 graph; the QNN compiler runs it in fp16 on the NPU; outputs byte-identical to SNPE FP32 "
          "on 50/50 frames (report).",
    "s9": "Each gate once: accuracy passed on both profiles, memory beat its target with the memory profile, latency is a near miss with the "
          "speed profile.\n"
          "Then this run's three numbers, and the 50-frame benchmark: 33 of 50 correct, the same class as the laptop on all 50.\n"
          "Q: Why two profiles? A: This QAIRT has no native 16-bit NPU path, so the small mixed model takes a slow route. The fast one is "
          "the same FP32 graph, compiled to a QNN context binary (runs in fp16 on the NPU).\n"
          "Q: Is the NPU ever faster than the laptop? A: On a heavy model, yes: Real-ESRGAN x4 (294 GMAC per frame) took 294 to 303 ms on the "
          "NPU against about 1.2 s on the laptop CPU, about 4 times faster (17 Nov 15R run, report).\n"
          "Q: How much power does it use? A: Power was not measured, so we make no energy claim.",
    "s10": "These are possibilities, not results: none of these applications is built. What we measured is the backbone.\n"
           "Private: frames never leave the phone. Offline: no network. Real-time: inside a 30 fps budget. Small: the 7.78 MB memory profile.\n"
           "The last tile is our own direction for next semester: checking on the phone whether a video is synthetic, from these feature maps.\n"
           "Q: Can it be small and real-time at once? A: Not yet: the 7.78 MB profile runs at 118.2 ms on this QAIRT. That needs native 16-bit support or fusion.\n"
           "Q: Has any of this been tried with users? A: No. We measured the backbone on the phone; the applications are directions.",
    "s11": "Thank the examiners. Next semester: a HOFAR-style trajectory head on these feature maps. It predicts how the features move "
           "over time; a large prediction error flags motion that breaks physics.\n"
           "One line on latency: fuse the remaining Q-shift ops to get under 25 ms. Then take questions.\n"
           "Appendix: A1 every measurement, A2 method and credits, A3 every frame.\n"
           "Q: Does the detection work? A: It is not built yet; this semester validated the features it will read.",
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
.btn{font-size:24px;line-height:1.2;background:var(--deep);border:2px solid var(--rule);border-radius:var(--r);padding:8px 18px;cursor:pointer;color:var(--steel)}
.btn:hover{border-color:var(--steel)}
.btn.on{border-color:var(--gold);color:#fff;background:#2C3F6B}
.btn:focus-visible{outline:3px solid var(--gold);outline-offset:2px}
input[type=range].rng{-webkit-appearance:none;appearance:none;height:8px;background:var(--deep);border-radius:4px;outline:none;margin:0;cursor:pointer}
input[type=range].rng::-webkit-slider-thumb{-webkit-appearance:none;width:30px;height:30px;border-radius:50%;background:var(--gold);border:4px solid var(--navy)}
input[type=range].rng::-moz-range-thumb{width:24px;height:24px;border-radius:50%;background:var(--gold);border:4px solid var(--navy)}
input[type=range].rng:focus-visible::-webkit-slider-thumb{box-shadow:0 0 0 4px rgba(201,162,39,.5)}
/* scene 2 */
#s2 h2{margin-bottom:30px}
#s2 .row2{display:grid;grid-template-columns:1060px 1fr;gap:70px}
#s2 .wkbar{display:flex;align-items:center;gap:14px;margin-bottom:6px}
#s2 .wkbar .hint{font-size:24px;color:var(--steel);margin-left:12px}
#s2 #wksv{display:block;width:1060px;height:330px}
#s2 .wkcap{font-size:26px;line-height:1.3;color:#fff;min-height:36px;margin:4px 0 18px}
#s2 .wkcap sup{font-size:.62em}
#s2 .sl{display:grid;grid-template-columns:170px 1fr 120px;align-items:center;gap:20px;font-size:26px;color:var(--steel);margin-bottom:16px;transition:opacity .2s}
#s2 .sl b{color:#fff;font-weight:600;text-align:right}
#s2 .sl.off{opacity:.35}
#s2 .cnt{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:24px;margin:10px 0 14px}
#s2 .cnt div{border-top:4px solid var(--rule);padding-top:8px}
#s2 .cnt span{display:block;font-size:24px;color:var(--steel)}
#s2 .cnt b{display:block;font-size:52px;line-height:1.1;font-weight:600;font-stretch:75%;font-variation-settings:"wdth" 75}
#s2 .cnt .att{border-top-color:var(--steel)}#s2 .cnt .wk{border-top-color:var(--gold)}
#s2 .why{margin:0;padding:0;list-style:none}
#s2 .why li{font-size:28px;line-height:1.3;margin-bottom:34px;padding-left:22px;border-left:6px solid var(--rule)}
#s2 .why li b{display:block;font-weight:600;color:#fff;font-size:32px;margin-bottom:4px}
#s2 .why li>span{color:var(--steel)}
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
#s3 .braces{display:block;margin-top:22px}
#s3.go .braces text{animation:fadein .4s ease-out both}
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
#s8 h2{margin-bottom:24px}
#s8 .g8{display:grid;grid-template-columns:1000px 1fr;gap:18px 60px}
#s8 .say{font-size:23px;line-height:1.28;color:var(--steel);margin-bottom:12px}
#s8 .say b{display:block;color:#fff;font-weight:600;font-size:28px;line-height:1.2;margin-bottom:2px}
#s8 .say .an{display:block;margin-top:6px;color:#fff;font-style:normal}
#s8 .trn{display:grid;grid-template-columns:220px 1fr;align-items:center;margin-bottom:12px}
#s8 .trn .tl8{font-size:24px;color:var(--steel);line-height:1.2}
#s8 .tr8{display:flex;height:46px;white-space:nowrap}
#s8 .tr8 span{display:flex;height:100%}
#s8 .tr8 .d{display:block;width:24px;height:100%;background:repeating-linear-gradient(45deg,#3A4E78 0 5px,#5B6F96 5px 8px);
transition:width .7s ease-in-out .5s}
#s8 .tr8 .c{display:block;width:8px;height:100%;background:var(--pho);box-shadow:1px 0 0 var(--pho)}
#s8 .tr8.joined .d{width:0}
#s8 .cap8{font-size:22px;color:var(--steel);margin:2px 0 0 220px}
#s8 .jr{grid-column:1/3}
#s8 .jr svg{display:block}
/* scene 9 */
#s9 h2{margin-bottom:28px}
#s9 table{border-collapse:collapse;width:100%}
#s9 td,#s9 th{text-align:left;font-size:30px;padding:12px 18px 12px 0;border-bottom:1px solid var(--rule);vertical-align:top}
#s9 th{font-size:26px;color:var(--steel);font-weight:400;vertical-align:bottom}
#s9 th b{display:block;color:#fff;font-weight:600;font-size:30px}
#s9 th.spd b{color:var(--phot)}
#s9 td span{display:block;font-size:22px;color:var(--steel)}
#s9 td.v{font-weight:600;font-size:36px;font-stretch:75%;font-variation-settings:"wdth" 75}
#s9 .pill{white-space:nowrap}
#s9 .rl{margin:10px 0 0}
#s9 .low{display:grid;grid-template-columns:1080px 1fr;gap:70px;margin-top:40px}
#s9 .run9 .k,#s9 .top9 .k{font-size:28px;color:var(--steel);margin-bottom:8px}
#s9 .run9 .three{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:36px}
#s9 .run9 .mid{font-size:64px}
#s9 .run9 .sub{font-size:22px;color:var(--steel);margin-top:4px}
#s9 .top9 p{font-size:28px;line-height:1.4;color:var(--steel)}
#s9 .top9 p b{color:#fff;font-weight:600}
/* scene 10 */
#s10 h2{margin-bottom:34px}
#s10 .props{display:grid;grid-template-columns:repeat(4,minmax(0,1fr))}
#s10 .prop{padding:0 34px;border-left:2px solid var(--rule)}
#s10 .prop:first-child{padding-left:0;border-left:0}
#s10 .prop svg{display:block;width:112px;height:112px;margin-bottom:12px}
#s10 .prop b{display:block;font-size:40px;font-weight:600;line-height:1.1}
#s10 .prop span{display:block;font-size:25px;line-height:1.3;color:var(--steel);margin-top:6px}
#s10 .apps{margin-top:46px;display:grid;grid-template-columns:1fr 1fr;gap:20px 60px}
#s10 .apps h3{grid-column:1/3;font-size:30px;font-weight:600;margin:0;color:var(--steel)}
#s10 .app{display:grid;grid-template-columns:76px 1fr;gap:18px;align-items:center}
#s10 .app svg{width:76px;height:76px;display:block}
#s10 .app div{font-size:28px;line-height:1.25}
#s10 .app div span{display:block;font-size:23px;color:var(--steel)}
#s10 .app.ours div{color:var(--gold)}
#s10 .notyet{margin-top:34px;font-size:28px;font-weight:600;border-left:6px solid var(--gold);padding-left:20px}
#s10 .notyet span{font-weight:400;color:var(--steel)}
/* scene 11 */
#s11 .thx{font-size:150px}
#s11 .nx{display:grid;grid-template-columns:600px 1fr;gap:70px;margin-top:56px;align-items:center}
#s11 .nx h3{font-size:30px;font-weight:600;color:var(--gold);margin:0 0 10px}
#s11 .nx p{font-size:32px;line-height:1.35;margin:0 0 16px}
#s11 .nx p.lat{font-size:28px;color:var(--steel)}
#s11 .team{position:absolute;left:120px;right:120px;bottom:72px;display:flex;justify-content:space-between;align-items:flex-end;font-size:30px;line-height:1.4}
#s11 .team b{font-weight:600}
#s11 .team .q{font-size:56px;font-weight:600;color:var(--gold)}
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
@media print{#s3 .sweep{left:110px}#s8 #s8q .d{width:0!important}}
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
  /* scene 9: this run's three numbers */
  $('r9a').innerHTML = S.agree + '/' + n;
  $('r9c').innerHTML = f6(S.cos_min);
  const k9 = $('k9r');
  if (wall || dry) {
    $('r9r').innerHTML = 'not timed'; k9.className = 'pill near'; k9.textContent = 'not graded';
    $('r9rsub').textContent = dry ? 'a dry run has no NPU time' : 'runtime timer unavailable this run';
  } else {
    $('r9r').innerHTML = U(f2(S.npu_mean_ms), 'ms');
    const g = grade(S.within_budget === S.npu_n, S.within_budget >= 0.9 * S.npu_n);
    k9.className = 'pill ' + g; k9.textContent = GWORD[g] + ' vs ' + S.budget_ms.toFixed(1) + ' ms';
    $('r9rsub').textContent = 'mean NPU time per frame, runtime timer';
  }
  const ga = grade(S.agree === n, S.agree >= 0.9 * n), gc = grade(S.cos_min >= 0.9999, S.cos_min >= 0.98);
  $('k9a').className = 'pill ' + ga; $('k9a').textContent = GWORD[ga];
  $('k9c').className = 'pill ' + gc; $('k9c').textContent = GWORD[gc];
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
    ['Laptop FP32 per frame', f2(S.host_mean_ms) + ' ms'],
    ['Model', 'FP32 graph, QNN binary (fp16), ' + (S.model_bytes / 1e6).toFixed(1) + ' MB'],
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

/* ---------- scene 2: attention vs Bi-WKV, an illustration (attention weights are made up) ---------- */
const WK = {mode: 'wkv', q: 5};
function wkDraw() {
  const w = +$('wkw').value / 100, n = 12, x0 = 40, bw = 66, dx = (1060 - 2 * x0 - bw) / (n - 1), y = 262;
  $('wkwv').textContent = w.toFixed(2);
  let s = '';
  for (let g = 0; g < n; g++) {
    if (g === WK.q) continue;
    const cx = x0 + g * dx + bw / 2, qx = x0 + WK.q * dx + bw / 2, dist = Math.abs(WK.q - g);
    const a = WK.mode === 'att' ? 0.25 + 0.5 * Math.abs(Math.sin(g * 1.7 + WK.q)) : Math.exp(-w * (dist - 1));
    const h = 34 + dist * 17;
    s += '<path d="M' + qx.toFixed(1) + ' ' + y + ' Q' + ((qx + cx) / 2).toFixed(1) + ' ' + (y - h * 1.6).toFixed(1) + ' ' + cx.toFixed(1) + ' ' + y +
      '" fill="none" stroke="#C9A227" stroke-width="' + (1 + 8 * a).toFixed(2) + '" opacity="' + (0.15 + 0.85 * a).toFixed(2) + '" stroke-linecap="round"/>';
  }
  for (let g = 0; g < n; g++) {
    const cx = x0 + g * dx, on = g === WK.q;
    s += '<g data-g="' + g + '" style="cursor:pointer"><rect x="' + cx.toFixed(1) + '" y="' + y + '" width="' + bw + '" height="54" rx="6" fill="' +
      (on ? '#C9A227' : '#24365E') + '" stroke="' + (on ? '#C9A227' : '#5B6F96') + '" stroke-width="2"/><text x="' + (cx + bw / 2).toFixed(1) + '" y="' + (y + 36) +
      '" font-size="25" font-weight="600" text-anchor="middle" fill="' + (on ? '#1B2A4A' : '#C9D3E3') + '">p' + g + '</text></g>';
  }
  s += '<text x="0" y="24" font-size="22" fill="#C9D3E3">' + (WK.mode === 'att' ? 'Attention (ViT)' : 'Bi-WKV (RWKV)') + ': arc width = how much p' + WK.q + ' weighs that patch</text>';
  $('wksv').innerHTML = s;
  $('wkcap').innerHTML = WK.mode === 'att' ? 'Every pair gets its own score: N × N comparisons. These weights are made up.'
    : 'Weight = e<sup>−w·(distance−1)</sup>, from two running sums: left to right, then right to left.';
  $('wkdec').classList.toggle('off', WK.mode === 'att');
  $('wkA').classList.toggle('on', WK.mode === 'att'); $('wkW').classList.toggle('on', WK.mode === 'wkv');
  $('wkA').setAttribute('aria-pressed', WK.mode === 'att'); $('wkW').setAttribute('aria-pressed', WK.mode === 'wkv');
}
function wkCost() {
  const r = +$('wkres').value, N = Math.pow(Math.floor(r / 16), 2), F = v => v.toLocaleString('en-US');
  $('wkrv').textContent = r + ' px'; $('wkN').textContent = F(N); $('wkP').textContent = F(N * N); $('wkS').textContent = F(2 * N);
}
/* controls inside a scene never move the slides: no click bubbling, and sliders keep their own keys */
function guard(root) {
  root.querySelectorAll('button,input,svg[data-click]').forEach(el => el.addEventListener('click', e => e.stopPropagation()));
  root.querySelectorAll('input[type=range]').forEach(el => {
    el.addEventListener('keydown', e => { if (e.key !== 'Escape') e.stopPropagation(); else el.blur(); });
    el.addEventListener('pointerup', () => setTimeout(() => el.blur(), 0));   /* after a drag, arrows move slides again */
  });
}
$('wksv').addEventListener('click', e => { const g = e.target.closest('[data-g]'); if (g) { WK.q = +g.dataset.g; wkDraw(); } });
$('wkA').addEventListener('click', e => { WK.mode = 'att'; wkDraw(); e.currentTarget.blur(); });
$('wkW').addEventListener('click', e => { WK.mode = 'wkv'; wkDraw(); e.currentTarget.blur(); });
$('wkw').addEventListener('input', wkDraw);
$('wkres').addEventListener('input', wkCost);
guard($('s2'));
wkDraw(); wkCost();
HOOK.s8 = {step(k) { $('s8q').classList.toggle('joined', k >= 2); }};
"""


def _vec_strip():
    """Scene 3 illustration: 192 numbers as thin bars (values made up, labelled illustration)."""
    bars = []
    for i in range(192):
        h = 18 + 70 * abs(math.sin(i * 1.7) * math.cos(i * 0.31))
        bars.append(f"<rect x='{i * 1.125:.2f}' y='{96 - h:.1f}' width='0.8' height='{h:.1f}' fill='#C9D3E3'/>")
    return f"<svg class='vec' viewBox='0 0 216 96' preserveAspectRatio='none' aria-hidden='true'>{''.join(bars)}</svg>"


def _svg_braces():
    """Scene 3: curly braces under the six stage columns, opening upwards, tip down, label under the tip."""
    W, g = 1680, 22
    cw = (W - 5 * g) / 6
    spans = [(0, 0, "#2E75B6", "#6FA8DC", "Laptop:", ["decode and crop"]),
             (1, 4, "#D9731A", "#F0A060", "Phone NPU:", ["the compiled model (FP32 on the laptop as the reference)"]),
             (5, 5, "#2E75B6", "#6FA8DC", "Laptop:", ["classifier head,", "for both outputs"])]
    y0, h, r = 6, 50, 20
    ym = y0 + h / 2
    out = [f"<svg class='braces' viewBox='0 0 {W} 180' width='{W}' height='180' role='img' "
           f"aria-label='where each step runs: laptop, phone NPU, laptop'>"]
    for i, (a, b, col, tcol, t1, t2) in enumerate(spans):
        x1, x2 = a * (cw + g) + 8, b * (cw + g) + cw - 8
        m = (x1 + x2) / 2
        d = (f"M{x1:.1f},{y0} Q{x1:.1f},{ym} {x1 + r:.1f},{ym} L{m - r:.1f},{ym} Q{m:.1f},{ym} {m:.1f},{y0 + h} "
             f"Q{m:.1f},{ym} {m + r:.1f},{ym} L{x2 - r:.1f},{ym} Q{x2:.1f},{ym} {x2:.1f},{y0}")
        dl = 0.1 + 0.35 * i
        out.append(f"<path class='draw1' pathLength='1' d='{d}' fill='none' stroke='{col}' stroke-width='5' stroke-linecap='round' "
                   f"stroke-linejoin='round' style='animation-delay:{dl:.2f}s'/>")
        out.append(f"<text x='{m:.1f}' y='{y0 + h + 38}' font-size='28' font-weight='600' text-anchor='middle' fill='{tcol}' "
                   f"style='animation-delay:{dl + .45:.2f}s'>{t1}</text>")
        for k, line in enumerate(t2):
            out.append(f"<text x='{m:.1f}' y='{y0 + h + 72 + 32 * k}' font-size='26' text-anchor='middle' fill='#FFFFFF' "
                       f"style='animation-delay:{dl + .45:.2f}s'>{line}</text>")
    return "".join(out) + "</svg>"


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


def _svg_ms():
    """Scene 8: ms per frame on the phone (report), one bar per variant; step 1 splits the FP32 bar into launches
    and maths, step 2 adds the QNN binary row. Gold = 33.3 ms frame, dashed = 25 ms target."""
    # every label has a fixed slot sized for wide fallback fonts (DejaVu Sans) and a data-max the JS enforces
    W, l, r, top, rh, gap = 1000, 330, 130, 46, 50, 14
    xmax = 130.0
    X = lambda v: l + (W - l - r) * v / xmax  # noqa: E731
    rows = [(["FP32, SNPE"], RP["lat_cumsum_snpe"], None), (["naive INT8, SNPE"], RP["int8_ms"], None),
            (["mixed INT16/INT8, SNPE"], RP["mixed_ms"], None), (["FP32 graph,", "one QNN binary (fp16)"], RP["lat_qnn"], 2)]
    H = top + len(rows) * (rh + gap) + 28
    y_of = lambda i: top + i * (rh + gap)  # noqa: E731
    g = [f"<svg viewBox='0 0 {W} {H}' width='{W}' height='{H}' role='img' aria-label='ms per frame on the phone, report numbers'>",
         "<defs><pattern id='h8' width='8' height='8' patternUnits='userSpaceOnUse' patternTransform='rotate(45)'>"
         "<rect width='8' height='8' fill='#3A4E78'/><rect width='3' height='8' fill='#6F86B0'/></pattern></defs>",
         f"<text x='0' y='24' font-size='23' fill='#C9D3E3' data-max='{W}'>ms per frame on the phone, cumsum graph (report)</text>"]
    for i, (lab, v, st) in enumerate(rows):
        y, fv = y_of(i), float(v)
        a = f" data-step='{st}'" if st else ""
        vx = max(X(fv), X(33.3)) + 12  # value label clear of the reference lines
        if len(lab) == 1:
            name = f"<text x='0' y='{y + 33}' font-size='22' fill='#FFFFFF' data-max='{l - 12}'>{lab[0]}</text>"
        else:
            name = "".join(f"<text x='0' y='{y + 21 + 25 * k}' font-size='21' fill='#FFFFFF' data-max='{l - 12}'>{s}</text>"
                           for k, s in enumerate(lab))
        g.append(f"<g{a}>{name}<rect x='{l}' y='{y}' width='{X(fv) - l:.1f}' height='{rh}' rx='3' fill='#D9731A'/>"
                 f"<text x='{vx:.1f}' y='{y + 35}' font-size='28' font-weight='600' fill='#FFFFFF' data-max='{W - vx:.0f}'>{v} ms</text></g>")
    # step 1: the FP32 bar is mostly launches
    y, dm, x64 = y_of(0), float(RP["dispatch_ms"]), X(float(RP["lat_cumsum_snpe"]))
    g.append(f"<g data-step='1'><rect x='{l}' y='{y}' width='{X(dm) - l:.1f}' height='{rh}' rx='3' fill='url(#h8)'/>"
             f"<text x='{l + 10}' y='{y + 33}' font-size='22' font-weight='600' fill='#FFFFFF' data-max='{X(dm) - l - 20:.0f}'>launches</text>"
             f"<text x='{(X(dm) + x64) / 2:.1f}' y='{y + 32}' font-size='19' font-weight='600' text-anchor='middle' fill='#1B2A4A' "
             f"data-max='{x64 - X(dm) - 8:.0f}'>maths</text></g>")
    yb = top + len(rows) * (rh + gap) - gap
    g.append(f"<line x1='{X(33.3):.1f}' y1='{top - 8}' x2='{X(33.3):.1f}' y2='{yb + 6}' stroke='#C9A227' stroke-width='4'/>"
             f"<line x1='{X(25):.1f}' y1='{top - 8}' x2='{X(25):.1f}' y2='{yb + 6}' stroke='#FFFFFF' stroke-width='2.5' stroke-dasharray='8 7'/>"
             f"<text x='{X(33.3) + 8:.1f}' y='{yb + 26}' font-size='21' font-weight='600' fill='#C9A227'>33.3 ms frame</text>"
             f"<text x='{X(25) - 8:.1f}' y='{yb + 26}' font-size='21' text-anchor='end' fill='#FFFFFF'>25 ms target</text>")
    return "".join(g) + "</svg>"


def _svg_journey():
    """Scene 8 step 3: report latencies 521.0 -> 64.5 -> 26.7 ms on a log axis, with the 25 ms target and the 33.3 ms line."""
    W, H, l, r, y = 1680, 200, 40, 60, 118
    lo, hi = math.log10(10), math.log10(700)
    X = lambda v: l + (W - l - r) * (math.log10(v) - lo) / (hi - lo)  # noqa: E731
    pts = [(float(RP["lat_unrolled"]), RP["lat_unrolled"], f"original graph, {RP['ops_unrolled']} ops"),
           (float(RP["lat_cumsum_snpe"]), RP["lat_cumsum_snpe"], f"cumsum rewrite, {RP['ops_cumsum']} ops, bit-exact"),
           (float(RP["lat_qnn"]), RP["lat_qnn"], "one QNN binary (fp16)")]
    g = [f"<svg viewBox='0 0 {W} {H}' width='{W}' height='{H}' role='img' aria-label='latency journey, report numbers, log scale'>",
         f"<text x='0' y='22' font-size='23' fill='#C9D3E3'>The journey: ms per frame on the phone (report; log scale)</text>",
         f"<line x1='{l}' y1='{y}' x2='{W - r}' y2='{y}' stroke='#3A4E78' stroke-width='6' stroke-linecap='round'/>"]
    for v in (10, 100):
        g.append(f"<line x1='{X(v):.1f}' y1='{y - 10}' x2='{X(v):.1f}' y2='{y + 10}' stroke='#5B6F96' stroke-width='2'/>"
                 f"<text x='{X(v):.1f}' y='{y + 72}' font-size='20' text-anchor='middle' fill='#8C9BB8'>{v} ms</text>")
    g.append(f"<line x1='{X(25):.1f}' y1='{y - 18}' x2='{X(25):.1f}' y2='{y + 30}' stroke='#FFFFFF' stroke-width='2.5' stroke-dasharray='7 6'/>"
             f"<text x='{X(25) - 8:.1f}' y='{y + 52}' font-size='21' text-anchor='end' fill='#FFFFFF'>25 ms target</text>"
             f"<line x1='{X(33.3):.1f}' y1='{y - 18}' x2='{X(33.3):.1f}' y2='{y + 30}' stroke='#C9A227' stroke-width='4'/>"
             f"<text x='{X(33.3) + 8:.1f}' y='{y + 52}' font-size='21' font-weight='600' fill='#C9A227'>33.3 ms frame</text>")
    for (a, _, _), (b, _, _) in zip(pts, pts[1:]):
        g.append(f"<line x1='{X(a) - 22:.1f}' y1='{y}' x2='{X(b) + 30:.1f}' y2='{y}' stroke='#D9731A' stroke-width='6'/>"
                 f"<path d='M{X(b) + 18:.1f},{y - 12} L{X(b) + 34:.1f},{y} L{X(b) + 18:.1f},{y + 12}' fill='none' stroke='#D9731A' "
                 f"stroke-width='5' transform='rotate(180 {X(b) + 26:.1f} {y})'/>")
    # labels never share space: 26.7 extends left of its dot, 64.5 right of its dot, 521.0 is centred; each has a slot (data-max)
    x0, x1, x2 = X(pts[2][0]), X(pts[1][0]), X(pts[0][0])
    half = min(W - x2, 250) - 4  # the 521.0 label is centred and may use this much either side
    slots = [("middle", x2, 2 * half),
             ("start", x1 - 14, (x2 - half) - (x1 - 14) - 24),
             ("end", x0 + 14, x0 + 14 - l)]
    for k, (v, s, lab) in enumerate(pts):
        anchor, tx, mx = slots[k]
        g.append(f"<circle cx='{X(v):.1f}' cy='{y}' r='14' fill='{'#D9731A' if k == 2 else '#1B2A4A'}' stroke='#D9731A' stroke-width='5'/>"
                 f"<text x='{tx:.1f}' y='{y - 52}' font-size='34' font-weight='600' text-anchor='{anchor}' fill='#FFFFFF' data-max='{mx:.0f}'>{s} ms</text>"
                 f"<text x='{tx:.1f}' y='{y - 26}' font-size='21' text-anchor='{anchor}' fill='#C9D3E3' data-max='{mx:.0f}'>{lab}</text>")
    return "".join(g) + "</svg>"


def _train(n=24):
    return "".join("<span><i class='d'></i><i class='c'></i></span>" for _ in range(n))


ICON = "fill='none' stroke='#C9D3E3' stroke-width='5' stroke-linecap='round' stroke-linejoin='round'"
GOLD = "fill='none' stroke='#C9A227' stroke-width='5' stroke-linecap='round' stroke-linejoin='round'"


def _icons():
    """Scene 10 icons, inline SVG strokes (no icon font)."""
    v = "viewBox='0 0 112 112' aria-hidden='true'"
    return {
        "private": f"<svg {v}><rect x='30' y='8' width='52' height='96' rx='10' {ICON}/><rect x='42' y='54' width='28' height='22' rx='3' {GOLD}/>"
                   f"<path d='M47 54 v-8 a9 9 0 0 1 18 0 v8' {GOLD}/><line x1='50' y1='94' x2='62' y2='94' {ICON}/></svg>",
        "offline": f"<svg {v}><path d='M22 86 v-10 M40 86 v-24 M58 86 v-38 M76 86 v-54' {ICON}/><line x1='16' y1='22' x2='96' y2='98' {GOLD}/></svg>",
        "realtime": f"<svg {v}><circle cx='56' cy='62' r='38' {ICON}/><line x1='46' y1='12' x2='66' y2='12' {ICON}/><line x1='56' y1='12' x2='56' y2='24' {ICON}/>"
                    f"<path d='M56 62 L56 36' {GOLD}/><path d='M56 62 L76 74' {GOLD}/></svg>",
        "small": f"<svg {v}><rect x='14' y='22' width='84' height='68' rx='8' {ICON}/><rect x='40' y='42' width='32' height='28' rx='4' {GOLD}/>"
                 f"<path d='M26 34 l10 10 M86 34 l-10 10 M26 78 l10 -10 M86 78 l-10 -10' {GOLD}/></svg>",
        "camera": f"<svg {v}><path d='M14 38 h22 l8 -12 h24 l8 12 h22 v52 h-84 z' {ICON}/><circle cx='56' cy='63' r='17' {GOLD}/></svg>",
        "access": f"<svg {v}><path d='M8 56 Q56 10 104 56 Q56 102 8 56 z' {ICON}/><circle cx='56' cy='56' r='14' {GOLD}/></svg>",
        "field": f"<svg {v}><path d='M56 100 V54' {ICON}/><path d='M56 60 C24 58 16 34 22 14 C50 16 60 34 56 60 z' {GOLD}/>"
                 f"<path d='M56 74 C80 72 90 56 88 40 C68 40 56 54 56 74 z' {ICON}/></svg>",
        "synth": f"<svg {v}><rect x='10' y='22' width='92' height='68' rx='6' {ICON}/><path d='M10 36 h92 M10 76 h92' {ICON}/>"
                 f"<path d='M46 50 a10 10 0 1 1 14 9 c-4 2 -4 4 -4 7' {GOLD}/><circle cx='56' cy='71' r='1.5' {GOLD}/></svg>",
    }


def _svg_next():
    """Scene 11: the trajectory-head idea, no numbers: feature maps over time, a prediction, and the error that flags odd motion."""
    W, H = 600, 300
    cell = lambda x, y, c: f"<rect x='{x}' y='{y}' width='120' height='120' rx='6' fill='#24365E' stroke='{c}' stroke-width='4'/>"  # noqa: E731
    g = [f"<svg viewBox='0 0 {W} {H}' width='{W}' height='{H}' role='img' aria-label='illustration of the trajectory head idea'>",
         cell(10, 40, "#5B6F96"), cell(170, 40, "#5B6F96"), cell(400, 40, "#C9A227"),
         "<path d='M52 100 C70 80 90 88 104 70' fill='none' stroke='#C9D3E3' stroke-width='5' stroke-linecap='round'/>",
         "<path d='M212 96 C230 76 250 84 264 64' fill='none' stroke='#C9D3E3' stroke-width='5' stroke-linecap='round'/>",
         "<path d='M442 92 C460 72 480 80 494 60' fill='none' stroke='#C9A227' stroke-width='5' stroke-linecap='round' stroke-dasharray='9 8'/>",
         "<path d='M300 100 h80' stroke='#C9A227' stroke-width='5'/><path d='M370 88 l14 12 l-14 12' fill='none' stroke='#C9A227' stroke-width='5'/>",
         "<text x='70' y='196' font-size='24' text-anchor='middle' fill='#C9D3E3'>before</text>",
         "<text x='230' y='196' font-size='24' text-anchor='middle' fill='#C9D3E3'>now</text>",
         "<text x='460' y='196' font-size='24' font-weight='600' text-anchor='middle' fill='#C9A227'>predicted next</text>",
         "<text x='300' y='262' font-size='24' text-anchor='middle' fill='#FFFFFF'>far from what happens: motion that breaks physics</text>",
         "<text x='300' y='292' font-size='20' text-anchor='middle' fill='#C9D3E3'>Illustration of the idea; not built yet.</text>"]
    return "".join(g) + "</svg>"


def bodies(hy):
    """Scene bodies keyed by scene id. hy = deck_page._hy (keeps hyphenated words whole in display text)."""
    rp = RP
    ic = _icons()
    return {
        "s2": f"""<h2>Why {hy('Vision-RWKV')}: patches mixed in linear time</h2>
<div class='row2'><div class='wk'>
<div class='wkbar'><button id='wkA' class='btn' aria-pressed='false'>Attention (ViT)</button><button id='wkW' class='btn on' aria-pressed='true'>{hy('Bi-WKV')} (RWKV)</button>
<span class='hint'>Click a patch to make it the query</span></div>
<svg id='wksv' viewBox='0 0 1060 330' role='img' aria-label='illustration: how the query patch weighs the other patches'></svg>
<p id='wkcap' class='wkcap'></p>
<div id='wkdec' class='sl'><span>Decay w</span><input id='wkw' class='rng' type='range' min='0' max='80' step='1' value='35' aria-label='decay w'><b id='wkwv'>0.35</b></div>
<div class='sl'><span>Image side</span><input id='wkres' class='rng' type='range' min='224' max='1024' step='32' value='224' aria-label='image side in pixels'><b id='wkrv'>224 px</b></div>
<div class='cnt'><div><span>Patches N</span><b id='wkN'>196</b></div><div class='att'><span>Attention pairs, N²</span><b id='wkP'>38,416</b></div>
<div class='wk'><span>Bi-WKV steps, 2N</span><b id='wkS'>392</b></div></div>
<p class='illu'><b>Illustration.</b> The attention weights are made up; the {hy('Bi-WKV')} weights follow the decay formula. Patches are 16 × 16 pixels.</p>
</div>
<ul class='why'>
<li><b>Linear cost</b><span>Running sums pass a summary from patch to patch: the work grows with N, not N².</span></li>
<li><b>A phone NPU wants integers</b><span>INT8 and INT16 arithmetic, not 32-bit floats.</span></li>
<li><b>But naive quantization breaks RWKV</b><span>The recurrent state amplifies rounding error; RWKVQuant reports the same for the RWKV family.</span></li>
</ul></div>""",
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
{_svg_braces()}""",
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
        "s8": f"""<h2>Latency: dispatch, not compute</h2>
<div class='g8'>
<div>{_svg_ms()}</div>
<div><p class='say'><b>Quantized, still slow</b>Naive INT8 ran {rp['int8_ms']} ms against {rp['lat_cumsum_snpe']} ms for FP32: four times fewer bits
saved at most {rp['int8_saved']}. The mixed INT16/INT8 model was even slower (report).</p>
<p class='say' data-step='1'><b>The diagnosis: dispatch-bound</b>SNPE launches the {rp['ops_cumsum']} ops one at a time, about {rp['dispatch_us']} µs each:
about {rp['dispatch_ms']} of the {rp['lat_cumsum_snpe']} ms is launching, not maths (report).
<i class='an'>Like a checkout where each item takes a second to scan and three to hand over.</i></p></div>
<div data-step='1'>
<div class='trn'><div class='tl8'>SNPE: one launch per op</div><div class='tr8'>{_train()}</div></div>
<div class='trn' data-step='2'><div class='tl8'>QNN binary: one NPU job</div><div id='s8q' class='tr8'>{_train()}</div></div>
<p class='cap8'><b class='illu'>Illustration</b>: 24 of the {rp['ops_cumsum']} ops, to scale with the report averages. Hatched: launch; orange: maths.</p></div>
<div data-step='2'><p class='say'><b>The fix: one NPU job</b>The same FP32 graph, compiled ahead of time to a QNN context binary for the
SM8845 NPU (runs in fp16 on the NPU): the whole graph is one job. {rp['lat_qnn']} ms, outputs byte-identical to SNPE FP32 on
{rp['same_class']} frames (report).</p></div>
<div class='jr' data-step='3'>{_svg_journey()}
<p class='say' style='color:#F0A060;font-size:28px;font-weight:600;margin:0'>A near miss: {rp['lat_qnn']} ms is {rp['over']} over the 25 ms target, inside the 33.3 ms frame (report).</p></div>
</div>""",
        "s9": f"""<h2>Results: accuracy passed, memory beat its target, latency is a near miss</h2>
<table>
<tr><th>Gate</th><th>Target</th><th class='spd'><b>Speed profile</b>QNN context binary, fp16</th><th><b>Memory profile</b>mixed INT16/INT8</th><th>Result</th></tr>
<tr><td>Accuracy<span>feature cosine vs FP32</span></td><td>≥ {rp['target_cos']}</td><td class='v'>{rp['qnn_cos']}</td><td class='v'>{rp['mixed_cos']}</td>
<td><span class='pill ok'>pass</span></td></tr>
<tr><td>Memory<span>model on the phone</span></td><td>{rp['target_size']} smaller<span>than {rp['fp32_mb']} MB FP32</span></td><td class='v'>{rp['qnn_mb']} MB</td>
<td class='v'>{rp['mixed_mb']} MB<span>{rp['mem_cut']} smaller</span></td><td><span class='pill ok'>exceeded</span></td></tr>
<tr><td>Latency<span>ms per frame</span></td><td>≤ {rp['target_ms']} ms</td><td class='v'>{rp['lat_qnn']} ms<span>{rp['over']} over the target</span></td>
<td class='v'>{rp['mixed_ms']} ms</td><td><span class='pill near'>near miss</span></td></tr>
</table>
<p class='rlab rl'>Report numbers ({rp['src_report']}). Speed profile: the same FP32 graph, compiled to a QNN context binary (runs in fp16
on the NPU). Accuracy holds on both profiles; memory is met by the memory profile, latency judged on the speed profile.</p>
<div class='low'>
<div class='run9'><div class='k'>This run, on the phone (<span data-v='clip'></span>)</div><div class='three'>
<div><span id='k9a' class='pill'></span><div id='r9a' class='mid fit'></div><div class='sub'>frames with the same top-1 class</div></div>
<div><span id='k9c' class='pill'></span><div id='r9c' class='mid fit'></div><div class='sub'>worst-frame feature cosine</div></div>
<div><span id='k9r' class='pill'></span><div id='r9r' class='mid fit'></div><div id='r9rsub' class='sub'></div></div></div></div>
<div class='top9'><div class='k'>Top-1, 50-frame benchmark (report)</div>
<p><b>{rp['top1']}</b> ImageNet frames correct on the phone, the same class as the laptop on <b>{rp['same_class']}</b>.</p></div>
</div>""",
        "s10": f"""<h2>Impact: what this could enable</h2>
<div class='props'>
<div class='prop'>{ic['private']}<b>Private</b><span>Frames never leave the phone.</span></div>
<div class='prop'>{ic['offline']}<b>Offline</b><span>Works with no network at all.</span></div>
<div class='prop'>{ic['realtime']}<b>Real-time</b><span>Inside a 30 fps frame budget.</span></div>
<div class='prop'>{ic['small']}<b>Small</b><span>A {rp['mixed_mb']} MB memory profile (report), for lower-end phones.</span></div>
</div>
<div class='apps'><h3>Possible uses</h3>
<div class='app'>{ic['camera']}<div>Video understanding in camera apps<span>labels and features computed on the device</span></div></div>
<div class='app'>{ic['access']}<div>Accessibility<span>describing scenes for people with low vision</span></div></div>
<div class='app'>{ic['field']}<div>Wildlife and field monitoring<span>where there is no connectivity</span></div></div>
<div class='app ours'>{ic['synth']}<div>Is this video synthetic?<span>checked on the phone from these feature maps: our next-semester direction</span></div></div>
</div>
<p class='notyet'>None of these applications is built yet. <span>What we measured is the backbone running on the phone.</span></p>""",
        "s11": f"""<h1 class='thx'>Thank you</h1>
<div class='nx'><div>{_svg_next()}</div>
<div><h3>Next semester</h3>
<p>A {hy('HOFAR-style')} trajectory head on these feature maps: it predicts how the features move over time, and a large prediction error
flags motion that breaks physics.</p>
<p class='lat'>Latency: fuse the remaining {hy('Q-shift')} ops to get under the latency target.</p></div></div>
<div class='team'><div><b>Lakshit Tanwar and Aditya Pradhan</b><br>Code: github.com/MagnumSolis/rwkv-edge</div><div class='q'>Questions?</div></div>""",
        "sA1": """<h2>Every number of this run</h2><div id='a1kv' class='kv'></div>""",
        "sA3": """<h2>Every frame of this run: click one to open it in the player</h2><div id='a3strip' class='strip'></div>""",
    }
