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
SECS = {"s1": 30, "s2": 55, "s3": 45, "sP": 30, "s4": 30, "s5": 60, "s6": 50, "s7": 50, "s8": 60, "s9": 45,
        "s10": 40, "s11": 30, "sA1": 0, "sA2": 0, "sA3": 0}
NOTES = {
    "s1": "We put Vision-RWKV on the Hexagon NPU of a OnePlus 15R and checked it frame by frame against the laptop.\n"
          "Colours: blue is the laptop reference, orange is the phone. The gold line is 33.3 ms, one frame at 30 fps.\n"
          "Q: Is this run live? A: The badge says LIVE only for a run made today; otherwise SAVED RUN and its date.",
    "s2": "The timelapse plays by itself: the image grows from 224 to 1024 pixels a side, so the patches go from 196 to 4,096.\n"
          "Attention compares every pair of patches, quadratic: about 16.8 million pairs at 1024 px. Vision-RWKV sweeps them once each way, "
          "linear: 8,192 steps. Watch the attention curve pull away. The curves are the cost formulas: an illustration, not measurements.\n"
          "Press r to replay, or drag the slider to scrub.\n"
          "Right side: linear cost; a phone NPU wants integers; but naive post-training quantization breaks RWKV (RWKVQuant).\n"
          "Q: Why not a Transformer? A: Attention's cost grows with the square of the patch count; at higher resolutions that dominates.\n"
          "Q: How does a scan mix patches without pairs? A: Two running sums, one left to right and one right to left; each patch reads "
          "them with a decay by distance, so far patches count less.",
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
    "s8": "The problem: naive INT8 ran 56.8 ms against 64.5 ms for FP32 on SNPE: four times fewer bits, only about 12% faster. "
          "(The mixed INT16/INT8 model was slower still: 118.2 ms.)\n"
          "Press right, the finding: SNPE launches the 2,288 ops one at a time, about 21 microseconds each, so about 48 of the 64.5 ms is "
          "launching, not maths. Dispatch-bound, not compute-bound: a checkout where each item is quick to scan but slow to hand over.\n"
          "Press right, the fix: the split bar collapses into one block. One QNN binary runs the whole graph as one NPU job: 26.7 ms. "
          "A near miss: about 7% over the 25 ms target, inside the gold 33.3 ms frame.\n"
          "Q: How did you get from the original model to 64.5 ms? A: The cumsum rewrite: 23,007 ops became 2,288, bit-exact, and "
          "521.0 ms became 64.5 ms (report). The full journey is 521.0 to 64.5 to 26.7 ms.\n"
          "Q: What exactly is the QNN binary? A: The same FP32 graph, compiled to a QNN context binary (runs in fp16 on the NPU); outputs "
          "byte-identical to SNPE FP32 on 50/50 frames (report).\n"
          "Q: Why did quantization not help speed? A: The time went to launches, not arithmetic; fewer bits do not reduce the number of launches.\n"
          "Q: Why not under 25 ms? A: About 900 Q-shift ops remain; fusing them is next semester's latency step.\n"
          "Q: Is it FP32 or fp16? A: Same FP32 graph; the QNN compiler runs it in fp16 on the NPU; outputs byte-identical to SNPE FP32 "
          "on 50/50 frames (report).",
    "s9": "Three results, left to right: accuracy passed (0.9968 at the lowest), memory beat its target (7.78 MB, 85% smaller), "
          "latency is a near miss (26.7 ms, about 7% over 25 ms). Then the quiet line: this run's three numbers, live on the phone.\n"
          "Two profiles behind these (report): the speed profile is the same FP32 graph, compiled to a QNN context binary (runs in fp16 on "
          "the NPU): 26.7 ms, 26.7 MB, cosine 0.999995. The memory profile is mixed INT16/INT8: 118.2 ms, 7.78 MB, cosine 0.9968.\n"
          "Q: How accurate is it as a classifier? A: Top-1 on the phone was 33/50 ImageNet frames correct, the same class as the laptop on "
          "50/50 (report, 50-frame benchmark).\n"
          "Q: Why two profiles? A: This QAIRT has no native 16-bit NPU path, so the small mixed model takes a slow route. The fast one is "
          "the same FP32 graph, compiled to a QNN context binary (runs in fp16 on the NPU).\n"
          "Q: Is the NPU ever faster than the laptop? A: On a heavy model, yes: Real-ESRGAN x4 (294 GMAC per frame) took 294 to 303 ms on the "
          "NPU against about 1.2 s on the laptop CPU, about 4 times faster (17 Nov 15R run, report).\n"
          "Q: How much power does it use? A: Power was not measured, so we make no energy claim.",
    "s10": "These are possibilities, not results: none of these applications is built. What we measured is the backbone.\n"
           "Private: frames never leave the phone. Offline: no network. Real-time: inside a 30 fps budget. Small: the 7.78 MB memory profile.\n"
           "The last tile is our own direction for next semester: checking on the phone whether a video is synthetic, from these feature maps.\n"
           "Q: Can it be small and real-time at once? A: Not yet: the 7.78 MB profile runs at 118.2 ms on this QAIRT. That needs native 16-bit support or fusion.\n"
           "Q: Has any of this been tried with users? A: No. We measured the backbone on the phone; the applications are directions.\n"
           "Q: What's next? A: A HOFAR-style trajectory head on these feature maps: it predicts how the features move over time, and a "
           "large prediction error flags motion that breaks physics. And fusing the remaining Q-shift ops to get under 25 ms.",
    "s11": "Thank the examiners, then one line on what is next: a HOFAR-style trajectory head on these feature maps, which predicts how "
           "the features move over time so a large prediction error flags motion that breaks physics; and fusing the Q-shift ops to get "
           "under 25 ms. Then take questions.\n"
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
#s2 .row2{display:grid;grid-template-columns:1260px 1fr;gap:60px}
#s2 .txv{display:grid;grid-template-columns:440px 780px;gap:40px;align-items:start}
#s2 .txstage{width:440px;height:440px;display:flex;align-items:flex-end;justify-content:flex-start}
#s2 .txbox{position:relative;flex:none;overflow:hidden;border-radius:4px;background:var(--deep);outline:3px solid var(--rule)}
#s2 .txbox img{width:100%;height:100%;display:block;object-fit:cover}
#s2 .txgrid{position:absolute;inset:0;background-image:linear-gradient(rgba(255,255,255,.6) 1px,transparent 1px),
linear-gradient(90deg,rgba(255,255,255,.6) 1px,transparent 1px)}
#s2 .txside{font-size:26px;color:#fff;margin-top:14px;white-space:nowrap}
#s2 #txsv{display:block}
#s2 .sl{display:grid;grid-template-columns:170px 1fr 120px;align-items:center;gap:20px;font-size:26px;color:var(--steel);margin-bottom:14px}
#s2 .sl b{color:#fff;font-weight:600;text-align:right}
#s2 .cnt{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:24px;margin:10px 0 14px}
#s2 .cnt div{border-top:4px solid var(--rule);padding-top:8px}
#s2 .cnt span{display:block;font-size:24px;color:var(--steel)}
#s2 .cnt b{display:block;font-size:52px;line-height:1.1;font-weight:600;font-stretch:75%;font-variation-settings:"wdth" 75}
#s2 .cnt .att{border-top-color:var(--steel)}#s2 .cnt .wk{border-top-color:var(--gold)}
#s2 .why{margin:0;padding:0;list-style:none}
#s2 .why li{font-size:25px;line-height:1.3;margin-bottom:30px;padding-left:20px;border-left:6px solid var(--rule)}
#s2 .why li b{display:block;font-weight:600;color:#fff;font-size:29px;margin-bottom:4px}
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
#s8{--ms:19px}
#s8 h2{margin-bottom:22px}
#s8 .ax{font-size:24px;color:var(--steel);margin-bottom:16px}
#s8 .bx{margin-bottom:46px}
#s8 .br{display:grid;grid-template-columns:250px 1fr;align-items:center;margin-bottom:12px}
#s8 .lb{font-size:26px;line-height:1.15}
#s8 .trk{position:relative;display:flex;align-items:center;height:58px}
#s8 .bar{display:block;flex:none;height:58px;background:var(--pho);overflow:hidden;white-space:nowrap}
#s8 .bar em{display:block;font-style:normal;font-size:24px;font-weight:600;line-height:58px;padding:0 14px;overflow:hidden;text-overflow:ellipsis}
#s8 .hat{background:repeating-linear-gradient(45deg,#3A4E78 0 6px,#5B6F96 6px 10px);color:#fff}
#s8 .mth em{color:var(--navy)}
#s8 .val{margin-left:16px;font-size:32px;font-weight:600;white-space:nowrap}
#s8 .msg{font-size:28px;line-height:1.3;color:var(--steel)}
#s8 .hd{font-size:40px;line-height:1.15;font-weight:600;color:var(--gold);margin:6px 0 4px}
#s8 .hd2{font-size:32px;line-height:1.2;font-weight:600;margin-top:60px}
#s8 .nm{color:var(--phot);font-weight:600}
#s8c{display:flex;height:58px}
#s8c .bar{transition:width .9s ease-in-out .35s}
#s8c.joined .hat{width:0!important}
#s8c.joined .mth{width:calc(26.7 * var(--ms))!important}
#s8 .ref{position:absolute;top:-12px;bottom:-12px;width:0}
#s8 .r25{left:calc(25 * var(--ms));border-left:3px dashed #fff}
#s8 .r33{left:calc(33.3 * var(--ms));border-left:4px solid var(--gold)}
#s8 .rl{position:absolute;top:72px;font-size:22px;white-space:nowrap}
#s8 .r25l{right:calc(100% - 25 * var(--ms) + 10px)}
#s8 .r33l{left:calc(33.3 * var(--ms) + 12px);color:var(--gold);font-weight:600}
#s8 .v27{position:absolute;left:calc(33.3 * var(--ms) + 24px);margin:0;opacity:0;transition:opacity .4s ease-out 1.1s}
#s8c.joined~.v27{opacity:1}
/* scene 9 */
#s9 h2{margin-bottom:80px}
#s9 .res{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:90px}
#s9 .rb{border-top:4px solid var(--rule);padding-top:22px;min-width:0}
#s9 .gt{display:flex;justify-content:space-between;align-items:center;font-size:36px;font-weight:600}
#s9 .pill{white-space:nowrap}
#s9 .big{margin:30px 0 18px;white-space:nowrap}
#s9 .one{font-size:28px;line-height:1.3;color:#fff}
#s9 .tg{font-size:25px;color:var(--steel);margin-top:10px}
#s9 .run9{margin-top:110px;font-size:28px;color:var(--steel)}
#s9 .run9 b{color:#fff;font-weight:600;white-space:nowrap}
#s9 .run9 .pill{font-size:22px;margin-left:6px;vertical-align:2px}
#s9 .src9{margin-top:14px}
#s9 .run9 b.bad9{color:#E8807F}
#sA1 .a1r{margin-top:34px;font-size:24px;line-height:1.45;color:var(--steel)}
#sA1 .a1r b{color:#fff;font-weight:600}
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
#s11 .end{position:absolute;left:120px;right:120px;top:50%;transform:translateY(-50%);text-align:center}
#s11 .thx{font-size:190px}
#s11 .rule{display:block;width:140px;height:5px;background:var(--gold);margin:44px auto 40px;border-radius:3px}
#s11 .who{font-size:46px;font-weight:600}
#s11 .repo{font-size:34px;color:var(--steel);margin-top:16px}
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
@media print{#s3 .sweep{left:110px}#s8c .hat{width:0!important}#s8c .mth{width:calc(26.7 * var(--ms))!important}#s8 .v27{opacity:1!important}}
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
    $('r9r').innerHTML = 'not timed'; k9.className = 'pill near'; k9.textContent = dry ? 'dry run' : 'timer unavailable';
  } else {
    $('r9r').innerHTML = f2(S.npu_mean_ms) + ' ms';
    const g = grade(S.within_budget === S.npu_n, S.within_budget >= 0.9 * S.npu_n);
    k9.className = 'pill ' + g; k9.textContent = GWORD[g] + ' vs ' + S.budget_ms.toFixed(1) + ' ms';
  }
  $('r9a').classList.toggle('bad9', S.agree !== n);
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

/* ---------- scene 2: timelapse, image side 224 -> 1024 px; an illustration of the cost formulas ---------- */
const TX = {raf: 0, side: 1024};
const TXG = $('txsv').dataset.geo.split(',').map(Number);   /* W, H, l, r, t, b, xmax, ymax */
function txXY(N, v) {
  const [W, H, l, r, t, b, xmax, ymax] = TXG;
  return [l + (W - l - r) * N / xmax, t + (H - t - b) * (1 - Math.min(v, ymax) / ymax)];
}
function txSet(side) {
  side = Math.max(224, Math.min(1024, side)); TX.side = side;
  const n = Math.floor(side / 16), N = n * n, F = v => v.toLocaleString('en-US');
  const px = 440 * (0.35 + 0.65 * (side - 224) / 800), box = $('txbox');
  box.style.width = box.style.height = px.toFixed(1) + 'px';
  $('txgrid').style.backgroundSize = (px / n).toFixed(3) + 'px ' + (px / n).toFixed(3) + 'px';
  $('txside').textContent = 'image side: ' + Math.round(side) + ' px, ' + n + ' × ' + n + ' patches';
  $('txN').textContent = F(N); $('txP').textContent = F(N * N); $('txS').textContent = F(2 * N);
  $('txres').value = side; $('txrv').textContent = Math.round(side) + ' px';
  /* curves: relative cost against patches, 1x at 196 patches; continuous in the side so they draw smoothly */
  const q = [], li = [];
  for (let s = 224; ; s = Math.min(side, s + 8)) {
    const Nc = (s / 16) * (s / 16), a = txXY(Nc, (Nc / 196) * (Nc / 196)), c = txXY(Nc, Nc / 196);
    q.push(a[0].toFixed(1) + ',' + a[1].toFixed(1)); li.push(c[0].toFixed(1) + ',' + c[1].toFixed(1));
    if (s >= side) break;
  }
  $('txq').setAttribute('points', q.join(' ')); $('txl').setAttribute('points', li.join(' '));
  const Nc = (side / 16) * (side / 16), rq = (Nc / 196) * (Nc / 196), rl = Nc / 196, A = txXY(Nc, rq), B = txXY(Nc, rl);
  $('txqd').setAttribute('cx', A[0]); $('txqd').setAttribute('cy', A[1]); $('txld').setAttribute('cx', B[0]); $('txld').setAttribute('cy', B[1]);
  const qv = $('txqv'), lv = $('txlv'), apart = B[1] - A[1] > 34;
  qv.textContent = Math.round(rq) + '×'; qv.setAttribute('x', A[0] + 16); qv.setAttribute('y', Math.max(A[1] + 10, 100));
  lv.textContent = (rl < 10 ? rl.toFixed(1) : Math.round(rl)) + '×'; lv.setAttribute('x', B[0] + 16); lv.setAttribute('y', B[1] + 10);
  lv.style.display = apart ? '' : 'none';
}
function txStop() { cancelAnimationFrame(TX.raf); TX.raf = 0; }
function txPlay() {
  txStop();
  if (RM) { txSet(1024); return; }
  const t0 = performance.now(), dur = 7000;
  txSet(224);
  const tick = now => {
    const u = Math.min(1, (now - t0) / dur), e = u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2;   /* ease-in-out */
    txSet(224 + 800 * e);
    TX.raf = u < 1 ? requestAnimationFrame(tick) : 0;
  };
  TX.raf = requestAnimationFrame(tick);
}
HOOK.s2 = {enter: txPlay, leave: txStop};
/* controls inside a scene never move the slides: no click bubbling, and sliders keep their own keys */
function guard(root) {
  root.querySelectorAll('button,input,svg[data-click]').forEach(el => el.addEventListener('click', e => e.stopPropagation()));
  root.querySelectorAll('input[type=range]').forEach(el => {
    el.addEventListener('keydown', e => { if (e.key !== 'Escape') e.stopPropagation(); else el.blur(); });
    el.addEventListener('pointerup', () => setTimeout(() => el.blur(), 0));   /* after a drag, arrows move slides again */
  });
}
$('txres').addEventListener('input', e => { txStop(); txSet(+e.target.value); });   /* manual scrub pauses the timelapse */
guard($('s2'));
txSet(1024);   /* final state until the scene is entered: print, reduced motion and the offline file show 1024 px */
HOOK.s8 = {step(k) { $('s8c').classList.toggle('joined', k >= 2); }};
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


COST = dict(W=780, H=480, l=92, r=120, t=86, b=70, xmax=4096, ymax=450)


def _svg_cost():
    """Scene 2: axes of the cost chart (relative cost vs patches N). The two curves, the dots and their values are drawn
    by txSet() in sync with the timelapse; geometry is in data-geo so JS and Python share it."""
    c = COST
    W, H, l, r, t, b = c["W"], c["H"], c["l"], c["r"], c["t"], c["b"]
    X = lambda n: l + (W - l - r) * n / c["xmax"]  # noqa: E731
    Y = lambda v: t + (H - t - b) * (1 - v / c["ymax"])  # noqa: E731
    g = [f"<svg id='txsv' viewBox='0 0 {W} {H}' width='{W}' height='{H}' role='img' data-geo='{W},{H},{l},{r},{t},{b},{c['xmax']},{c['ymax']}' "
         f"aria-label='illustration: relative cost against the number of patches, quadratic for attention, linear for Vision-RWKV'>",
         "<line x1='0' y1='18' x2='34' y2='18' stroke='#C9D3E3' stroke-width='4' stroke-dasharray='9 6'/>"
         f"<text x='46' y='26' font-size='24' fill='#C9D3E3' data-max='{W - 50}'>attention (ViT): grows with N², quadratic</text>"
         "<line x1='0' y1='54' x2='34' y2='54' stroke='#FFFFFF' stroke-width='6'/>"
         f"<text x='46' y='62' font-size='24' font-weight='600' fill='#FFFFFF' data-max='{W - 50}'>Vision-RWKV: grows with N, linear</text>"]
    for v in (0, 100, 200, 300, 400):
        g.append(f"<line x1='{l}' y1='{Y(v):.1f}' x2='{W - r}' y2='{Y(v):.1f}' stroke='#3A4E78'/>"
                 f"<text x='{l - 12}' y='{Y(v) + 8:.1f}' font-size='22' text-anchor='end' fill='#C9D3E3'>{v}×</text>")
    for n in (0, 1024, 2048, 3072, 4096):
        g.append(f"<text x='{X(n):.1f}' y='{H - b + 30}' font-size='22' text-anchor='middle' fill='#C9D3E3'>{n:,}</text>")
    g.append(f"<line x1='{X(196):.1f}' y1='{t}' x2='{X(196):.1f}' y2='{H - b}' stroke='#C9D3E3' stroke-dasharray='4 6'/>"
             f"<text x='{l}' y='{H - 6}' font-size='21' fill='#C9D3E3' data-max='{W - l}'>x: patches N; y: cost relative to this model's 196 patches</text>"
             "<polyline id='txq' fill='none' stroke='#C9D3E3' stroke-width='4' stroke-dasharray='9 6' stroke-linejoin='round'/>"
             "<polyline id='txl' fill='none' stroke='#FFFFFF' stroke-width='6' stroke-linejoin='round'/>"
             "<circle id='txqd' r='8' fill='#C9D3E3'/><circle id='txld' r='9' fill='#FFFFFF'/>"
             "<text id='txqv' font-size='28' font-weight='600' fill='#C9D3E3'></text>"
             "<text id='txlv' font-size='28' font-weight='600' fill='#FFFFFF'></text>")
    return "".join(g) + "</svg>"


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


def _bar(ms, kind="", text=""):
    """Scene 8: one HTML bar segment, its width in ms (CSS --ms px per ms). Text inside wraps nowhere and is clipped, so a
    wide fallback font can never push it over the next segment."""
    return f"<i class='bar {kind}' style='width:calc({float(ms):.1f} * var(--ms))'>{f'<em>{text}</em>' if text else ''}</i>"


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


def bodies(hy):
    """Scene bodies keyed by scene id. hy = deck_page._hy (keeps hyphenated words whole in display text)."""
    rp = RP
    ic = _icons()
    return {
        "s2": f"""<h2>Why {hy('Vision-RWKV')}: its cost grows linearly, not quadratically</h2>
<div class='row2'><div>
<div class='txv'><div class='txpic'><div class='txstage'><div id='txbox' class='txbox'><img class='f0img' alt=''><div id='txgrid' class='txgrid'></div></div></div>
<p id='txside' class='txside'>image side: 1024 px</p></div>
<div>{_svg_cost()}</div></div>
<div class='cnt'><div><span>Patches N</span><b id='txN'>4,096</b></div><div class='att'><span>Attention pairs, N²</span><b id='txP'>16,777,216</b></div>
<div class='wk'><span>Bi-WKV steps, 2N</span><b id='txS'>8,192</b></div></div>
<div class='sl'><span>Image side</span><input id='txres' class='rng' type='range' min='224' max='1024' step='32' value='1024' aria-label='image side in pixels'><b id='txrv'>1024 px</b></div>
<p class='illu'><b>Illustration.</b> The curves are the cost formulas, not measurements: attention compares every pair of patches (N²);
{hy('Vision-RWKV')} sweeps the patches once each way (2N). Patches are 16 × 16 pixels; r replays.</p>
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
        "s8": f"""<h2>Quantizing didn't make it faster: the phone was busy launching ops, not computing</h2>
<p class='ax'>ms per frame on the phone, cumsum graph (report)</p>
<div class='bx'>
<div class='br'><span class='lb'>FP32, SNPE</span><span class='trk'>{_bar(rp['lat_cumsum_snpe'])}<b class='val'>{rp['lat_cumsum_snpe']} ms</b></span></div>
<div class='br'><span class='lb'>naive INT8, SNPE</span><span class='trk'>{_bar(rp['int8_ms'])}<b class='val'>{rp['int8_ms']} ms</b></span></div>
<p class='msg'>4× fewer bits, only about {rp['int8_saved']} faster (report).</p></div>
<div class='bx' data-step='1'>
<div class='br'><span class='lb'>FP32, SNPE</span><span class='trk'>{_bar(rp['dispatch_ms'], 'hat', f"about {rp['dispatch_ms']} ms launching {rp['ops_cumsum']} ops, one at a time")}{_bar(float(rp['lat_cumsum_snpe']) - float(rp['dispatch_ms']), 'mth', 'maths')}<b class='val'>{rp['lat_cumsum_snpe']} ms</b></span></div>
<p class='hd'>Dispatch-bound, not compute-bound.</p>
<p class='msg'>Like a checkout where each item is quick to scan but slow to hand over (report: about {rp['dispatch_us']} µs per launch).</p></div>
<div class='bx' data-step='2'>
<div class='br'><span class='lb'>one QNN binary</span><span class='trk fix'><span id='s8c' class='col'>{_bar(rp['dispatch_ms'], 'hat')}{_bar(float(rp['lat_cumsum_snpe']) - float(rp['dispatch_ms']), 'mth')}</span>
<i class='ref r25'></i><i class='ref r33'></i><span class='rl r25l'>25 ms target</span><span class='rl r33l'>33.3 ms frame</span><b class='val v27'>{rp['lat_qnn']} ms</b></span></div>
<p class='hd2'>One QNN binary: the whole graph as one NPU job: {rp['lat_qnn']} ms.</p>
<p class='msg nm'>Near miss, {rp['over']} over 25 ms (report).</p></div>""",
        "s9": f"""<h2>Accuracy and memory met their targets; latency is a near miss</h2>
<div class='res'>
<div class='rb'><div class='gt'><span>Accuracy</span><span class='pill ok'>pass</span></div><div class='big'>{rp['mixed_cos']}</div>
<p class='one'>lowest (mixed INT16/INT8); {rp['qnn_cos']} on the speed profile</p><p class='tg'>target: cosine ≥ {rp['target_cos']}</p></div>
<div class='rb'><div class='gt'><span>Memory</span><span class='pill ok'>exceeded</span></div><div class='big'>{rp['mixed_mb']}<span class='u'>MB</span></div>
<p class='one'>{rp['mem_cut']} smaller than {rp['fp32_mb']} MB</p><p class='tg'>target: {rp['target_size']} smaller</p></div>
<div class='rb'><div class='gt'><span>Latency</span><span class='pill near'>near miss</span></div><div class='big'>{rp['lat_qnn']}<span class='u'>ms</span></div>
<p class='one'>{rp['over']} over</p><p class='tg'>target: ≤ {rp['target_ms']} ms per frame</p></div>
</div>
<p class='run9'>This run, live on the phone: <b id='r9a'></b> frames agree; worst-frame cosine <b id='r9c'></b>; mean NPU time <b id='r9r'></b>
<span id='k9r' class='pill'></span></p>
<p class='rlab src9'>Report numbers, 50-frame benchmark (docs/14 section 2, docs/18).</p>""",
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
        "s11": """<div class='end'><h1 class='thx'>Thank you</h1><i class='rule'></i>
<p class='who'>Lakshit Tanwar and Aditya Pradhan</p><p class='repo'>github.com/MagnumSolis/rwkv-edge</p></div>""",
        "sA1": f"""<h2>Every number of this run</h2><div id='a1kv' class='kv'></div>
<div class='a1r'><b>From the report</b> (50-frame benchmark, docs/14 section 2, docs/18).
Speed profile: the same FP32 graph, compiled to a QNN context binary (runs in fp16 on the NPU): {rp['lat_qnn']} ms, {rp['qnn_mb']} MB,
cosine {rp['qnn_cos']}. Memory profile: mixed INT16/INT8: {rp['mixed_ms']} ms, {rp['mixed_mb']} MB, cosine {rp['mixed_cos']}.
Top-1 on the phone: {rp['top1']} ImageNet frames correct, the same class as the laptop on {rp['same_class']}.</div>""",
        "sA3": """<h2>Every frame of this run: click one to open it in the player</h2><div id='a3strip' class='strip'></div>""",
    }
