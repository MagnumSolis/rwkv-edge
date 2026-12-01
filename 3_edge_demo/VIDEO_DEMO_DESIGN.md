# Video demo: design record and redesign brief (26 Nov 2026)

From Aditya (written with the coding agent), for Lakshit and Lakshit's Claude. Branch
`demo/video-page-v2` (built on Lakshit's `demo/video` @ f9c9f7c; `demo/video` is untouched).

This file has two jobs:

1. Part A records what the live video demo is today: what runs where, the data it produces,
   every section of the page, the visual system, the invariants the gates pin, and which
   numbers it may say.
2. Part B is the brief for the next version: a demo page that **is the whole presentation**.
   It should be animated, look good on a projector, and need no separate slide deck.

Read all of Part A before changing `video_page.py`. Everything you need to iterate on the design
without the phone or the SDK is in section A9.

---

## Part A. The demo as built

### A1. One-line summary

A 60-frame, 30 fps clip goes through Vision-RWKV-Tiny twice. The first pass runs on the Hexagon
v81 NPU of a OnePlus 15R, as one QNN fp16 context binary in **one** `qnn-net-run` call. The
second runs on the laptop as the full-precision FP32 reference (onnxruntime CPU). One offline
HTML page then shows, per frame:

- the phone's label next to the laptop's label
- the feature cosine
- the NPU time against the 33.3 ms real-time budget
- where in the frame the label comes from

### A2. Results of the live runs on the 15R (25 Nov 2026)

| Run | Frames agree | Cosine min / mean | NPU ms mean / median / p95 | fps | In budget | Laptop FP32 ms | Wall |
|---|---|---|---|---|---|---|---|
| `video_20261125_011955` | 60/60 | 0.999997 / n.a. | 29.03 / n.a. / n.a. | 34.4 | 59/59 | 14.79 | 9.1 s |
| `video_20261125_013735` (current page) | 60/60 | 0.9999975 / 0.9999982 | 28.96 / 28.96 / 30.11 | 34.5 | 59/59 | 20.14 | 8.8 s |

- **Warm-up.** Frame 0 (28.33 ms in run 013735) is the warm-up. It is shown, but excluded from
  the mean, p95, fps and the budget count.
- **Label.** Top-1 is "macaw" on every frame, phone and laptop alike. Frame 0, top-3:
  - laptop: macaw 87.45%, lorikeet 0.27%, toucan 0.15%
  - phone: macaw 87.46%, lorikeet 0.27%, toucan 0.15%
- **Evidence maps.** The largest phone vs laptop difference in any per-patch vote, across all
  60 × 196 patches, is 0.053; the votes themselves reach about 19.7.
- **Wall-time split (run 013735).**
  - adb push of the inputs: 484 ms
  - the qnn-net-run call (load + 60 frames + output writes): 2,955 ms
  - pull: 1,456 ms
  - total: 8.8 s
- **Laptop timing varies.** The laptop FP32 time moves between runs (14.8 vs 20.1 ms). It is a
  reference, not a race.

### A3. Files

| File | Role |
|---|---|
| `run_video_demo.sh` | One command: builds the test clip if missing, then calls `video_demo.py` (`--dry-run` makes no device calls) |
| `make_test_clip.py` | Deterministic 60-frame, 30 fps pan over `kodim23.png` (the parrots), 256 px frames, mp4 or PNG folder |
| `video_demo.py` | Decode, preprocess, laptop FP32 pass, phone pass, metrics, page + `results.json`; also `--from-run`, `--cleanup` |
| `engines/video_phone.py` | The adb sequence (`VideoPhone`), push checks (A4/A6), NPU timing from the runtime profile |
| `video_page.py` | `render_video(R, thumbs) -> str`: the whole page, with inline CSS, JS and SVG. **This is the file to redesign** |
| `render_from_results.py` | Design loop: re-renders a page from `results.json` + `thumbs/`, with no phone, SDK, checkpoint or numpy |
| `gates/v_video_gates.py` | Gates V1 to V5 (72 checks); run before every commit |
| `PLAN.md` (D10), `RUNBOOK_PHONE_HOUR.md` ("Video demo") | Decisions and runbook |

The image demo (`demo.py`, `run_phone_demo.sh`) is separate and unchanged.

### A4. Pipeline, end to end

```
clip.mp4 ──decode 60 frames──► preprocess (build_real_frames.preprocess: short edge 256 bicubic,
                                centre crop 224, ImageNet mean/std)  ── same function as the benchmark
     │                                   │
     │                     NHWC float32 raws (60 × 602,112 B)
     │                                   │
     │      laptop: onnxruntime FP32 ◄───┴───► phone: ONE adb push (dir) → A6 check → ONE qnn-net-run
     │      vrwkv cumsum ONNX                   over 60 distinct inputs → ONE pull (outputs + profile)
     │             │                                   │
     │      (60,192,14,14) features           (60,192,14,14) features + per-frame NetRun µs
     │             └──────────────┬────────────────────┘
     │                    metrics(): cosine per frame, classifier head on BOTH (GAP → head.fc → softmax),
     │                    top-1 / top-3, per-patch class evidence, budget = 1000/fps, warm-up excluded
     └─ 224×224 JPEG thumbnails ──► video_page.render_video(R, thumbs) ──► index.html (+ results.json)
```

**Phone adb sequence (11 calls).** Every call uses `-s SERIAL` and a timeout of at most 180 s.

1. get-state
2. soc model
3. runtime files check
4. phone model
5. remote binary size + sha256 (the binary is pushed only if it differs, A4)
6. push the inputs folder
7. verify the pushed inputs (A6: list.txt + N raws landed, otherwise STOP)
8. qnn-net-run over N frames
9. pull outputs + profile
10. pull run.log
11. remove this run's phone folder (the binary stays)

**Paths on the phone.** The runtime lives in `/data/local/tmp/qnn/eval` and is only read. The
demo writes only under `/data/local/tmp/qnn/edge_demo`.

**NPU timing rule (D10).** Per-frame NPU time is the runtime's own NetRun per-execute time, read
from the `EXECUTE,<us>,US,NETRUN` rows of the qnn-profile-viewer CSV (`scripts/latency_stats.py::qnn`).
That is only used when there are exactly N rows. Otherwise the page uses call wall time / N,
labelled "wall-clock incl. overhead, runtime timer unavailable". The two methods are never mixed.

**Dry run.** It writes and validates the raws and the list, prints every adb command, and
simulates the phone:

- features: laptop features + noise of 1e-3 × std, with seed 0
- times: the 14 Nov profile CSV, cycled past 50 frames, which is labelled

Every section then carries a DRY RUN banner.

### A5. The model, and what the page explains about it

The page section "From pixels to a label, step by step" (`_pipeline`) draws six stages using
frame 0 of the run:

1. **Input:** a 224 × 224 centre crop, normalised.
2. **Patches:** a 14 × 14 grid of 16 × 16-pixel patches, 196 in all.
3. **Embed:** a learned 16 × 16, stride-16 convolution turns each patch into 192 numbers. It is
   the only convolution.
4. **12 RWKV blocks.** Each block has two parts:
   - spatial mix: a Q-shift neighbour shift plus the bidirectional WKV linear-recurrence scan
     (the scan our report rewrote as chunked cumulative sums)
   - channel mix: a small per-patch MLP

   Cost is O(N) in the number of patches, unlike O(N²) attention.
5. **Output:** a 192 × 14 × 14 feature map, 37,632 numbers. This is what the NPU returns and what
   the cosine compares.
6. **Classifier (on the laptop, for both outputs):** global average pool over the 196 patches,
   then the checkpoint's 1000-way linear head (`scripts/eval_outputs.py::load_head`).

**Why the evidence map is exact, not a heatmap guess.** The head is GAP followed by a linear
layer. So the top-class score is exactly the mean, over the 196 patches, of (w_k · f_p), plus b.
The map shows w_k · f_p per patch (`video_demo.py::class_evidence`). It is a decomposition, not
attention and not Grad-CAM.

The votes are spread over the whole frame, not only the bird. That is expected: after 12
bidirectional scans, every patch's description carries information about the whole image. Say
this out loud; it ties back to step 4.

**Scope.** The classifier is only how the demo reads the output, because a label is easy to check
by eye. The product is the feature map, which the Semester-2 heads consume.

### A6. The page today, section by section (`video_page.py::render_video`)

| # | Section | Shows | Data |
|---|---|---|---|
| 0 | Hero (navy) | Claim: "Same answers as full precision, fast enough for 30 fps video." Run badge (one line), device / route / QAIRT / clip meta | `R.run` |
| 1 | The setup | Two device cards: "Under test: phone NPU" ⇄ "Ground truth: laptop FP32" | `R.run`, `model_bytes` |
| 2 | What the model does | The six-stage pipeline (A5), with a bar saying steps 2 to 5 run on the NPU and step 6 on the laptop | frame 0 thumb, `host_map`, `host_top3` |
| 3 | The result | Three KPIs, graded green / amber / red: Same answer? (agree N/N), Same features? (min cosine), Real-time? (mean ms vs budget); verdict line | `R.summary` |
| 4 | Watch it (player) | 224 px frame, play / scrub / full screen, phone and laptop label chips with top-3 bars, match bar, per-frame cosine and ms, budget gauge, two 14 × 14 evidence maps (phone, laptop), toggles for the patch grid and the evidence overlay, label timeline (two lanes, red ticks on disagreement, click to jump) | `R.frames[*]` via inline JSON `#vdata` |
| 5 | Real-time check | SVG bars per frame vs the budget line (green / red, amber warm-up, `#msmark` playhead); SVG cosine line | `npu_ms`, `cosine` |
| 6 | Where the time went | Stacked bar: NPU compute / phone load + writes / USB / laptop, live runs only | `summary.overhead`, `total_wall_ms` |
| 7 | What this enables | Four tiles: Private, Offline, Real-time, Next (Semester 2) | text |
| 8 | How we got here | Two journeys: cos 0.063 → 0.9968 → 0.999995, and 521.0 → 64.5 → 26.7 ms; labelled "Report numbers, not this run" | `REPORT` dict |
| 9 | Honest notes | Laptop faster on this small model (ESRGAN 4× counterpoint), batch not camera stream, this run vs the report's 26.7 ms, warm-up | computed + `REPORT` |
| 10 | All measurements | Ten cards, including adb overhead kept apart from NPU time | `R.summary` |
| 11 | Filmstrip | Every frame with its labels, cosine and ms; click to jump | thumbs + frames |
| 12 | Method | How every number was made, with sources | `R.latency`, `R.sources` |

**Player keys:** space play / pause; ← → step a frame; f full screen.

**Evidence colour scale (JS `maps()`):**

- range from min(0, minimum) to the 98th percentile of both maps together
- the same scale is used for phone and laptop, so they are comparable
- stops: navy → blue → teal → gold

### A7. Visual system

Colours are the CSS variables in `video_page.py`:

| Role | Hex |
|---|---|
| navy | `#1B2A4A` |
| navy2 | `#24365E` |
| blue | `#2E75B6` |
| orange | `#D9731A` (same as the poster's `\NEAR`) |
| gold | `#C9A227` |
| ok | `#1A7F37` |
| bad | `#C93C3C` |
| warm-up amber | `#B7791F` |
| bg | `#F3F5F8` |
| card | white |
| line | `#E1E5EB` |

Layout and type:

- **Font:** system sans (Inter / Segoe UI / Helvetica), with tabular figures for numbers.
- **Sections:** white cards (14 px radius), each with a small uppercase blue kicker and an h2.
- **Width:** max 1180 px.
- **Palette:** it matches the A3 poster (navy header, blue / orange accents). Keep it, or change
  the poster's family consistently.

### A8. Invariants the gates pin (keep them, or change the gate in the same commit)

Run `python 3_edge_demo/gates/v_video_gates.py` (conda env `esrgan`). All 72 checks must pass.

- **Single offline file.** No external `src` / `href`, no `<script src>`, no CDN or web fonts.
  It must work with no internet in Room 1220.
- **Size.** The page must be under 3,000,000 B (`MAX_PAGE_BYTES`). Today it is 1.05 MB for 60
  frames. Inline images, video or fonts count toward this.
- **Run badge.** It stays on **one line** (`<div class='badgeline'>`). A `--from-run` rebuild may
  differ from the original only in that line.
- **DRY RUN banner.** In dry runs it opens the header **and** every `<section>`: the banner count
  equals the section count + 1. Every new section must include `{ban}`.
- **Chart ids.** `id='chart-cos'` and `id='chart-ms'` exist.
- **Numbers.** The page's numbers match `results.json`, in the formats the gate expects: cosine
  to 6 dp, ms to 2 dp, fps to 1 dp.
- **Warm-up.** Frame 0 is marked as the warm-up and excluded from the stats (A2 amendment).
- **Cycled fixture.** The cycled-fixture note appears in dry runs (A1 amendment).
- **adb.** The printed adb sequence and the one-qnn-net-run rule are unchanged (V5).

### A9. How to iterate on the design without the phone

1. Get the live run of 25 Nov from the private release **`edge-demo-video-15r-run-2026-11-25`**
   (asset `video_20261125_013735.tar.gz`). It holds:
   - `results.json`
   - `thumbs/`
   - `index.html`
   - `page_full.png`
   - `host_feats.npy`
   - `phone/` (pulled outputs and profile CSV)

   ```bash
   gh release download edge-demo-video-15r-run-2026-11-25 -R MagnumSolis/rwkv-edge -D ~/rwkv-work/demo_out
   tar -xzf ~/rwkv-work/demo_out/video_20261125_013735.tar.gz -C ~/rwkv-work/demo_out
   ```
2. Fastest loop: edit `video_page.py`, then run

   ```bash
   python 3_edge_demo/render_from_results.py ~/rwkv-work/demo_out/video_20261125_013735 --out /tmp/p.html
   ```

   It needs only the standard library, and the result is the same page the demo would write.
   With no changes, its output equals the run's `index.html` apart from the badge line (checked).
3. Full recompute from the saved run (needs the checkpoint `~/rwkv-work/ckpt/vrwkv_t_in1k_224.pth`):

   ```bash
   python 3_edge_demo/video_demo.py --from-run ~/rwkv-work/demo_out/video_20261125_013735
   ```
4. Synthetic data that exercises every dry-run path:

   ```bash
   bash 3_edge_demo/run_video_demo.sh --dry-run
   ```

### A10. What the page may and may not say

May say, with the source given:

- **This run's numbers,** from `results.json`.
- **Report numbers,** always labelled as such (docs/14 section 2, docs/18):

  | Item | Figure |
  |---|---|
  | FP32 unrolled baseline | 521.0 ms, 23,007 ops, 52.4 MB |
  | FP32 cumsum on SNPE | 64.5 ms, 2,288 ops (8.1×, bit-exact) |
  | QNN fp16 context binary | 26.7 ms (26.66 mean, run B; 25.22 run A), 26.7 MB, cosine 0.999995, byte-identical to SNPE FP32 on 50/50 |
  | Naive INT8 cosine | 0.283 (unrolled), 0.063 (cumsum) |
  | Mixed INT16 / INT8 | 0.9968, 7.78 MB (−85%), 118.2 ms |
  | Top-1 on the phone | 33/50, same class as the laptop on 50/50 |
  | SNPE per-op dispatch | about 21 µs per op, about 48 of the 64.5 ms |
  | Gates | accuracy pass; memory exceeded; latency **near miss** (about 7% over 25 ms) |

- **ESRGAN x4 (17 Nov 15R run, `PLAN.md` section 7, P5):** 294 to 303 ms on the NPU vs about
  1.2 s on the laptop CPU, about 4×; 294 GMAC per frame.

Must not:

- claim the latency gate passed
- quote watts or energy (power was not measured)
- raise the AI Hub 4.76 ms result unprompted (an open item, a different phone)
- present the laptop as a speed race; it is the accuracy reference
- mix runtime-timer and wall-clock numbers
- call the evidence map "attention"

**Slide errors to avoid repeating** (from `report/review-2026-11-20.md`):

- Host emulation scored naive INT8 at 0.994 against the phone's **0.283** on the unrolled graph.
  The slides paired 0.994 with 0.063 instead.
- Latency is "about 7% **over** target", not "7% short".
- Write "lower precision saved ≤ 12%", not "moved latency by at most 12%".

---

## Part B. Redesign brief: the demo is the presentation

### B1. Goal

One offline page, opened full screen on the projector, carries the whole 8 to 10 minute
evaluation slot. That means the problem, the method, the results, the live run and the
Semester-2 outlook; no separate slide deck. It should be visually strong and animated, yet every
number on it stays traceable to section A10. Today's page is a scrolling report. The next one
should present like a talk.

### B2. Suggested structure: scenes, not a scroll

Use full-viewport "scenes" with keyboard navigation: → / PageDown for next, ← for back, number
keys to jump, and `p` for presenter notes if you like. Each scene builds in with short CSS
animations. Scenes 4 to 6 are the live-data heart; the rest replace the deck.

| Scene | Content (deck slide it replaces) | Animation idea |
|---|---|---|
| 1. Title | Title, team, instructor, device; the live run badge | Phone silhouette fades in; the "LIVE PHONE RUN" badge pulses once |
| 2. Problem and targets | Why Vision-RWKV (O(N) vs O(N²)), why NPUs need integers, why RWKV breaks under PTQ [RWKVQuant]; the three targets: cosine ≥ 0.98, about 75% smaller, ≤ 25 ms | O(N) vs O(N²) curves draw themselves as N grows; target cards flip in |
| 3. What the model does | Today's six-stage pipeline, animated: the frame splits into a 14 × 14 grid, patches fly into 192-vectors, a scan sweeps left → right and back across the grid 12 times, the output map lights up, GAP collapses it to one vector, bars rise for the top-3 | Driven by real frame 0 data and the real `host_cam` values |
| 4. Live: watch it | Today's player, made bigger: phone vs laptop labels, top-3 bars, evidence maps, budget gauge, label timeline | Plays automatically on entry; the cosine and ms counters tick per frame |
| 5. Live: the verdict | Three KPIs (60/60, 0.999997, 28.96 ms vs 33.3 ms) | Count-up numbers; the budget bars chart grows frame by frame, with a 33.3 ms line |
| 6. Where the time went | NPU slice vs USB vs laptop | The stacked bar animates; the caption "a camera app would feed the NPU directly" |
| 7. How it works 1: precision | WKV recurrence a_t = exp(−w)·a_{t−1} + exp(k_t); why INT8 collapses (errors compound, ranges clash); INT16 activations + INT8 weights | A rounding-error band widens over 196 steps under INT8 and stays flat under INT16; cosine 0.063 → 0.9968 |
| 8. How it works 2: speed | Cumsum rewrite (23,007 → 2,288 ops, bit-exact); SNPE per-op dispatch (about 21 µs × 2,288) vs one QNN binary (byte-identical output) | Op-count bar shrinks 10×; a "dispatch train" of 2,288 tiny boxes collapses into one block; 521.0 → 64.5 → 26.7 ms |
| 9. Results and profiles | The gates table (pass / exceeded / near miss) and the two profiles (speed: QNN 26.7 ms, 26.7 MB; memory: mixed, 7.78 MB, 118.2 ms); Pareto plot | Pareto points drop in; the gate badges stamp in green / green / orange |
| 10. Honest notes + why the NPU | Laptop faster on this small model; ESRGAN 4× on the NPU; no power measured; batch, not camera | Short, calm, no animation needed |
| 11. Next: Semester 2 | Q-shift fusion (target < 25 ms; about 900 Q-shift ops remain), fused WKV op, newer QAIRT 16-bit, the HOFAR-style trajectory head on these features | A timeline draws in |
| 12. Thank you / Q&A | Repo, team; the filmstrip and all-measurements cards as appendix scenes for questions | Filmstrip as a scrolling wall |

Keep "All measurements", "Method" and the filmstrip as appendix scenes. Examiners do ask "how
did you time it?"

### B3. Design direction

- **Projector first.** Use large type (h1 ≥ 56 px at 1920 × 1080) and high contrast. Avoid thin
  greys on white; the 1220 projector washes out light tints. Test at 1280 × 720 too.
- **Scene backgrounds.** Dark navy (`#1B2A4A`) for scenes, with white or gold type, and cards
  for data. It matches the poster and reads well on projectors. Keep green / orange / red
  meaning pass / near / fail everywhere.
- **Motion.** Keep it purposeful and short (300 to 700 ms, ease-out); the data animates, not
  decorations. Respect `prefers-reduced-motion`. Every scene must still read when animation is
  off (a printed PDF or a frozen projector).
- **Self-contained.** No libraries from a CDN. Vanilla JS + CSS animations + inline SVG are
  enough. If you inline a library, it counts toward the 3 MB limit.
- **Charts.** Keep drawing them as SVG in Python where the data is per-run (testable). The
  animated versions can read the same `#vdata` JSON.
- **Figures.** The existing figures (`figs/pareto.png`, `figs/cosine.png`, `figs/pipeline.png`)
  can be inlined as base64. Watch the size budget, or redraw them as SVG from the report
  numbers.
- **Dry runs.** A dry run must still look obviously like a dry run on every scene (the banner
  rule, A8).

### B4. Engineering constraints for the rewrite

- **Same entry point.** `render_video(R, thumbs, rebuilt_from=None) -> str` in `video_page.py`,
  so `video_demo.py`, `--from-run` and `render_from_results.py` keep working. Split it into
  helper modules if it grows, but keep the one output file.
- **Inputs.** Use only `R` (the `results.json` schema below) and the thumbnails, plus the
  `REPORT` constants for report numbers. If you need a new per-frame field, add it in
  `video_demo.py::metrics()` and keep the old fields.
- **Gates.** Update `gates/v_video_gates.py` in the same commit whenever you rename a pinned
  thing. Run the gates and the dry run before every commit.
- **Repo rules.** Follow AGENTS.md section 7:
  - Never commit to main; one task per commit; conventional messages.
  - No em dashes.
  - Never commit `*.bin`, `*.dlc`, `*.onnx` or raw run outputs. Run folders go in releases.

### B5. `results.json` schema (what the page can draw)

```
run:      timestamp, mode ('live'|'dry'), device_line, serial, route, asset, qairt, host_os, host_cpu,
          clip, clip_name, source_frame_indices[], frame_pick, fps, out_dir, phone_dir, stage
latency:  method ('runtime'|'wall'), label, source, note, warmup_ms, per_frame_ms[N]  (+ fixture_csv in dry runs)
summary:  n, agree, cos_min, cos_mean, npu_n, npu_mean_ms, npu_median_ms, npu_p95_ms, eff_fps, budget_ms,
          within_budget, host_changes, phone_changes, host_mean_ms, model_bytes,
          overhead{push_ms, bin_push_ms, call_ms, pull_ms, binary_pushed}, total_wall_ms
frames[i]: i, host_class, host_label, host_prob, phone_class, phone_label, phone_prob, match, cosine,
          npu_ms, host_ms, warmup,
          host_top3 / phone_top3  [[label, prob] × 3],
          host_map / phone_map    [196] per-patch L2 feature strength (row-major 14×14),
          host_cam / phone_cam    [196] per-patch vote for that side's top-1 class (exact, A5)
adb_commands[]: {what, cmd, timeout_s, ms}
sources:  preprocess, head, npu_ms, reference
```

The JS player gets a compact copy in `<script type='application/json' id='vdata'>`. It holds
`fps`, `budget`, `gmax`, `bx` (bar x positions), and per frame:

| Key | Meaning |
|---|---|
| `p`, `h` | phone and laptop labels |
| `m` | match |
| `c` | cosine string |
| `ms` | NPU time string |
| `w` | warm-up flag |
| `t3p`, `t3h` | top-3, phone and laptop |
| `mp`, `mh` | evidence maps, phone and laptop |

### B6. Ideas that would add real content, not only polish

- **A second clip whose label changes** (two or three ImageNet objects in sequence, `CLIP=...`).
  It shows the phone tracking label changes in step with the laptop; today every frame is
  "macaw", so the timeline is one colour.
- **Side-by-side evidence over time.** Animate the evidence overlay on the playing video.
  `phone_cam` already exists for every frame.
- **The scan, animated with the real recurrence shape.** Show a decay-weighted running sum
  sweeping the grid (illustrative), and label it as an illustration, not measured state. WKV
  states are not exposed by the compiled binary.
- **A "same bits" moment.** Show phone and laptop top-3 probabilities to 4 dp side by side; they
  match to within 0.0001 on frame 0.

### B7. Q&A the page should make easy (from the 24 Nov handoff)

1. **"The laptop is faster; why the NPU?"** The laptop is a 16-thread CPU on mains power, while
   the NPU works within a phone's power budget. This model is small and dispatch-bound. On the
   heavy ESRGAN model the NPU is about 4× faster. Power was not measured.
2. **"Why about 29 ms here but 26.7 ms in the report?"** It is the same binary and the same
   runtime timer, but a different session and different frames; runs vary by 1 to 3 ms (docs/18
   saw 25.22 and 26.66).
3. **"Why not under 25 ms?"** About 900 Q-shift Slice / Transpose ops remain; fusing them is the
   Semester-2 step.
4. **"Why is frame 0 slower?"** It is the warm-up, the first execute after the context loads; it
   is excluded and stated on the page.
5. **"Is the map attention?"** No. It is an exact decomposition of the classifier score
   (GAP + linear), per patch.
6. **"AI Hub said 4.76 ms."** That was a different phone (Galaxy S26), different compile
   settings and a different timing method. It is an open item, not a claim. Do not raise it
   unprompted.

### B8. Before the evaluation (Thu 26 Nov, 12 to 2 PM, Room 1220)

- **Run it live on the day** from this branch (Aditya's laptop + 15R):

  ```bash
  ADB_SERIAL=<serial> bash 3_edge_demo/run_video_demo.sh
  ```

  It takes about 10 s.
- **If the phone fails,** open the release's `index.html`, which is the 25 Nov live run. The
  image demo fallback is `bash 3_edge_demo/run_phone_demo.sh`.
- **After the evaluation,** remove `/data/local/tmp/qnn/edge_demo` and
  `/data/local/tmp/edge_demo_adi` on the phone:

  ```bash
  python 3_edge_demo/video_demo.py --cleanup --serial <serial>
  ```

  Then remove the second folder by hand.
