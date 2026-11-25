#!/usr/bin/env python3
"""Gates for the presentation deck (deck_page.render_deck). No phone, no SDK.

    python 3_edge_demo/gates/v_deck_gates.py [--run RUN_DIR]

D1  static, on a saved live run (default: the 25 Nov run, runtime-timed): one offline file (no
    external src / href, no <script src>, no <link>), under 3,000,000 B, every scene id present,
    applyRun defined and called on #ddata, no em dash, no 'dry' body class on a live run.
D2  numbers: #ddata equals results.json (per-frame cosine to 6 dp, ms to 2 dp; summary cos_min /
    cos_mean to 6 dp, NPU mean / median / p95 to 2 dp; agree, n, method).
D3  dry run end to end (video_demo.py --dry-run, 12 frames): deck.html is written next to
    index.html, the body has class 'dry', and every scene carries the DRY RUN banner.
D4  browser (Playwright Chromium, 1920x1080, reduced motion): no page errors; rendered KPI numbers
    match results.json; keys move between scenes (hash); no element overflows the 1920x1080 stage on
    any scene at its final build step.
D5  wall-clock path: a copy of the run with latency.method = 'wall' renders the Real-time KPI as
    'not graded' (amber) with the 'runtime timer unavailable' text, and no bar is graded.
D6  deck_server.py --dry on a spare port: /api/clips and a poster; POST the label-change clip (202) and a
    second POST while it runs (409); the SSE stream gives the six stages in order, then done; the run's
    /api/run/<id>/data has the applyRun contract and equals its results.json (cosine 6 dp, ms 2 dp), the
    label changes once, the run is stamped +0530; an unknown clip gets 400. In the browser (served): clicking
    the clip tile runs it and lands on scene 4 with the new run, a broken mp4 upload shows the error tail,
    and the page requests nothing outside the server.
D7  file:// fallback: scene P says "Start deck_server.py for live runs".
D8  story scenes (visible text, notes): scene order 1, 2, 3, P, 4-11, A1-A3; no placeholder, AI Hub, power or
    commercial words; every report number on screen in a scene labelled 'report'; 'illustration' on 2, 3, 7;
    scene 2 is the timelapse (no arcs, toggle or decay; quadratic vs linear); scene 8 has three steps and no mixed
    bar or journey; scene 9 is three result blocks, no table, each number once; scene 11 is only thank you, names,
    repo; what left those scenes is in their notes; scene 5 carries the old player's controls; the deleted
    honest-notes points are Q&A in the notes of 6 and 9; talk plan about 9 min.
D4 also drives scenes 2 (slider scrub, r replay, the timelapse with motion on) and 5 with the mouse and keys and
    checks the slide does not change, and '1 0' / '1 1'.
Each check prints PASS/FAIL with numbers; exit 1 if any fails. Scratch: ~/rwkv-work/demo_out/gates_deck_<ts>/.
"""
import argparse
import copy
import datetime
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEMO = HERE.parent
sys.path.insert(0, str(DEMO))
from deck_page import SCENES, render_deck  # noqa: E402
from video_page import MAX_PAGE_BYTES  # noqa: E402

DEFAULT_RUN = Path("~/rwkv-work/demo_out/video_20261125_013735").expanduser()
SCRATCH = Path("~/rwkv-work/demo_out").expanduser() / f"gates_deck_{datetime.datetime.now():%Y%m%d_%H%M%S}"
RES = []


def check(name, ok, detail=""):
    RES.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{': ' + detail if detail else ''}", flush=True)
    return ok


EXT = re.compile(r"""(?:src|href)\s*=\s*['"]\s*(?:https?:)?//|url\(\s*['"]?\s*(?:https?:)?//|@import|<script[^>]*\ssrc=|<link\b""", re.I)


def external_refs(page):
    return EXT.findall(page)


def load(run):
    R = json.loads((run / "results.json").read_text())
    thumbs = [(run / "thumbs" / f"frame_{i:03d}.jpg").read_bytes() for i in range(R["summary"]["n"])]
    return R, thumbs


def ddata(page):
    m = re.search(r"<script type='application/json' id='ddata'>(.*?)</script>", page, re.S)
    return json.loads(m.group(1).replace("<\\/", "</")) if m else None


def d1(page):
    print("D1 static")
    ext = external_refs(page)
    check("offline: no absolute URL in src/href/url(), no <script src>, no <link>, no @import", not ext,
          f"{len(ext)} external refs" + (f": {ext[:3]}" if ext else ""))
    size = len(page.encode())
    check("deck < 3,000,000 B", size < MAX_PAGE_BYTES, f"{size:,} B")
    ids = [s[0] for s in SCENES]
    missing = [i for i in ids if f"class='scene' id='{i}'" not in page]
    check("every scene id present", not missing, f"{len(ids)} scenes" + (f", missing {missing}" if missing else ""))
    check("applyRun defined and called on #ddata", "function applyRun(d)" in page and
          "applyRun(JSON.parse($('ddata').textContent))" in page)
    check("no em dash", "—" not in page)
    check("live run: no 'dry' body class", "<body class=''>" in page)


def d2(page, R):
    print("D2 numbers in #ddata vs results.json")
    D = ddata(page)
    if not check("#ddata parses", D is not None):
        return
    F, G = R["frames"], D["frames"]
    bad_c = [i for i, (a, b) in enumerate(zip(F, G)) if f"{a['cosine']:.6f}" != f"{b['c']:.6f}"]
    bad_m = [i for i, (a, b) in enumerate(zip(F, G)) if f"{a['npu_ms']:.2f}" != f"{b['ms']:.2f}"]
    check("per-frame cosine (6 dp) and ms (2 dp)", len(F) == len(G) and not bad_c and not bad_m,
          f"{len(G)} frames, {len(bad_c)} cosine and {len(bad_m)} ms mismatches")
    S, T = R["summary"], D["summary"]
    pairs = [(k, 6) for k in ("cos_min", "cos_mean")] + [(k, 2) for k in ("npu_mean_ms", "npu_median_ms", "npu_p95_ms", "budget_ms")]
    bad = [k for k, nd in pairs if f"{S[k]:.{nd}f}" != f"{T[k]:.{nd}f}"] + \
          [k for k in ("n", "agree", "npu_n", "within_budget") if S[k] != T[k]]
    check("summary numbers", not bad, f"cos_min {T['cos_min']:.6f}, npu_mean {T['npu_mean_ms']:.2f} ms, agree {T['agree']}/{T['n']}"
          + (f"; mismatches {bad}" if bad else ""))
    check("latency method carried", D["latency"]["method"] == R["latency"]["method"], D["latency"]["method"])


def d3():
    print("D3 dry run end to end")
    out = SCRATCH / "dry"
    r = subprocess.run([sys.executable, str(DEMO / "video_demo.py"), "--clip",
                        str(Path("~/rwkv-work/demo_assets/clips/parrot_pan_30fps.mp4").expanduser()),
                        "--n-frames", "12", "--fps", "30", "--out", str(out), "--dry-run"], capture_output=True, text=True)
    deck = out / "deck.html"
    if not check("video_demo.py --dry-run writes deck.html", r.returncode == 0 and deck.exists(),
                 f"rc {r.returncode}" + ("" if deck.exists() else f"; {(r.stdout + r.stderr)[-300:]}")):
        return
    page = deck.read_text()
    n_sc, n_ban = page.count("class='scene'"), page.count("class='drybar'")
    check("dry: body class 'dry' and a DRY RUN banner on every scene", "<body class='dry'>" in page and n_ban == n_sc == len(SCENES),
          f"{n_sc} scenes, {n_ban} banners")
    return deck


def browser():
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        check("playwright available (pip install playwright; python -m playwright install chromium)", False)
        return None
    return sync_playwright


def d4(sp, path, R):
    print("D4 browser")
    S = R["summary"]
    with sp() as p:
        b = p.chromium.launch()
        pg = b.new_page(viewport={"width": 1920, "height": 1080}, reduced_motion="reduce")
        errs = []
        pg.on("pageerror", lambda e: errs.append(str(e)))
        reqs = []
        pg.on("request", lambda r: reqs.append(r.url))
        pg.goto(path.as_uri() + "#s6")
        pg.wait_for_timeout(300)
        check("no page errors", not errs, "; ".join(errs)[:300])
        a, c, rt = (re.sub(r"\s", "", pg.inner_text(k)) for k in ("#v6a", "#v6c", "#v6r"))
        exp = (f"{S['agree']}/{S['n']}", f"{S['cos_min']:.6f}", f"{S['npu_mean_ms']:.2f}ms")
        check("rendered KPIs match results.json", (a, c, rt) == exp, f"{a}, {c}, {rt}")
        pg.goto(path.as_uri() + "#s1")
        pg.reload()
        pg.keyboard.press("ArrowRight")
        h1 = pg.evaluate("location.hash")
        pg.keyboard.press("5")
        h2 = pg.evaluate("location.hash")
        check("keys: right moves to #s2, '5' jumps to #s5", (h1, h2) == ("#s2", "#s5"), f"{h1}, {h2}")
        pg.wait_for_timeout(800)
        pg.keyboard.press("1"); pg.keyboard.press("0")  # noqa: E702
        h10 = pg.evaluate("location.hash")
        pg.wait_for_timeout(800)
        pg.keyboard.press("1"); pg.keyboard.press("1")  # noqa: E702
        h11 = pg.evaluate("location.hash")
        check("keys: '1 0' jumps to #s10, '1 1' to #s11", (h10, h11) == ("#s10", "#s11"), f"{h10}, {h11}")
        interact(pg, path)
        over = {}
        for sid, _, _ in SCENES:
            pg.goto(path.as_uri() + "#" + sid)
            pg.reload()
            ms = pg.evaluate("maxStep(scenes[idx])")
            for _ in range(ms):
                pg.keyboard.press("ArrowRight")
            pg.wait_for_timeout(100)
            bad = pg.evaluate("""() => { const sc = document.querySelector('.scene.on'); const out = [];
              for (const el of sc.querySelectorAll('*')) { if (el.closest('svg') && el.tagName !== 'svg') continue;
                const r = el.getBoundingClientRect(); if (!r.width || !r.height) continue;
                if (r.left < -1 || r.top < -1 || r.right > 1921 || r.bottom > 1081) out.push((el.id || el.className || el.tagName) + ' ' + Math.round(r.right) + 'x' + Math.round(r.bottom)); }
              return out; }""")
            if bad:
                over[sid] = bad[:3]
        check("no element overflows the 1920x1080 stage (every scene, final step)", not over, json.dumps(over)[:400])
        foreign = [u for u in reqs if not (u.startswith("file:") or u.startswith("data:"))]
        check("file:// deck requests nothing but file: and data:", not foreign, f"{len(reqs)} requests" + (f"; {foreign[:3]}" if foreign else ""))
        b.close()


def interact(pg, path):
    """Mouse and slider use inside scenes 2 and 5 changes the scene, never the slide."""
    pg.goto(path.as_uri() + "#s2")
    pg.reload()
    final = [pg.inner_text(k) for k in ("#txN", "#txP", "#txS")]  # reduced motion: the final state at once
    pg.focus("#txres")
    pg.keyboard.press("Home")
    small = [pg.inner_text(k) for k in ("#txN", "#txP", "#txS")]
    pg.keyboard.press("ArrowRight")
    side = pg.inner_text("#txrv")
    h2 = pg.evaluate("location.hash")
    pg.keyboard.press("Escape")
    pg.keyboard.press("r")  # replay: reduced motion goes straight to the final state again
    again = pg.inner_text("#txN")
    check("scene 2: timelapse ends at 1024 px; slider keys scrub it, not the slide; r replays",
          final == ["4,096", "16,777,216", "8,192"] and small == ["196", "38,416", "392"] and side == "256 px" and h2 == "#s2" and again == "4,096",
          f"final {final}, Home {small}, ArrowRight {side}, hash {h2}, after r {again}")
    mp = pg.context.browser.new_page(viewport={"width": 1920, "height": 1080}, reduced_motion="no-preference")
    mp.goto(path.as_uri() + "#s2")  # motion on: the timelapse starts at 224 px and runs
    mp.wait_for_timeout(300)
    early = mp.evaluate("TX.side")
    mp.wait_for_timeout(7400)
    late = mp.evaluate("[TX.side, TX.raf]")
    mp.close()
    check("scene 2 with motion: starts near 224 px and holds 1024 px after about 7 s", early < 300 and late == [1024, 0],
          f"{early:.0f} px at 0.3 s, {late[0]:.0f} px at 7.7 s")
    pg.goto(path.as_uri() + "#s5")
    pg.reload()
    pg.wait_for_timeout(200)
    pg.click("#w5tgrid")
    pg.click("#w5tovl")
    pg.click("#w5play")  # the scene auto-plays only without reduced motion: this click starts it
    playing = pg.evaluate("timer !== null")
    pg.click("#w5play")
    paused = pg.evaluate("timer === null")
    pg.evaluate("show(0)")
    pg.focus("#w5scrub")
    pg.keyboard.press("ArrowRight")
    pg.keyboard.press("ArrowRight")
    pg.keyboard.press("ArrowRight")
    k = pg.evaluate("cur")
    on = pg.evaluate("[$('w5grid').classList.contains('on'), $('w5ovl').classList.contains('on')]")
    cells = pg.evaluate("Array.from($('w5ovl').children).filter(c => c.style.background).length")
    pg.click("#w5track", position={"x": 1200, "y": 30})
    k2 = pg.evaluate("cur")
    h5 = pg.evaluate("location.hash")
    check("scene 5: toggles, Play / Pause, scrubber and timeline work without leaving the slide",
          on == [True, True] and cells == 196 and playing and paused and k == 3 and k2 > 3 and h5 == "#s5",
          f"grid/overlay {on}, {cells} overlay cells, play {playing}, pause {paused}, scrub to {k}, timeline to {k2}, hash {h5}")


def d5(sp, R, thumbs):
    print("D5 wall-clock path")
    W = copy.deepcopy(R)
    call = W["summary"]["overhead"]["call_ms"] or 3000.0
    n = W["summary"]["n"]
    for f in W["frames"]:
        f["npu_ms"] = call / n
    W["latency"].update(method="wall", label="wall-clock incl. overhead, runtime timer unavailable")
    W["summary"].update(npu_mean_ms=call / n, npu_median_ms=call / n, npu_p95_ms=call / n, within_budget=0)
    path = SCRATCH / "wall_deck.html"
    path.write_text(render_deck(W, thumbs), encoding="utf-8")
    with sp() as p:
        b = p.chromium.launch()
        pg = b.new_page(viewport={"width": 1920, "height": 1080}, reduced_motion="reduce")
        pg.goto(path.as_uri() + "#s6")
        pg.wait_for_timeout(200)
        cls, txt, warn = pg.get_attribute("#k6r", "class"), pg.inner_text("#k6r"), pg.inner_text("#warn6")
        fills = pg.evaluate("Array.from(document.querySelectorAll('#c6 .bar:not(.warm)')).map(r => r.getAttribute('fill'))")
        check("Real-time KPI amber 'not graded' with the timer note",
              cls == "pill near" and txt == "not graded" and "runtime timer unavailable; wall-clock incl. load and writes" in warn,
              f"{cls} / {txt} / {warn}")
        check("no graded bars on the wall path", fills and all(f == "#C9D3E3" for f in fills), f"{len(fills)} bars, fills {set(fills)}")
        rv = pg.inner_text("#r9r") if pg.evaluate("!!document.getElementById('r9r')") else ""
        check("scene 9 does not quote a wall time as this run's NPU time", rv == "not timed", rv)
        b.close()


LABEL_CLIP = "06_label_change_corgi_to_sports_car.mp4"
CONTRACT = {"run", "summary", "latency", "adb", "frames", "rebuilt_from", "map0"}
FRAME_KEYS = {"i", "p", "h", "m", "c", "ms", "w", "t3p", "t3h", "mp", "mh", "img"}


def http(url, data=None, ctype="application/json"):
    req = urllib.request.Request(url, data=data, headers={"Content-Type": ctype} if data is not None else {})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, r.read(), r.headers.get("Content-Type", "")
    except urllib.error.HTTPError as e:
        return e.code, e.read(), e.headers.get("Content-Type", "")


def sse(url, timeout=180):
    """Events of the current run until done / error."""
    evs, t0 = [], time.time()
    with urllib.request.urlopen(url, timeout=timeout) as r:
        for raw in r:
            line = raw.decode().strip()
            if line.startswith("data: "):
                evs.append(json.loads(line[6:]))
                if evs[-1]["type"] in ("done", "error"):
                    break
            if time.time() - t0 > timeout:
                break
    return evs


def d6(sp, run):
    print("D6 deck_server.py --dry")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    out_root = SCRATCH / "server_out"
    out_root.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, TZ="Asia/Kolkata", PY=sys.executable)
    srv = subprocess.Popen([sys.executable, str(DEMO / "deck_server.py"), "--port", str(port), "--dry", "--run", str(run),
                            "--out-root", str(out_root)], env=env, stdout=open(SCRATCH / "server.log", "w"), stderr=subprocess.STDOUT)
    try:
        for _ in range(100):
            try:
                if http(base + "/api/health")[0] == 200:
                    break
            except OSError:
                time.sleep(0.1)
        code, body, _ = http(base + "/api/clips")
        clips = json.loads(body)["clips"] if code == 200 else []
        names = [c["file"] for c in clips]
        check("/api/clips lists the clips with credits", code == 200 and LABEL_CLIP in names and all(c["credit"] for c in clips),
              f"{len(clips)} clips")
        pc, pb, pt = http(base + "/clips/" + LABEL_CLIP.replace(".mp4", ".jpg"))
        check("poster served as JPEG", pc == 200 and pt.startswith("image/jpeg") and pb[:2] == b"\xff\xd8", f"{len(pb):,} B")
        code, body, _ = http(base + "/")
        page = body.decode()
        ext = external_refs(page)
        check("GET / serves the deck (applyRun, no external refs)", code == 200 and "function applyRun(d)" in page and not ext,
              f"{len(page.encode()):,} B")
        c1, b1, _ = http(base + "/api/run", json.dumps({"clip": LABEL_CLIP}).encode())
        c2, _, _ = http(base + "/api/run", json.dumps({"clip": LABEL_CLIP}).encode())
        check("POST /api/run: 202, then 409 while busy", (c1, c2) == (202, 409), f"{c1}, {c2}")
        evs = sse(base + "/api/stream")
        starts = [e["stage"] for e in evs if e["type"] == "stage" and e["state"] == "start"]
        dones = [e["stage"] for e in evs if e["type"] == "stage" and e["state"] == "done"]
        order = ["decode", "laptop", "push", "npu", "pull", "results"]
        mono = all(a["ms"] <= b["ms"] for a, b in zip(evs, evs[1:]))
        last = evs[-1] if evs else {}
        check("SSE: six stages in order, then done", starts == order and dones == order and mono and last.get("type") == "done",
              f"starts {starts}; end {last.get('type')} at {last.get('ms')} ms" + (f"; {last.get('message')}" if last.get("type") == "error" else ""))
        rid = last.get("run")
        if rid:
            code, body, _ = http(f"{base}/api/run/{rid}/data")
            D = json.loads(body)
            R = json.loads((out_root / rid / "results.json").read_text())
            ok_keys = set(D) == CONTRACT and all(set(f) == FRAME_KEYS for f in D["frames"])
            same = all(f"{a['cosine']:.6f}" == f"{b['c']:.6f}" and f"{a['npu_ms']:.2f}" == f"{b['ms']:.2f}"
                       for a, b in zip(R["frames"], D["frames"])) and len(R["frames"]) == len(D["frames"])
            same = same and f"{R['summary']['cos_min']:.6f}" == f"{D['summary']['cos_min']:.6f}" and \
                f"{R['summary']['npu_mean_ms']:.2f}" == f"{D['summary']['npu_mean_ms']:.2f}"
            check("run data: applyRun contract and equal to results.json", code == 200 and ok_keys and same,
                  f"{rid}, {len(D['frames'])} frames, cos_min {D['summary']['cos_min']:.6f}")
            labs = [f["h"] for f in D["frames"]]
            changes = sum(1 for a, b in zip(labs, labs[1:]) if a != b)
            check("label-change clip: one change, phone follows", changes == 1 and [f["p"] for f in D["frames"]] == labs,
                  f"{labs[0]} -> {labs[-1]}, {changes} change")
            fmt = "%Y%m%d_%H%M%S"
            gap = abs((datetime.datetime.strptime(D["run"]["timestamp"], fmt) - datetime.datetime.strptime(rid[6:], fmt)).total_seconds())
            ist = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=5, minutes=30))).replace(tzinfo=None)
            age = abs((ist - datetime.datetime.strptime(D["run"]["timestamp"], fmt)).total_seconds())
            check("run stamped in IST (+0530): folder and timestamp agree, both IST now", D["run"].get("tz") == "+0530" and gap <= 5 and age < 900,
                  f"{rid} / {D['run']['timestamp']} {D['run'].get('tz')}, {age:.0f} s old")
        c3, _, _ = http(base + "/api/run", json.dumps({"clip": "nope.mp4"}).encode())
        c4, b4, _ = http(base + "/api/runs")
        check("unknown clip 400; /api/runs answers (live runs only)", c3 == 400 and c4 == 200 and "runs" in json.loads(b4), f"{c3}, {c4}")
        if sp:
            with sp() as p:
                b = p.chromium.launch()
                pg = b.new_page(viewport={"width": 1920, "height": 1080}, reduced_motion="reduce")
                reqs, errs = [], []
                pg.on("request", lambda r: reqs.append(r.url))
                pg.on("pageerror", lambda e: errs.append(str(e)))
                pg.goto(base + "/#sP")
                pg.wait_for_selector(f"button.tile[data-clip='{LABEL_CLIP}']")
                pg.click(f"button.tile[data-clip='{LABEL_CLIP}']")
                pg.wait_for_function("location.hash === '#s4'", timeout=180000)
                h4, h5 = pg.inner_text("#s4h2"), pg.evaluate("document.getElementById('w5h2').textContent")
                check("browser: tile click runs the clip and lands on scene 4 with the new run",
                      h4.startswith("Dry run") and "agree on all" in h5 and not errs, f"{h4[:60]} / {h5}" + (f"; errors {errs}" if errs else ""))
                with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as t:
                    t.write(b"\x00\x00\x00\x18ftypisom" + b"\x00" * 4096)
                pg.goto(base + "/#sP")
                pg.reload()
                pg.wait_for_selector("#pFile", state="attached")
                pg.set_input_files("#pFile", t.name)
                pg.wait_for_selector("#sP.error", timeout=120000)
                why, tail = pg.inner_text("#pWhy"), pg.inner_text("#pTail")
                check("browser: a broken upload shows the error and the log tail", why.startswith("The run stopped") and len(tail.splitlines()) >= 3,
                      why[:90])
                Path(t.name).unlink()
                foreign = [u for u in reqs if not (u.startswith(base) or u.startswith("data:"))]
                check("served page requests nothing outside the server", not foreign, f"{len(reqs)} requests" + (f"; {foreign[:3]}" if foreign else ""))
                b.close()
    finally:
        srv.terminate()
        srv.wait(timeout=10)


SCENE_ORDER = ["s1", "s2", "s3", "sP", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "s11", "sA1", "sA2", "sA3"]
REPORT_NUMBERS = ["0.283", "0.063", "0.9968", "7.78", "52.4", "2,288", "64.5", "26.7", "118.2", "56.8",
                  "0.999995", "33/50", "50/50", "85%", "about 7%"]
# moved off the screens in P7: they must live on in the presenter notes of the named scene
NOTE_NUMBERS = {"s8": ["521.0", "23,007", "118.2", "byte-identical to SNPE FP32 on 50/50"], "s9": ["33/50", "118.2"],
                "s10": ["What's next?", "HOFAR"], "s11": ["HOFAR", "Q-shift", "25 ms"]}
S11_ONLY = "Thank you Lakshit Tanwar and Aditya Pradhan github.com/MagnumSolis/rwkv-edge"
FORBIDDEN = ["0.994", "AI Hub", "4.76", "watt", "Coming in the next build", "placeholder", "TODO", "lorem",
             "startup", "start-up", "commercial", "product", "market", "customer", "monetis", "monetiz"]
# moved from the deleted 'honest notes' scene into the Q&A of scenes 6 and 9
NOTE_POINTS = {"laptop faster": "laptop CPU is faster", "ESRGAN NPU": "294 to 303 ms", "ESRGAN CPU": "about 1.2 s",
               "no power": "Power was not measured", "batch over USB": "over USB as one batch"}
S9_ONCE = ["0.999995", "0.9968", "7.78", "52.4", "26.7", "85%", "about 7%"]


def visible(page):
    """Visible text per scene: no tags, attributes, SVG coordinates, image data or the (hidden) dry-run banner."""
    raw = dict(re.findall(r"<section class='scene' id='(\w+)'(.*?)</section>", page, re.S))
    raw = {k: re.sub(r"<div class='drybar'>.*?</div>", " ", v, flags=re.S) for k, v in raw.items()}
    return {k: re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", v.split(">", 1)[1] if ">" in v else v)) for k, v in raw.items()}


def d8(page):
    print("D8 story scenes")
    secs = visible(page)
    order = [sid for sid, _, _ in SCENES]
    check("scene list and order: 1, 2, 3, P, 4 to 11, A1 to A3", order == SCENE_ORDER and all(s in secs for s in order),
          " ".join(order))
    notes = {k: v.replace("&#x27;", "'").replace("&#39;", "'").replace("&amp;", "&")
             for k, v in re.findall(r"<section class='scene' id='(\w+)'[^>]*data-notes='([^']*)'", page)}
    bad = [f for f in FORBIDDEN if any(f.lower() in h.lower() for h in list(secs.values()) + list(notes.values()))]
    check("no placeholder text, host-emulation, AI Hub, power or commercial claims (screens and notes)", not bad, f"found {bad}" if bad else "")
    absent = [n for n in REPORT_NUMBERS if not any(n in h for h in secs.values())]
    unlabelled = [(sid, n) for sid, h in secs.items() for n in REPORT_NUMBERS if n in h and "report" not in h.lower()]
    check("every report number is on screen, in a scene that labels it 'report'", not absent and not unlabelled,
          f"{len(REPORT_NUMBERS)} numbers" + (f"; absent {absent}" if absent else "") + (f"; unlabelled {unlabelled[:4]}" if unlabelled else ""))
    no_illu = [sid for sid in ("s2", "s3", "s7") if "illustration" not in secs.get(sid, "").lower()]
    scan = "scan" in secs.get("s3", "") and "sweep: illustration" in secs.get("s3", "")
    check("'illustration' on scenes 2 (cost formulas), 3 (the scan sweep) and 7", not no_illu and scan, f"missing on {no_illu}" if no_illu else "")
    raw = {sid: page.split(f"id='{sid}'", 1)[1].split("</section>", 1)[0] for sid in ("s2", "s8", "s9")}
    s2 = secs.get("s2", "")
    old2 = [w for w in ("Decay", "id='wkw'", "id='wksv'", "data-g=", "made up") if w in raw["s2"]]
    new2 = [w for w in ("id='txbox'", "id='txgrid'", "id='txsv'", "id='txq'", "id='txl'", "id='txN'", "id='txP'", "id='txS'",
                        "id='txres' class='rng' type='range' min='224' max='1024'") if w not in raw["s2"]]
    # growth is quadratic vs linear; 'exponential' must not describe it (scene 7's e^k 'exponentials' are the maths, not growth)
    words = "quadratic" in s2 and "linear" in s2 and "exponential" not in (s2 + notes.get("s2", "")).lower()
    check("scene 2: timelapse (image, grid, curves, counters, scrub slider); no arcs, toggle or decay; quadratic vs linear, never exponential",
          not old2 and not new2 and words, (f"old {old2}; " if old2 else "") + (f"missing {new2}" if new2 else "") or "ok")
    s9 = secs.get("s9", "")
    rt = [w for w in ("SNPE", "for context", "runtime comparison", "Speed profile:", "Top-1") if w in s9]
    twice = [(n, s9.count(n)) for n in S9_ONCE if s9.count(n) != 1]
    blocks = raw["s9"].count("class='rb'")
    check("scene 9: three result blocks, no table, each number once, no runtime comparison, 'this run, live on the phone'",
          "<table" not in raw["s9"] and blocks == 3 and not rt and not twice and "This run, live on the phone" in s9,
          (f"found {rt}; " if rt else "") + (f"counts {twice}" if twice else f"{blocks} blocks, {len(S9_ONCE)} numbers once each"))
    s8 = secs.get("s8", "")
    gone8 = [w for w in ("118.2", "521.0", "23,007", "journey", "Illustration", "mixed") if w in s8]
    need8 = [w for w in ("Dispatch-bound, not compute-bound", "about 48 ms launching 2,288 ops, one at a time", "maths", "56.8", "64.5",
                         "26.7", "25 ms target", "33.3 ms frame", "Near miss", "about 12%") if w not in s8]
    check("scene 8: three steps (two bars, the split bar, one NPU job); no mixed bar, train or journey line",
          not gone8 and not need8 and raw["s8"].count("data-step='1'") == 1 and raw["s8"].count("data-step='2'") == 1,
          (f"still there {gone8}; " if gone8 else "") + (f"missing {need8}" if need8 else "") or "ok")
    s11 = secs.get("s11", "").strip()
    check("scene 11: only 'Thank you', the names and the repo", s11 == S11_ONLY, s11[:120])
    lost = [(s, w) for s, ws in NOTE_NUMBERS.items() for w in ws if w not in notes.get(s, "")]
    check("what left scenes 8, 9, 11 is in the presenter notes (cumsum journey, mixed 118.2, top-1, next semester)", not lost,
          f"missing {lost}" if lost else f"{sum(len(v) for v in NOTE_NUMBERS.values())} items")
    s10 = secs.get("s10", "")
    n_svg = page.split("id='s10'", 1)[1].split("</section>", 1)[0].count("<svg")
    check("scene 10: possibilities, clearly not built, drawn icons", "None of these applications is built yet" in s10 and n_svg >= 8,
          f"{n_svg} inline SVG icons")
    s5raw = page.split("id='s5'", 1)[1].split("</section>", 1)[0]
    feats = {"grid toggle": "id='w5tgrid'", "overlay toggle": "id='w5tovl'", "overlay layer": "id='w5ovl'", "Play button": "id='w5play'",
             "scrubber": "id='w5scrub' class='rng' type='range'", "full screen": "id='w5full'", "legend": "strong vote for the top class",
             "banner": "id='w5match'", "timeline": "id='w5track'", "gauge": "id='w5lim'", "two maps": "id='w5mp'"}
    miss = [k for k, v in feats.items() if v not in s5raw]
    check("scene 5: the old player's features are present", not miss, f"{len(feats)} features" + (f"; missing {miss}" if miss else ""))
    gone = [k for k, v in NOTE_POINTS.items() if not any(v in notes.get(s, "") for s in ("s6", "s9"))]
    check("old honest-notes points live on as Q&A in the notes of scenes 6 and 9", not gone, f"missing {gone}" if gone else f"{len(NOTE_POINTS)} points")
    timed = dict(re.findall(r"<section class='scene' id='(\w+)'[^>]*data-secs='(\d+)'", page))
    thin = [sid for sid, _, _ in SCENES if notes.get(sid, "").count("\n") < 1 or "Q:" not in notes.get(sid, "")]
    total = sum(int(v) for v in timed.values())
    check("presenter notes on every scene: 2+ lines with a likely question; talk about 9 minutes",
          not thin and len(timed) == len(SCENES) and 510 <= total <= 570,
          f"talk plan {total // 60}:{total % 60:02d} over {sum(1 for v in timed.values() if int(v))} timed scenes" + (f"; thin {thin}" if thin else ""))


def d7(sp, path):
    print("D7 file:// fallback")
    with sp() as p:
        b = p.chromium.launch()
        pg = b.new_page(viewport={"width": 1920, "height": 1080})
        pg.goto(path.as_uri() + "#sP")
        pg.wait_for_timeout(300)
        note = pg.inner_text("#pNote")
        check("scene P without a server: 'Start deck_server.py for live runs'", "Start deck_server.py for live runs" in note, note[:80])
        b.close()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default=str(DEFAULT_RUN))
    a = ap.parse_args(argv)
    run = Path(a.run).expanduser()
    SCRATCH.mkdir(parents=True, exist_ok=True)
    R, thumbs = load(run)
    page = render_deck(R, thumbs)
    path = SCRATCH / "deck.html"
    path.write_text(page, encoding="utf-8")
    print(f"run {run} ({R['run']['mode']}, {R['latency']['method']}); deck {path}")
    d1(page)
    d2(page, R)
    d8(page)
    d3()
    sp = browser()
    if sp:
        d4(sp, path, R)
        d5(sp, R, thumbs)
        d7(sp, path)
    d6(sp, run)
    print(f"DECK: {'PASS' if all(RES) else 'FAIL'} ({sum(RES)}/{len(RES)} checks)")
    return 0 if all(RES) else 1


if __name__ == "__main__":
    sys.exit(main())
