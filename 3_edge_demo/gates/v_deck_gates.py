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
Each check prints PASS/FAIL with numbers; exit 1 if any fails. Scratch: ~/rwkv-work/demo_out/gates_deck_<ts>/.
"""
import argparse
import copy
import datetime
import json
import re
import subprocess
import sys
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


def load(run):
    R = json.loads((run / "results.json").read_text())
    thumbs = [(run / "thumbs" / f"frame_{i:03d}.jpg").read_bytes() for i in range(R["summary"]["n"])]
    return R, thumbs


def ddata(page):
    m = re.search(r"<script type='application/json' id='ddata'>(.*?)</script>", page, re.S)
    return json.loads(m.group(1).replace("<\\/", "</")) if m else None


def d1(page):
    print("D1 static")
    ext = re.findall(r"""(?:src|href)\s*=\s*['"](?!data:|#)[^'"]+""", page)
    check("offline: no external src/href, no <script src>, no <link>",
          not ext and "<script src" not in page and "<link" not in page, f"{len(ext)} external refs")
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
        pg.goto(path.as_uri() + "#s6")
        pg.wait_for_timeout(300)
        check("no page errors", not errs, "; ".join(errs)[:300])
        a, c, rt = pg.inner_text("#v6a"), pg.inner_text("#v6c"), pg.inner_text("#v6r")
        exp = (f"{S['agree']}/{S['n']}", f"{S['cos_min']:.6f}", f"{S['npu_mean_ms']:.2f} ms")
        check("rendered KPIs match results.json", (a, c, rt) == exp, f"{a}, {c}, {rt}")
        pg.goto(path.as_uri() + "#s1")
        pg.reload()
        pg.keyboard.press("ArrowRight")
        h1 = pg.evaluate("location.hash")
        pg.keyboard.press("5")
        h2 = pg.evaluate("location.hash")
        check("keys: right moves to #s2, '5' jumps to #s5", (h1, h2) == ("#s2", "#s5"), f"{h1}, {h2}")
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
        b.close()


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
        rv = pg.inner_text("#r12r") if pg.evaluate("!!document.getElementById('r12r')") else ""
        check("scene 12 does not quote a wall time as NPU time", rv == "not timed", rv)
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
    d3()
    sp = browser()
    if sp:
        d4(sp, path, R)
        d5(sp, R, thumbs)
    print(f"DECK: {'PASS' if all(RES) else 'FAIL'} ({sum(RES)}/{len(RES)} checks)")
    return 0 if all(RES) else 1


if __name__ == "__main__":
    sys.exit(main())
