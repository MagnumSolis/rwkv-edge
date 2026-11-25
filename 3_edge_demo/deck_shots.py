#!/usr/bin/env python3
"""Screenshot deck scenes at their final build step (Playwright Chromium), plus a contact sheet.

    python 3_edge_demo/deck_shots.py DECK [--out DIR] [--sizes 1920x1080,1280x720] [--scenes s1,s5,...]
                                         [--prefix NAME] [--p-states] [--sheet PNG [--sheet-from DIR]]

DECK is a deck.html path or a deck_server.py URL (http://127.0.0.1:8765/). With --p-states (URL only,
and only against a server started with --dry) it also shoots scene P idle, running, done and error,
and scene 4 of the run it just made: it clicks the label-change clip, then uploads a broken mp4.

Fonts: the projector laptop renders in Bahnschrift. If Chromium here cannot find it, every shot is
laid out in a fallback font and does not match the projector; this script then prints a loud
warning (WSL: copy /mnt/c/Windows/Fonts/bahnschrift.ttf into ~/.fonts and run fc-cache -f).
"""
import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from deck_page import SCENES  # noqa: E402

LABEL_CLIP = "06_label_change_corgi_to_sports_car.mp4"


def font_warning(page_ok):
    fc = shutil.which("fc-list")
    listed = bool(fc) and "bahnschrift" in subprocess.run([fc], capture_output=True, text=True).stdout.lower()
    if page_ok and listed:
        print("[font] Bahnschrift available to Chromium: shots match the projector")
        return True
    bar = "!" * 78
    print(f"{bar}\n[font] WARNING: Bahnschrift is NOT available to Chromium (fc-list: {listed}, page check: {page_ok}).\n"
          f"[font] These screenshots use a fallback font and will NOT match the projector.\n"
          f"[font] Fix (WSL): mkdir -p ~/.fonts && cp /mnt/c/Windows/Fonts/bahnschrift.ttf ~/.fonts/ && fc-cache -f\n{bar}",
          file=sys.stderr, flush=True)
    return False


def shoot_scene(pg, url, sid, path, wait_ms):
    pg.goto(f"{url}#{sid}")
    pg.reload()
    for _ in range(pg.evaluate("maxStep(scenes[idx])")):
        pg.keyboard.press("ArrowRight")
    pg.wait_for_timeout(wait_ms)
    if sid == "s2":
        pg.wait_for_timeout(7000)  # the timelapse: shoot its final state
    if sid == "s5":
        pg.keyboard.press("k")  # pause the player so the shot is a stable frame
    pg.screenshot(path=str(path))


def p_states(pg, url, out, tag):
    """Scene P idle / running / done, scene 4 of the new run, then scene P error. Dry server only."""
    shots = []
    pg.goto(f"{url}#sP")
    pg.reload()
    pg.wait_for_selector("button.tile")
    pg.wait_for_timeout(500)
    shots.append(("sP idle", out / f"{tag}_P1_idle.png"))
    pg.screenshot(path=str(shots[-1][1]))
    pg.click(f"button.tile[data-clip='{LABEL_CLIP}']")
    pg.wait_for_selector("#st_results.on, #sP.done, #sP.error", timeout=120000)
    shots.append(("sP running", out / f"{tag}_P2_running.png"))
    pg.screenshot(path=str(shots[-1][1]))
    pg.wait_for_selector("#sP.done", timeout=120000)
    shots.append(("sP done", out / f"{tag}_P3_done.png"))
    pg.screenshot(path=str(shots[-1][1]))
    pg.wait_for_function("location.hash === '#s4'", timeout=30000)
    pg.wait_for_timeout(1500)
    shots.append(("s4 new run", out / f"{tag}_P4_s4.png"))
    pg.screenshot(path=str(shots[-1][1]))
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as t:
        t.write(b"\x00\x00\x00\x18ftypisom" + b"\x00" * 4096)  # an mp4 header with nothing behind it
    pg.goto(f"{url}#sP")
    pg.reload()
    pg.wait_for_selector("#pFile", state="attached")
    pg.set_input_files("#pFile", t.name)
    pg.wait_for_selector("#sP.error", timeout=120000)
    pg.wait_for_timeout(1200)
    shots.append(("sP error", out / f"{tag}_P5_error.png"))
    pg.screenshot(path=str(shots[-1][1]))
    Path(t.name).unlink()
    return shots


def sheet(files, path, cols=4, tw=640):
    ims = [(Image.open(f).convert("RGB"), label) for label, f in files]
    th = round(tw * ims[0][0].size[1] / ims[0][0].size[0])
    rows = (len(ims) + cols - 1) // cols
    sh = Image.new("RGB", (cols * tw + (cols + 1) * 12, rows * (th + 34) + 12), (14, 22, 38))
    d = ImageDraw.Draw(sh)
    for i, (im, label) in enumerate(ims):
        x, y = 12 + (i % cols) * (tw + 12), 12 + (i // cols) * (th + 34)
        sh.paste(im.resize((tw, th), Image.LANCZOS), (x, y + 22))
        d.text((x, y + 4), label, fill=(255, 255, 255))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sh.save(path)
    print(f"[sheet] {path} ({sh.size[0]}x{sh.size[1]}, {len(ims)} shots)")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("deck")
    ap.add_argument("--out", default="~/rwkv-work/deck_shots")
    ap.add_argument("--sizes", default="1920x1080,1280x720")
    ap.add_argument("--scenes", default=",".join(s[0] for s in SCENES))
    ap.add_argument("--prefix", default="")
    ap.add_argument("--p-states", action="store_true")
    ap.add_argument("--sheet", default=None, help="contact sheet PNG of the shots at the first size")
    ap.add_argument("--wait-ms", type=int, default=1600, help="let the scene's build finish before the shot")
    ap.add_argument("--pdf", default=None, help="write the whole deck as a PDF (print layout: one scene per page, "
                                                "all build steps shown) and take no screenshots")
    a = ap.parse_args(argv)
    from playwright.sync_api import sync_playwright
    if a.pdf:
        url = a.deck if a.deck.startswith("http") else Path(a.deck).expanduser().resolve().as_uri()
        with sync_playwright() as p:
            b = p.chromium.launch()
            pg = b.new_page(viewport={"width": 1920, "height": 1080})
            pg.goto(url)
            font_warning(pg.evaluate("window.DECK_FONT_OK"))
            pg.wait_for_timeout(800)
            pg.emulate_media(media="print", reduced_motion="reduce")
            pg.pdf(path=a.pdf, width="1920px", height="1080px", print_background=True,
                   margin={"top": "0", "right": "0", "bottom": "0", "left": "0"})
            b.close()
        print(f"[pdf] {a.pdf} ({Path(a.pdf).stat().st_size:,} B)")
        return 0
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    served = a.deck.startswith("http")
    url = a.deck.rstrip("/") + "/" if served else Path(a.deck).expanduser().resolve().as_uri()
    if a.p_states:
        if not served:
            raise SystemExit("--p-states needs a deck_server.py URL")
        if not json.load(urllib.request.urlopen(url + "api/health")).get("dry"):
            raise SystemExit("--p-states starts runs: point it at a server started with --dry, never at a live one")
    sizes = [tuple(int(v) for v in s.split("x")) for s in a.sizes.split(",")]
    want = a.scenes.split(",")
    shots = {}
    with sync_playwright() as p:
        b = p.chromium.launch()
        for k, (w, h) in enumerate(sizes):
            pg = b.new_page(viewport={"width": w, "height": h})
            if k == 0:
                pg.goto(url)
                font_warning(pg.evaluate("window.DECK_FONT_OK"))
            for n, (sid, title, _) in enumerate(SCENES):
                if sid in want:
                    f = out / f"{a.prefix}{w}x{h}_{n + 1:02d}_{sid}.png"
                    shoot_scene(pg, url, sid, f, a.wait_ms)
                    shots.setdefault((w, h), []).append((f"{a.prefix}{sid}  {title}", f))
            pg.close()
        if a.p_states:  # after the scene shots: the server's deck changes once a run finishes
            for w, h in sizes:
                pg = b.new_page(viewport={"width": w, "height": h})
                shots.setdefault((w, h), []).extend((f"{a.prefix}{lab}", f) for lab, f in p_states(pg, url, out, f"{a.prefix}{w}x{h}"))
                pg.close()
        b.close()
    print(f"[shots] {sum(len(v) for v in shots.values())} PNGs in {out}")
    if a.sheet:
        sheet(shots[sizes[0]], a.sheet)
    return 0


if __name__ == "__main__":
    sys.exit(main())
