#!/usr/bin/env python3
"""Screenshot every deck scene at its final build step (Playwright Chromium), plus a contact sheet.

    python 3_edge_demo/deck_shots.py DECK_HTML --out DIR [--sizes 1920x1080,1280x720] [--sheet PNG] [--wait-ms 1600]

For a design review: Bahnschrift must be installed for Chromium (WSL: copy
/mnt/c/Windows/Fonts/bahnschrift.ttf into ~/.fonts and run fc-cache). The page is not changed.
"""
import argparse
import sys
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from deck_page import SCENES  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("deck")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sizes", default="1920x1080,1280x720")
    ap.add_argument("--sheet", default=None, help="contact sheet PNG of the first size")
    ap.add_argument("--wait-ms", type=int, default=1600, help="let the scene's build finish before the shot")
    a = ap.parse_args(argv)
    from playwright.sync_api import sync_playwright
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    uri = Path(a.deck).expanduser().resolve().as_uri()
    sizes = [tuple(int(v) for v in s.split("x")) for s in a.sizes.split(",")]
    shots = {}
    with sync_playwright() as p:
        b = p.chromium.launch()
        for w, h in sizes:
            pg = b.new_page(viewport={"width": w, "height": h})
            for k, (sid, title, _) in enumerate(SCENES):
                pg.goto(f"{uri}#{sid}")
                pg.reload()
                for _ in range(pg.evaluate("maxStep(scenes[idx])")):
                    pg.keyboard.press("ArrowRight")
                pg.wait_for_timeout(a.wait_ms)
                if sid == "s5":
                    pg.keyboard.press("k")  # pause the player so the shot is a stable frame
                f = out / f"{w}x{h}_{k + 1:02d}_{sid}.png"
                pg.screenshot(path=str(f))
                shots.setdefault((w, h), []).append((f, sid, title))
            pg.close()
        b.close()
    print(f"[shots] {sum(len(v) for v in shots.values())} PNGs in {out}")
    if a.sheet:
        lst = shots[sizes[0]]
        cols, tw = 4, 640
        th = round(tw * sizes[0][1] / sizes[0][0])
        rows = (len(lst) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * tw + (cols + 1) * 12, rows * (th + 34) + 12), (14, 22, 38))
        d = ImageDraw.Draw(sheet)
        for i, (f, sid, title) in enumerate(lst):
            x, y = 12 + (i % cols) * (tw + 12), 12 + (i // cols) * (th + 34)
            im = Image.open(f).convert("RGB").resize((tw, th), Image.LANCZOS)
            sheet.paste(im, (x, y + 22))
            d.text((x, y + 4), f"{sid}  {title}", fill=(255, 255, 255))
        Path(a.sheet).parent.mkdir(parents=True, exist_ok=True)
        sheet.save(a.sheet)
        print(f"[sheet] {a.sheet} ({sheet.size[0]}x{sheet.size[1]})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
