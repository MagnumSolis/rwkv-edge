#!/usr/bin/env python3
"""Export the deck's presenter notes as speaker notes: one block per scene, in scene order, with the
target time and the cumulative time, the spoken lines, and the likely questions with their answers.

    python 3_edge_demo/export_notes.py [--out-dir /mnt/c/rwkv-demo-clips]

Writes speaker_notes.txt and speaker_notes.pdf (A4, 14 pt) into --out-dir. Reads the notes from the deck's
own source (deck_page.SCENES for order and titles, deck_story.NOTES and SECS), so it never drifts from the
deck and never changes it. The PDF is printed with Playwright Chromium (same setup as deck_shots.py).
"""
import argparse
import html
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import deck_story as ST  # noqa: E402
from deck_page import SCENES  # noqa: E402

PW_LIBS = Path("~/.local/share/pw-libs/root/usr/lib/x86_64-linux-gnu").expanduser()  # Chromium libs without sudo (WSL)


def mmss(s):
    return f"{s // 60}:{s % 60:02d}"


def scenes():
    """[(label, title, secs, start, end, spoken lines, [(question, answer)])] in deck order."""
    out, t = [], 0
    for sid, title, _ in SCENES:
        secs = ST.SECS.get(sid, 0)
        spoken, qa = [], []
        for line in ST.NOTES.get(sid, "").split("\n"):
            line = line.strip()
            if line.startswith("Q:"):
                q, _, a = line[2:].partition(" A:")
                qa.append((q.strip(), a.strip()))
            elif line:
                spoken.append(line)
        out.append((sid[1:], title, secs, t, t + secs, spoken, qa))
        t += secs
    return out, t


def as_text(rows, total):
    timed = sum(1 for r in rows if r[2])
    lines = ["SPEAKER NOTES: Vision-RWKV on a phone NPU", f"Planned talk: {mmss(total)} over {timed} timed scenes. "
             "Appendix scenes (0 s) are for questions only.", ""]
    for label, title, secs, start, end, spoken, qa in rows:
        lines.append(f"Scene {label}: {title}")
        lines.append(f"  Target {secs} s; from {mmss(start)} to {mmss(end)} (cumulative {mmss(end)})" if secs
                     else f"  Questions only (cumulative stays {mmss(end)})")
        lines += [f"  - {s}" for s in spoken]
        for q, a in qa:
            lines += [f"  Likely question: {q}", f"    Answer: {a}"]
        lines.append("")
    return "\n".join(lines)


def as_html(rows, total):
    timed = sum(1 for r in rows if r[2])
    e = html.escape
    blocks = []
    for label, title, secs, start, end, spoken, qas in rows:
        when = (f"Target <b>{secs} s</b>, from {mmss(start)} to <b>{mmss(end)}</b>" if secs
                else f"Questions only; cumulative stays {mmss(end)}")
        qa = "".join(f"<p class='q'><b>Likely question:</b> {e(q)}</p><p class='a'><b>Answer:</b> {e(a)}</p>" for q, a in qas)
        blocks.append(f"<section><h2><span>{e(label)}</span>{e(title)}</h2><p class='t'>{when}</p>"
                      f"<ul>{''.join(f'<li>{e(s)}</li>' for s in spoken)}</ul>{qa}</section>")
    css = """@page{size:A4;margin:16mm 17mm}
body{font-family:Bahnschrift,"Segoe UI",system-ui,sans-serif;font-size:14pt;line-height:1.4;color:#111}
h1{font-size:20pt;margin:0 0 4pt}.lead{margin:0 0 12pt;color:#333}
section{break-inside:avoid;border-top:1.5pt solid #1B2A4A;padding:7pt 0 9pt}
h2{font-size:16pt;margin:0}h2 span{display:inline-block;min-width:2.2em;color:#2E75B6}
.t{margin:2pt 0 4pt;color:#333}ul{margin:0;padding-left:16pt}li{margin:2pt 0}
.q{margin:5pt 0 0}.a{margin:1pt 0 0}"""
    return (f"<!DOCTYPE html><html><head><meta charset='utf-8'><style>{css}</style></head><body>"
            f"<h1>Speaker notes: Vision-RWKV on a phone NPU</h1><p class='lead'>Planned talk <b>{mmss(total)}</b> over "
            f"{timed} timed scenes. Appendix scenes (0 s) are for questions only.</p>{''.join(blocks)}</body></html>")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default="/mnt/c/rwkv-demo-clips")
    a = ap.parse_args(argv)
    out = Path(a.out_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    rows, total = scenes()
    txt = out / "speaker_notes.txt"
    txt.write_text(as_text(rows, total), encoding="utf-8")
    print(f"[txt] {txt}")
    from playwright.sync_api import sync_playwright
    env = dict(os.environ)
    if PW_LIBS.is_dir():
        env["LD_LIBRARY_PATH"] = ":".join(p for p in (str(PW_LIBS), env.get("LD_LIBRARY_PATH", "")) if p)
    pdf = out / "speaker_notes.pdf"
    with sync_playwright() as p:
        b = p.chromium.launch(env=env)
        pg = b.new_page()
        pg.set_content(as_html(rows, total))
        pg.pdf(path=str(pdf), format="A4", print_background=True, prefer_css_page_size=True)
        b.close()
    print(f"[pdf] {pdf} ({pdf.stat().st_size:,} B); talk {mmss(total)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
