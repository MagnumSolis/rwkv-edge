#!/usr/bin/env python3
"""Re-render the video demo page from a saved run, for design work. No phone, no SDK, no
checkpoint, no numpy: only results.json and thumbs/frame_NNN.jpg of a run folder.

    python 3_edge_demo/render_from_results.py RUN_DIR [--out page.html] [--deck | --deck-only] [--deck-out deck.html]

RUN_DIR is any folder written by video_demo.py (live or dry run), for example the 25 Nov live
run in the GitHub release edge-demo-video-15r-run-2026-11-25 (see VIDEO_DEMO_DESIGN.md).
This calls the same video_page.render_video(R, thumbs) the demo uses, so a design change made
in video_page.py and checked here looks the same in the real demo. Numbers are NOT recomputed:
for that, use video_demo.py --from-run (needs the full run folder and the checkpoint).
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from video_page import render_video  # noqa: E402
from deck_page import render_deck  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--out", default=None, help="output HTML (default RUN_DIR/design_preview.html)")
    ap.add_argument("--deck", action="store_true", help="also write the presentation deck")
    ap.add_argument("--deck-only", action="store_true", help="write only the presentation deck")
    ap.add_argument("--deck-out", default=None, help="deck HTML (default RUN_DIR/deck.html)")
    a = ap.parse_args(argv)
    run = Path(a.run_dir).expanduser().resolve()
    R = json.loads((run / "results.json").read_text())
    n = R["summary"]["n"]
    thumbs = [(run / "thumbs" / f"frame_{i:03d}.jpg").read_bytes() for i in range(n)]
    if not a.deck_only:
        out = Path(a.out).expanduser() if a.out else run / "design_preview.html"
        out.write_text(render_video(R, thumbs), encoding="utf-8")
        print(f"[page] {out.resolve()}  ({out.stat().st_size:,} B, limit 3,000,000 B)")
    if a.deck or a.deck_only:
        dk = Path(a.deck_out).expanduser() if a.deck_out else run / "deck.html"
        dk.parent.mkdir(parents=True, exist_ok=True)
        dk.write_text(render_deck(R, thumbs), encoding="utf-8")
        print(f"[deck] {dk.resolve()}  ({dk.stat().st_size:,} B, limit 3,000,000 B)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
