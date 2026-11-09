#!/usr/bin/env python3
"""Render the shared poster/report figures (300 dpi):

  figs/pipeline.png  pipeline / block diagram (report Figure 1, poster Methodology)
  figs/cosine.png    on-device cosine vs FP32 for all six variants, with the 0.98 gate

Numbers are copied from docs/14-final-results.md (sections 2 and 8). Edit doc 14 first.

Usage: python scripts/method_figs.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

FIGS = Path(__file__).resolve().parents[1] / "figs"
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e4e3df"
BLUE = "#2a78d6"   # cumsum graph / host stages
ORANGE = "#eb6834"  # unrolled graph
BLUE_TINT = "#e7f0fb"
GATE = "#d03b3b"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                     "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2})


def pipeline():
    # (title, detail lines, stage group)
    stages = [
        ("1. Export", "VRWKV-Tiny\nhead stripped\nONNX opset 18\n224×224×3\n23,007 ops", "host"),
        ("2. Reformulate", "Bi-WKV scan as\nprefix sum\nchunk-16 cumsums\n2,288 ops\nbit-exact", "host"),
        ("3. Quantize", "mixed PTQ\nINT8 weights\nINT16 activations\nImageNet-val\ncalibration", "host"),
        ("4. Deploy", "DLC container\nSNPE-HTP\nruntime\nraw NHWC\ntensors", "device"),
        ("5. Measure", "headless ADB\n50 frames\ncosine vs FP32\non device outputs\nhost-side timing", "device"),
    ]
    fig, ax = plt.subplots(figsize=(9.2, 2.4), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 2.4)
    ax.axis("off")
    w, h, gap, y0 = 1.86, 1.72, 0.38, 0.04
    x = 0.12
    centers = []
    for title, detail, group in stages:
        face = BLUE_TINT if group == "host" else "#fdeee6"
        edge = BLUE if group == "host" else ORANGE
        ax.add_patch(FancyBboxPatch((x, y0), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc=face, ec=edge, lw=1.6))
        ax.text(x + w / 2, y0 + h - 0.16, title, ha="center", va="top", fontsize=11,
                fontweight="bold", color=INK)
        ax.text(x + w / 2, y0 + h - 0.52, detail, ha="center", va="top", fontsize=9.4,
                color=INK, linespacing=1.3)
        centers.append((x, x + w))
        x += w + gap
    for (_, r), (l, _) in zip(centers[:-1], centers[1:]):
        ax.add_patch(FancyArrowPatch((r + 0.03, y0 + h / 2), (l - 0.03, y0 + h / 2),
                                     arrowstyle="-|>", mutation_scale=16, lw=1.6, color=INK2))
    ax.text(centers[0][0], 2.17, "Host: Ubuntu 24.04, PyTorch, ONNX, QAIRT 2.51",
            fontsize=9, color=BLUE, fontweight="bold", va="center")
    ax.text(centers[3][0], 2.17, "Device: OnePlus 15R, Hexagon HTP v81",
            fontsize=9, color=ORANGE, fontweight="bold", va="center")
    fig.tight_layout(pad=0.3)
    out = FIGS / "pipeline.png"
    fig.savefig(out, dpi=300, facecolor=SURFACE)
    print(f"wrote {out}")


def cosine():
    rows = [  # label, graph, cosine (doc 14 section 2)
        ("FP32, unrolled", "unrolled", 0.999993),
        ("naive INT8, unrolled", "unrolled", 0.283),
        ("mixed INT16+clip, unrolled*", "unrolled", 0.316),
        ("FP32, cumsum", "cumsum", 0.999995),
        ("naive INT8, cumsum", "cumsum", 0.063),
        ("mixed INT16/INT8, cumsum", "cumsum", 0.9968),
    ]
    fig, ax = plt.subplots(figsize=(7.6, 3.9), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ys = list(range(len(rows)))[::-1]
    for y, (label, graph, c) in zip(ys, rows):
        color = BLUE if graph == "cumsum" else ORANGE
        ax.barh(y, c, height=0.58, color=color, linewidth=0, zorder=3)
        txt = f"{c:g}" if c > 0.98 else f"{c:g}  collapsed"
        ax.text(c + 0.012, y, txt, va="center", ha="left", fontsize=9, color=INK, zorder=4,
                fontweight="bold" if label.startswith("mixed INT16/INT8") else "normal")
    ax.axvline(0.98, color=GATE, lw=1.6, ls=(0, (4, 3)), zorder=5)
    ax.text(0.975, len(rows) - 0.35, "gate ≥ 0.98", color=GATE, ha="right", va="bottom", fontsize=9)
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows], color=INK)
    ax.set_xlim(0, 1.32)
    ax.set_ylim(-0.6, len(rows) - 0.1)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("Cosine similarity vs FP32 (on-device outputs)", color=INK)
    ax.grid(True, axis="x", color=GRID, lw=0.8, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_bounds(0, 1.0)
    ax.set_title("Naive INT8 collapses; 16-bit activations on the recurrence pass",
                 loc="left", fontsize=10.5, color=INK)
    fig.text(0.01, 0.01, "Blue = cumsum graph (real ImageNet-val frames), orange = unrolled graph. "
             "*invalid, 8-bit flavor. Source: docs/14 section 2.", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    out = FIGS / "cosine.png"
    fig.savefig(out, dpi=300, facecolor=SURFACE)
    print(f"wrote {out}")


if __name__ == "__main__":
    FIGS.mkdir(parents=True, exist_ok=True)
    pipeline()
    cosine()
