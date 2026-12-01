#!/usr/bin/env python3
"""Render the latency/size Pareto plot to figs/pareto.png (300 dpi).

SNPE rows are copied from docs/14-final-results.md section 2 (OnePlus 15R,
Hexagon v81, SNPE-HTP runtime, 50-frame runs). The QNN row is the fp16
context binary of the same cumsum graph, docs/18-qnn-fp16-device-results.md
section 3 (size = context binary). Do not edit values without the docs.

Usage: python scripts/pareto_plot.py [--out figs/pareto.png]
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator  # noqa: E402

# (precision, graph, latency mean ms, DLC MB, cosine label, collapsed?, deployment profile)
VARIANTS = [
    ("FP32", "unrolled", 521.0, 52.4, "0.999993", False, None),
    ("naive INT8", "unrolled", 476.9, 20.9, "0.283", True, None),
    ("mixed INT16+clip", "unrolled", 526.9, 25.7, "0.316", True, None),
    ("FP32", "cumsum", 64.5, 26.0, "0.999995", False, None),
    ("fp16 on QNN", "cumsum", 26.7, 26.7, "0.999995", False, "speed-optimal"),
    ("naive INT8", "cumsum", 56.8, 7.57, "0.063", True, None),
    ("mixed INT16/INT8", "cumsum", 118.2, 7.78, "0.9968", False, "memory-optimal"),
]

# Validated categorical pair (light surface): identity = graph formulation.
GRAPH_COLOR = {"unrolled": "#eb6834", "cumsum": "#2a78d6"}
# Secondary encoding = precision (never color alone).
PREC_MARKER = {"FP32": "o", "fp16 on QNN": "D", "naive INT8": "X", "mixed INT16+clip": "s", "mixed INT16/INT8": "s"}

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e4e3df"
TARGET_BAND = "#e7f0fb"

# Label offsets in points (dx, dy, ha), tuned so labels do not collide.
LABEL_POS = {
    ("FP32", "unrolled"): (-10, 4, "right"),
    ("naive INT8", "unrolled"): (-10, -2, "right"),
    ("mixed INT16+clip", "unrolled"): (-10, 30, "right"),
    ("FP32", "cumsum"): (12, 8, "left"),
    ("fp16 on QNN", "cumsum"): (0, 30, "center"),
    ("naive INT8", "cumsum"): (-12, -4, "right"),
    ("mixed INT16/INT8", "cumsum"): (12, -4, "left"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "figs" / "pareto.png"))
    args = ap.parse_args()

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "xtick.color": INK2,
        "ytick.color": INK2,
    })
    fig, ax = plt.subplots(figsize=(8.0, 5.8), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)

    # Latency target band (16 to 25 ms contract/stretch).
    ax.axvspan(16, 25, color=TARGET_BAND, zorder=0, lw=0)
    ax.text(20, 55.5, "latency target\n16 to 25 ms", ha="center", va="top", fontsize=8, color=INK2)

    for prec, graph, lat, mb, cos, collapsed, profile in VARIANTS:
        color = GRAPH_COLOR[graph]
        kw = dict(s=110 if profile else 70, marker=PREC_MARKER[prec], zorder=3,
                  edgecolors=SURFACE, linewidths=2)
        if collapsed:
            kw.update(facecolors="none", edgecolors=color, linewidths=1.8)
        else:
            kw.update(c=color)
        if profile:
            ax.scatter([lat], [mb], s=420, facecolors="none", edgecolors=INK, linewidths=1.4, zorder=2)
        ax.scatter([lat], [mb], **kw)

        dx, dy, ha = LABEL_POS[(prec, graph)]
        status = " (collapsed)" if collapsed else ""
        line1 = f"{prec}, {graph}"
        line2 = f"cos {cos}{status}, {lat:g} ms, {mb:g} MB"
        text = f"{line1}\n{line2}"
        if profile:
            text = f"{profile.upper()} PROFILE\n" + text
        ax.annotate(text, (lat, mb), xytext=(dx, dy), textcoords="offset points",
                    ha=ha, va="center", fontsize=8.2,
                    color=INK if not collapsed else INK2,
                    fontweight="bold" if profile else "normal", zorder=4)

    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator([16, 25, 50, 100, 200, 500]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xticklabels(["16", "25", "50", "100", "200", "500"])
    ax.set_xlim(12, 900)
    ax.set_ylim(0, 58)
    ax.set_xlabel("Latency, mean per frame (ms, log scale)")
    ax.set_ylabel("Model size (MB): DLC, or context binary for QNN")
    ax.grid(True, which="major", color=GRID, lw=0.8, zorder=1)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    ax.set_title("Vision-RWKV-Tiny on Hexagon v81 (OnePlus 15R): latency vs size, cosine vs FP32 labeled",
                 fontsize=10.5, color=INK, loc="left", pad=10)

    handles = [
        Line2D([], [], ls="", marker="o", color=GRAPH_COLOR["cumsum"], ms=8, label="cumsum graph (2,288 ops)"),
        Line2D([], [], ls="", marker="o", color=GRAPH_COLOR["unrolled"], ms=8, label="unrolled graph (23,007 ops)"),
        Line2D([], [], ls="", marker="o", mfc=INK2, mec=INK2, ms=7, label="FP32 (SNPE)"),
        Line2D([], [], ls="", marker="D", mfc=INK2, mec=INK2, ms=6, label="fp16 (QNN context binary)"),
        Line2D([], [], ls="", marker="s", mfc=INK2, mec=INK2, ms=7, label="mixed 16-bit act / INT8 wt"),
        Line2D([], [], ls="", marker="X", mfc="none", mec=INK2, ms=8, label="naive INT8"),
        Line2D([], [], ls="", marker="o", mfc="none", mec=INK2, ms=7, label="hollow = collapsed (cos < 0.98)"),
        Line2D([], [], ls="", marker="o", mfc="none", mec=INK, ms=14, label="deployment profile"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=7.8,
              frameon=False, labelcolor=INK2, ncol=4, columnspacing=1.4, handletextpad=0.4)

    fig.text(0.01, 0.01, "Source: docs/14 section 2 (SNPE-HTP runtime) and docs/18 section 3 (QNN context "
             "binary). 50-frame runs, real ImageNet-1k val frames (cumsum rows).", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, facecolor=SURFACE)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
