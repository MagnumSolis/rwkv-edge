#!/usr/bin/env python3
"""Per-frame latency from a scripts/demo_device.sh run folder.

SNPE variants: per-frame TOTAL_INFERENCE_TIME rows of the snpe-diagview CSV
(<variant>_diag.csv), the metric behind every S1 latency in docs/10 and 14.
QNN variants: per-frame EXECUTE rows timed by NETRUN in the qnn-profile-viewer
CSV (<variant>_profile.csv), checked against the viewer's average/min/max
summary on the first device run (Nov 14, 2026).
Stats are given over all frames (the S1 convention for the mean) and
excluding the first frame (warm-up). Every variant also gets host wall clock / frames (includes model load and
per-frame file I/O, so it is an upper bound, not a latency).

Usage: python3 scripts/latency_stats.py ~/qnn/eval_run_<timestamp>
"""
import csv
import json
import re
import sys
from pathlib import Path

N_FRAMES = 50


def stats(ms):
    s = sorted(ms)
    pick = lambda q: s[min(len(s) - 1, int(round(q * (len(s) - 1))))]  # noqa: E731
    return {"n": len(s), "mean": sum(s) / len(s), "p50": pick(0.5), "p99": pick(0.99),
            "min": s[0], "max": s[-1]}


def snpe(diag_csv):
    out = []
    with open(diag_csv, newline="") as f:
        for row in csv.reader(f):
            if len(row) >= 5 and row[1] == "TOTAL_INFERENCE_TIME" and row[4] == "us":
                out.append(int(row[3]) / 1000.0)
    return out


def qnn(folder, variant):
    """Per-frame EXECUTE rows timed by NETRUN in the qnn-profile-viewer CSV
    (columns: timestamp, event, time, unit, source, level, identifier). The
    .txt summary only has average/min/max, so it is not parsed for frames."""
    src = folder / f"{variant}_profile.csv"
    vals = []
    if src.exists():
        with open(src, newline="") as f:
            for row in csv.reader(f):
                if (len(row) >= 5 and row[1] == "EXECUTE" and row[3].upper() == "US"
                        and row[4] == "NETRUN"):
                    vals.append(int(row[2]) / 1000.0)
    return vals, (src.name if vals else None)


def main():
    folder = Path(sys.argv[1]).expanduser()
    report = {}
    for variant in ("fp32_snpe", "mixed_snpe", "fp16_qnn"):
        entry = {}
        wall = folder / f"{variant}_wall.txt"
        if wall.exists():
            m = re.search(r"WALL_MS=(\d+)", wall.read_text())
            if m:
                entry["wall_ms_total"] = int(m.group(1))
                entry["wall_ms_per_frame_upper_bound"] = int(m.group(1)) / N_FRAMES
        if variant.endswith("_snpe") and (folder / f"{variant}_diag.csv").exists():
            ms = snpe(folder / f"{variant}_diag.csv")
            if ms:
                entry.update(source="SNPEDiag TOTAL_INFERENCE_TIME", **stats(ms))
                entry["steady_excl_first"] = stats(ms[1:])
        elif variant.endswith("_qnn"):
            ms, src = qnn(folder, variant)
            if ms:
                entry.update(source=f"qnn-profile-viewer NetRun ({src})", **stats(ms))
                if len(ms) > 1:
                    entry["steady_excl_first"] = stats(ms[1:])
        if entry:
            report[variant] = entry

    for v, e in report.items():
        if "mean" in e:
            print(f"{v:11s} mean {e['mean']:7.2f} ms  p50 {e['p50']:7.2f}  p99 {e['p99']:7.2f}  "
                  f"(n={e['n']}, {e['source']})")
            if "steady_excl_first" in e:
                st = e["steady_excl_first"]
                print(f"{'':11s} excl. first frame: mean {st['mean']:7.2f}  p50 {st['p50']:7.2f}  "
                      f"p99 {st['p99']:7.2f}")
        else:
            print(f"{v:11s} runtime timing not found; see the raw profile files")
        if "wall_ms_total" in e:
            print(f"{'':11s} host wall {e['wall_ms_total']} ms for {N_FRAMES} frames "
                  f"(upper bound {e['wall_ms_per_frame_upper_bound']:.1f} ms/frame)")
    (folder / "latency.json").write_text(json.dumps(report, indent=2))
    print(f"wrote {folder / 'latency.json'}")


if __name__ == "__main__":
    main()
