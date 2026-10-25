"""Independent audit sample for docs/19-audit.md: 60 rows of data/literature_map.csv, random.seed(2026).
Writes each row next to its raw arXiv abstract to OUT (default: ./audit_sample.txt, not committed)."""
import csv, gzip, json, os, random, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = sys.argv[1] if len(sys.argv) > 1 else "audit_sample.txt"
rows = list(csv.DictReader(open(f"{ROOT}/data/literature_map.csv", newline="")))
raw = {}
for line in gzip.open(f"{ROOT}/data/arxiv_raw.jsonl.gz", "rt"):
    d = json.loads(line); raw[d["arxiv_id"]] = d
random.seed(2026)
sample = random.sample(rows, 60)
with open(OUT, "w") as f:
    for i, r in enumerate(sample, 1):
        d = raw.get(r["arxiv_id"])
        f.write(f"===== S{i:02d} {r['arxiv_id']}\n")
        for k, v in r.items(): f.write(f"  {k}: {v}\n")
        if d is None: f.write("  !! NOT IN RAW\n\n"); continue
        f.write(f"  RAW title: {d['title']}\n  RAW published: {d['published']}\n  ABSTRACT: {' '.join(d['abstract'].split())}\n\n")
print("sample:", " ".join(r["arxiv_id"] for r in sample))
