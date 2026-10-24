"""Append hand-read rows (JSON list file) to data/literature_map.csv. Title/year come from the raw metadata.
usage: lit_append.py batch.json   (each row: id, topic, task, method, datasets, metrics, cross, ondev, code, rel, reason)"""
import csv, gzip, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV = f"{ROOT}/data/literature_map.csv"
COLS = ["arxiv_id","title","year","topic","task","method_family","datasets_named","metrics_or_results_named",
        "cross_dataset_reported","on_device_or_latency_reported","code_mentioned","citation_count","relevance_to_us","one_line_reason"]
raw = {}
for l in gzip.open(f"{ROOT}/data/arxiv_raw.jsonl.gz", "rt"):
    r = json.loads(l); raw[r["arxiv_id"]] = r
have = set()
if os.path.exists(CSV):
    have = {r["arxiv_id"] for r in csv.DictReader(open(CSV, newline=""))}
rows = json.load(open(sys.argv[1]))
new = not os.path.exists(CSV)
with open(CSV, "a", newline="") as f:
    w = csv.writer(f)
    if new: w.writerow(COLS)
    n = 0
    for r in rows:
        i = r["id"]
        assert i in raw, f"unknown id {i}"
        assert r["cross"] in ("yes", "no", "unclear"), (i, r["cross"])
        assert r["rel"] in (1, 2, 3), i
        if i in have: print("skip dup", i); continue
        w.writerow([i, raw[i]["title"], raw[i]["published"][:4], r["topic"], r["task"], r["method"], r["datasets"], r["metrics"],
                    r["cross"], r["ondev"], r["code"], "", r["rel"], r["reason"]]); n += 1
print("appended", n, "total", len(have) + n)
