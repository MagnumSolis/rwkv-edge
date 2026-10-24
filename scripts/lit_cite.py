"""Fill citation_count in data/literature_map.csv from Semantic Scholar (optional; blank on failure). Time-boxed ~7 min."""
import csv, json, os, sys, time, urllib.request, urllib.error
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV = f"{ROOT}/data/literature_map.csv"
rows = list(csv.DictReader(open(CSV, newline="")))
cols = list(rows[0].keys())
t0 = time.time(); wait = 5
todo = [i for i, r in enumerate(rows) if not r["citation_count"]]
B = 100
for s in range(0, len(todo), B):
    chunk = todo[s:s + B]
    ids = [f"ARXIV:{rows[i]['arxiv_id']}" for i in chunk]
    while time.time() - t0 < 420:
        req = urllib.request.Request("https://api.semanticscholar.org/graph/v1/paper/batch?fields=citationCount",
                                     data=json.dumps({"ids": ids}).encode(), headers={"Content-Type": "application/json"})
        try:
            out = json.load(urllib.request.urlopen(req, timeout=60))
            for i, o in zip(chunk, out):
                if o and o.get("citationCount") is not None: rows[i]["citation_count"] = str(o["citationCount"])
            print("batch ok", s, flush=True); wait = 5; time.sleep(3); break
        except urllib.error.HTTPError as e:
            print("HTTP", e.code, "backoff", wait, flush=True); time.sleep(wait); wait = min(wait * 2, 60)
        except Exception as e:
            print("err", e, flush=True); time.sleep(wait); wait = min(wait * 2, 60)
    else:
        print("time box reached"); break
with open(CSV, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)
print("filled", sum(1 for r in rows if r["citation_count"]), "of", len(rows))
