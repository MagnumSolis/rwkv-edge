"""arXiv fetcher for the literature map. Stdlib only. Resumable.
  python3 scripts/lit_fetch.py dryrun   # max_results=1 per query, log totalResults
  python3 scripts/lit_fetch.py fetch    # fetch up to N results per query into data/arxiv_raw.jsonl.gz
Rate: one request at a time, >=3.1 s apart. Time-boxed to ~9 min per invocation.
"""
import gzip, json, os, re, sys, time, urllib.parse, urllib.request, xml.etree.ElementTree as ET
sys.path.insert(0, os.path.dirname(__file__))
from lit_queries import Q, full_query

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "arxiv_raw.jsonl.gz")
LOG = os.path.join(ROOT, "data", "arxiv_query_log.json")
API = "https://export.arxiv.org/api/query"
NS = {"a": "http://www.w3.org/2005/Atom", "o": "http://a9.com/-/spec/opensearch/1.1/"}
PER_QUERY = int(os.environ.get("PER_QUERY", "100"))
_last = [0.0]

def get(params):
    for attempt in range(6):
        wait = 3.1 - (time.time() - _last[0])
        if wait > 0: time.sleep(wait)
        _last[0] = time.time()
        url = API + "?" + urllib.parse.urlencode(params)
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "rwkv-edge-litmap/1.0"}), timeout=60) as r:
                return ET.fromstring(r.read())
        except Exception as e:
            print(f"  request failed ({e}); backoff {2**attempt*3}s", flush=True)
            time.sleep(2**attempt * 3)
    raise RuntimeError("arXiv unreachable after retries")

def parse(root):
    total = int(root.find("o:totalResults", NS).text)
    out = []
    for e in root.findall("a:entry", NS):
        link = e.find("a:id", NS).text
        aid = re.sub(r"v\d+$", "", link.rsplit("/abs/", 1)[1])
        out.append({
            "arxiv_id": aid,
            "title": " ".join(e.find("a:title", NS).text.split()),
            "abstract": " ".join(e.find("a:summary", NS).text.split()),
            "published": e.find("a:published", NS).text[:10],
            "updated": e.find("a:updated", NS).text[:10],
            "categories": [c.get("term") for c in e.findall("a:category", NS)],
        })
    return total, out

def load_log():
    return json.load(open(LOG)) if os.path.exists(LOG) else {}
def save_log(l): json.dump(l, open(LOG, "w"), indent=1, sort_keys=True)
def load_raw():
    d = {}
    if os.path.exists(RAW):
        for line in gzip.open(RAW, "rt"):
            r = json.loads(line); d[r["arxiv_id"]] = r
    return d
def save_raw(d):
    tmp = RAW + ".tmp"
    with gzip.open(tmp, "wt") as f:
        for k in sorted(d): f.write(json.dumps(d[k]) + "\n")
    os.replace(tmp, RAW)

def dryrun():
    log = load_log()
    for qid, g, _ in Q:
        k = str(qid)
        if "dry_total" in log.get(k, {}): continue
        total, _ = parse(get({"search_query": full_query(qid), "start": 0, "max_results": 1}))
        log.setdefault(k, {})["dry_total"] = total
        log[k]["group"] = g
        save_log(log)
        print(f"Q{qid} [{g}] totalResults={total}", flush=True)

def fetch():
    t0 = time.time()
    log, raw = load_log(), load_raw()
    for qid, g, _ in Q:
        k = str(qid); st = log.setdefault(k, {"group": g})
        if st.get("done"): continue
        if time.time() - t0 > 540: print("time box reached; rerun to resume"); break
        total = st.get("dry_total")
        want = min(PER_QUERY, total if total is not None else PER_QUERY)
        got = st.get("fetched", 0)
        while got < want:
            n = min(100, want - got)
            total, ents = parse(get({"search_query": full_query(qid), "start": got, "max_results": n,
                                     "sortBy": "relevance", "sortOrder": "descending"}))
            for r in ents:
                cur = raw.setdefault(r["arxiv_id"], {**r, "queries": []})
                if qid not in cur["queries"]: cur["queries"].append(qid)
            got += len(ents)
            if not ents: break
        st.update(fetched=got, total=total, done=True)
        save_raw(raw); save_log(log)
        print(f"Q{qid} [{g}] total={total} fetched={got} unique_so_far={len(raw)}", flush=True)

if __name__ == "__main__":
    {"dryrun": dryrun, "fetch": fetch}[sys.argv[1]]()
