"""Dedup the raw pool (ID, then near-identical title), score, apply per-group quotas.
Writes <out>.jsonl with candidates + regex HINTS (datasets/metrics) for human reading."""
import gzip, json, re, sys, difflib, collections, os
sys.path.insert(0, os.path.dirname(__file__))
from lit_queries import Q
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
raw = [json.loads(l) for l in gzip.open(f"{ROOT}/data/arxiv_raw.jsonl.gz", "rt")]
qgroup = {i: g for i, g, _ in Q}
KW = {
 "A": r"ai-generated|generated video|text-to-video|video generat|sora|video diffusion|synthetic video",
 "B": r"deepfake|face.?swap|reenactment|face forg|faceforensics|celeb-df|dfdc",
 "C": r"temporal|motion|optical flow|physic|trajector|consisten|lip.?sync|3d",
 "D": r"rppg|photoplethysmo|heart ?rate|physiolog|blood volume|pulse|biolog",
 "E": r"rwkv|mamba|state.?space|linear attention|retnet|xlstm|linear transformer|recurrent",
 "F": r"quantiz|npu|hexagon|qualcomm|on-device|mobile|edge|low-bit|latency|deploy",
 "G": r"flow matching|flowar|hofar|rectified flow|autoregress|high-order",
 "H": r"ai-generated image|synthetic image|generated image|fake image|gan|diffusion|clip|frequency|universal",
}
DET = r"detect|forensic|authentic|fake|forg"
QUOTA = {"A": 45, "B": 50, "C": 40, "D": 32, "E": 38, "F": 35, "G": 22, "H": 25}
TIE = "GDEFCAHB"
def norm(t): return re.sub(r"[^a-z0-9]", "", t.lower())

# near-duplicate titles
kept, dropped = [], []
for r in sorted(raw, key=lambda r: r["arxiv_id"]):
    n = norm(r["title"]); dup = None
    for k in kept:
        if abs(len(k["_n"]) - len(n)) < 12 and difflib.SequenceMatcher(None, k["_n"], n).ratio() >= 0.93:
            dup = k; break
    if dup:
        dup["queries"] = sorted(set(dup["queries"]) | set(r["queries"])); dropped.append((r["arxiv_id"], dup["arxiv_id"], r["title"]))
    else:
        r["_n"] = n; kept.append(r)
print("raw", len(raw), "after title-dedup", len(kept), "dups merged", len(dropped))

def score(r, g):
    txt = (r["title"] + " " + r["abstract"]).lower()
    kw = len(re.findall(KW[g], txt)); tk = len(re.findall(KW[g], r["title"].lower()))
    hits = sum(1 for q in r["queries"] if qgroup[q] == g)
    det = 1 if re.search(DET, txt) else 0
    rec = (int(r["published"][:4]) - 2019) / 7
    return hits * 3 + min(kw, 6) + tk * 2 + det * (2 if g in "ABCDH" else 0) + rec * 1.5

by_group = collections.defaultdict(list)
for r in kept:
    c = collections.Counter(qgroup[q] for q in r["queries"])
    g = max(c, key=lambda x: (c[x], -TIE.index(x)))
    r["group"] = g; r["score"] = score(r, g)
    by_group[g].append(r)
sel = []
for g, n in QUOTA.items():
    L = sorted(by_group[g], key=lambda r: -r["score"])
    sel += L[:n]
    print(g, "pool", len(by_group[g]), "selected", min(n, len(L)))
DS = r"FaceForensics\+\+|FF\+\+|Celeb-DF(?: ?v?2)?|DFDC[P]?|DeeperForensics(?:-1\.0)?|WildDeepfake|DF40|DeepFake ?Detection|DFD\b|FakeAVCeleb|ForgeryNet|UCF101|ImageNet|GenVideo|GenImage|ForenSynths|UniversalFakeDetect|Kinetics|COCO|VIPL-HR|UBFC-rPHYS|UBFC|PURE|MMPD|DeepFakeDetection|VidProM|Sora|OpenSora|ProGAN|StyleGAN"
MT = r"AUC|accuracy|ACC\b|EER|F1|AP\b|mAP|FID|top-1|latency|FPS|ms\b|speedup|GFLOPs|FLOPs|MAE|RMSE|[0-9.]+ ?%"
out = f"{ROOT}/data/_candidates.jsonl" if len(sys.argv) < 2 else sys.argv[1]
sel.sort(key=lambda r: (r["group"], -r["score"]))
with open(out, "w") as f:
    for r in sel:
        r["hint_datasets"] = sorted(set(re.findall(DS, r["abstract"])))
        r["hint_metrics"] = sorted(set(m for m in re.findall(MT, r["abstract"]) if not re.fullmatch(r"[0-9.]+ ?%", m)))[:8]
        r["hint_numbers"] = re.findall(r"[0-9.]+ ?%", r["abstract"])[:4]
        r.pop("_n", None); f.write(json.dumps(r) + "\n")
print("selected", len(sel), "->", out)
