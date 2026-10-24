# RESUME — literature map (branch lakshit/literature-map)
Done: preflight PASS; plan approved (+5 amendments); scripts/lit_queries.py, scripts/lit_fetch.py; dry run of 44 queries (Q45 added for rPPG, since Q19 returned only 8); full fetch complete -> data/arxiv_raw.jsonl.gz (2,601 unique arXiv IDs pooled, 45 queries; per-query counts in data/arxiv_query_log.json).
Running: nothing.
Selection done: scripts/lit_select.py -> 287 candidates in scratchpad (copy: data/_cand_order.jsonl, reading order). Batches of 25 read by hand; helper scripts/lit_append.py.
Last finished batch: 6 (candidate idx 125-149; dropped 126,128,132,134; CSV rows 132). Exclusions in data/_excluded.txt. If total <250 at the end, backfill from lower-ranked pool via lit_select.py.
Next command: print candidate idx 150-174 from data/_cand_order.jsonl, read, write batch JSON, `python3 -I scripts/lit_append.py <json>`.
Open questions: none.
