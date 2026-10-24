# RESUME — literature map (branch lakshit/literature-map)
Done: preflight PASS; plan approved (+5 amendments); scripts/lit_queries.py, scripts/lit_fetch.py; dry run of 44 queries (Q45 added for rPPG, since Q19 returned only 8); full fetch complete -> data/arxiv_raw.jsonl.gz (2,601 unique arXiv IDs pooled, 45 queries; per-query counts in data/arxiv_query_log.json).
Running: nothing.
Selection done: scripts/lit_select.py -> 287 candidates in scratchpad (copy: data/_cand_order.jsonl, reading order). Batches of 25 read by hand; helper scripts/lit_append.py.
Last finished batch: 13 (all 287 candidates read + 23 backfills; dropped ones in data/_excluded.txt). CSV rows 270. Next: citation counts (optional), 20-row verification, then docs/19.
Next command: python3 -I scripts/lit_cite.py (Semantic Scholar, optional) then verification pass.
Open questions: none.
