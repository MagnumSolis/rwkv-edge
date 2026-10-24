# RESUME — literature map (branch lakshit/literature-map)
Done: preflight PASS; plan approved (+5 amendments); scripts/lit_queries.py, scripts/lit_fetch.py; dry run of 44 queries (Q45 added for rPPG, since Q19 returned only 8); full fetch complete -> data/arxiv_raw.jsonl.gz (2,601 unique arXiv IDs pooled, 45 queries; per-query counts in data/arxiv_query_log.json).
Running: nothing.
Selection done: scripts/lit_select.py -> 287 candidates in scratchpad (copy: data/_cand_order.jsonl, reading order). Batches of 25 read by hand; helper scripts/lit_append.py.
Last finished batch: ALL DONE. 270 rows in data/literature_map.csv incl. citations; verification 1/20 error (fixed); docs/19-literature-map.md written.
Next command: none required. Optional: full-PDF reading of top-30 (docs/19 §3), re-run scripts/lit_cite.py later for 2026 counts.
Open questions: none.
