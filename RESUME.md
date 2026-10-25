# RESUME — literature map + deep read (branch lakshit/literature-map)
Phase 1 DONE: data/literature_map.csv (270 rows), docs/19-literature-map.md.
Phase 2 (deep read) DONE: docs/20-deep-read.md (A1-A10, B1-B20), docs/21-landscape-summary.md.
- PDFs + text in scratchpad (NOT committed): <scratchpad>/pdf, <scratchpad>/txt/*.c (compacted text).
- Decisive cards done: ALL 10 (A1-A10) + Part A summary table.
- DONE: Part B short cards B1-B20 (all of doc-19 top-30 now carded).
- DONE: docs/21-landscape-summary.md (crowded/open, 3 claims tagged [FT]/[ABS]).
- Running: nothing.
- Next (awaiting planner): full read of WaveRep and D'Amelio 2023 (rPPG cautionary note), both known only via citation.
Re-download command if scratchpad lost: curl -sSL -o <id>.pdf https://arxiv.org/pdf/<id>; pdftotext <id>.pdf (sleep 3 s between).
Open questions: Is Claim 1 (measured NPU deployment) the lead claim? It depends on doc 17 succeeding.

## Independent audit (separate session, 2026-10-25)
- DONE: docs/19-audit.md — 60-row audit (seed 2026, `python3 scripts/lit_audit_sample.py out.txt`) of data/literature_map.csv + doc 19 §4 claims.
- Result: 9/60 rows with an error (15%; datasets_named 5, cross_dataset_reported 3, relevance 1). Doc 19 §4 picture holds; 2 wrong sentences (MambaQuant 21%, rPPG on-device/TransRPPG) + 4 pool papers missing (RIFT, TRACE, MPF-Net, SFake).
- Running: nothing. Next (map owner's call): apply doc 19-audit §5 fixes. Open: citation counts unverified (Semantic Scholar 429).
