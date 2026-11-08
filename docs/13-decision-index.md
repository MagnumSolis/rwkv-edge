# 13. Review-Decision Index — Every Approval, Waiver, and Retraction

The project runs on a strict protocol: the executing agent STOPS at every
gate failure or review point; a human-side review makes the call; the
decision is recorded in doc 10 and executed. This doc indexes all seven
review decisions so any reader (or future agent) can see the reasoning
chain at a glance. Full details live in the doc 10 sections named below.

| # | Date | Decision | Key reasoning | Outcome so far |
|---|------|----------|---------------|----------------|
| 1 | Oct 22 | **Approve no-op ScatterND fix** (24 empty-roll scatters → Identity) | Scattering zero updates is mathematical identity; SDK bug proven by bisect | Gate PASSED bit-exact; unblocked the DLC pipeline |
| 2 | Oct 22 | **Approve option (a): static Q-shift rewrite** (192 ScatterNd → Slice+Concat / Gather) | Q-shift roll is a static permutation; ScatterNd "proven" unexecutable on device | Bit-exact PASS — but the premise later fell (see #5) |
| 3 | Oct 23 | **Waive rewrite-gate criterion (d)** (FP32 compile) | ScatterNd.tcm error gone = rewrite verified; new GatherElements failure is FP32-path-only | Correct call: quantized path compiles GatherElements fine |
| 4 | Oct 23 | **Isolate on-device before second rewrite** (synthetic GatherElements/Where/controls) | Runtime error names no op; no speculative 312-op surgery | DECISIVE: mul18 FP32-runs/INT8-fails overturned ALL op-class conclusions |
| 5 | Oct 23 | **Retract "ScatterNd unsupported" conclusion; two-track plan** (FP32 via GatherElements rewrite + graph-prepare hypothesis) | dtype-confound proven; same graph runs FP32, fails INT8 | GatherElements rewrite done (bit-exact); graph-prepare DISPROVEN by matq18 |
| 6 | Oct 23 | **Test SNPE on-device HTP runtime** (Track 2c) | With content/size/cache excluded, the runtime route itself was the suspect; SNPE eats the same DLCs | BREAKTHROUGH: SNPE runs everything QNN crashed; FP32 0.999993; INT8 collapse confirmed (0.283) |
| 7 | Oct 23 | **Combined program to product-acceptable numbers** (Front A 16-bit flavor FIRST → Front C real-frame calibration → Tier-1 cumsum reformulation → re-quantize → final table) | Accuracy and latency have independent proven causes; levers compose without trade-offs | **EXECUTED — accuracy gate PASSED (0.9968), memory −85%, latency 8.1× (64.5 ms, gate still open, fusion = S2)** |

## Standing policies (established across decisions)

- **Bit-exact gate** on every graph surgery: 10-input cosine script
  (≥ 0.99999), all three DLC readers, op counts recorded. Caught two real
  rewrite bugs before they shipped.
- **No silent model modification.** Every graph change is approved,
  spec'd, gated, and documented (doc 10) before execution.
- **STOP-and-report** at every gate failure — the agent never explores
  alternatives autonomously past a 20-minute block.
- **Device is the only truth** for quantized accuracy; host-CPU runs of
  quantized DLCs execute dequantized floats (proven Oct 23).
- **Differential controls** (same graph, different dtype) mandatory before
  any "op X is unsupported" conclusion.
- Model binaries never committed (policy); docs are the single source of
  truth; matq18 repro package assembled but unposted (pending team review).

## The one retraction (kept deliberately)

Decision #2's premise — "ScatterNd does not execute on HTP v81" — was
retracted in #5 as dtype-confounded. The rewrites it motivated were still
correct, necessary work (the zero-dim deserializer fix was real, and the
graphs are cleaner). Keeping the retraction in the record is the point:
the docs show not just what we concluded, but what we concluded *wrong*
and how the error was caught. That's the methodology Prof. Vyas should
see.

## Decision 7 outcome (recorded Oct 23, program completion)

All fronts executed: Front A SDK-blocked (no 16-bit SNPE-HTP flavor in
QAIRT 2.51 — documented); Front C delivered real ImageNet-val
calibration + held-out benchmark (license recorded); Tier-1 cumsum
reformulation passed every gate (bit-exact, 23,007 → 2,288 ops, 521 →
64.5 ms); final quantized run **passed the accuracy gate on silicon:
0.9968 (≥ 0.98)** with −85% memory. Latency gate remains open with a
proven dispatch-bound cause — Semester-2 fusion scope. Compiled report:
doc 14.
