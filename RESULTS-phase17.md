# Phase 17: Prefill optimization

Prefill was previously unmeasured and unoptimized: the decode path was being
reused in 16-token chunks, dense parts ran as GEMV rather than GEMM, and
cache-missed experts were all fetched over PCIe (CPU miss execution was
decode-only). Measured on the same single P100 (PCIe Gen3 x16) setup as
[RESULTS-phase15.md](RESULTS-phase15.md), prompt lengths in tokens:

| Prompt length | Prefill speed | Note |
|---|---|---|
| 512 | 129 tok/s | |
| 2,048 | 256–343 tok/s | range across runs |
| 8,192 | **413 tok/s** | was 27.57 tok/s before this phase (TTFT ≈ 297 s) |
| 16,368 | **446 tok/s** | 10 min 17 s → 36.7 s |

Correctness: top-1 agreement 32/32 against the reference on both paths,
same standard as the decode work.

## Status of the code

The patch in [engine/](engine/) is still the Phase 15 state, so it does
**not** yet reproduce these prefill numbers. A refreshed patch including
the Phase 17 changes is pending; until then this file is a results record,
not a reproduction claim.
