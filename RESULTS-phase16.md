# Phase 16 — Speculative decoding (MTP drafter + verify path)

Measured 2026-12-21 on the phase-15 engine (single Tesla P100, Gen3 x16,
MXFP4 weights, SSD+RAM tier). All figures are measured on the day;
same-day non-speculative baselines are given alongside.

## Design (fixed by stage-0 acceptance measurements)

- Acceptance rate of the original MTP head, measured offline first:
  α = 0.6045 on thinking text, **α = 0.6815 on direct answers**
  (full 512-expert set, full vocabulary). Verdict: GO.
- The drafter's expert set must stay large: hot-256 keeps α = 0.6616,
  hot-64 collapses (α −0.094). Narrowed static LM heads (16K/32K,
  32K+512 context) also failed their criteria — the head stays full-vocab.

## Correctness

Speculative decoding here is **lossless, verified**: with speculation on
(greedy), the generated token sequences matched the non-speculative output
**100% — 40/40 runs, 4,288/4,288 tokens**. The default (speculation off)
path shows zero regression (top-1 32/32, KL = 0).

Online acceptance during generation: α_d1 = 0.6411, d2 = 0.5517,
d3 = 0.4037, τ(k=3) = 2.120 — consistent with the offline measurements.

## Speed (tok/s)

| Config | GEN 64 warm | GEN 256 warm | GEN 256 cold |
|---|---:|---:|---:|
| Spec off (10.5 GiB tier, same day) | 73.19 | 66.65 | 47.76 |
| Spec off (9.6 GiB tier, same day) | 73.89 | 65.21 | 48.78 |
| **Spec on, depth k=1** | **75.96 (+3.8%)** | **75.39 (+13.1%)** | **53.14 (+11.3%)** |
| Spec on, depth k=2 | 70.87 (−3.2%) | 65.50 | 48.53 |
| Spec on, depth k=3 | 59.31 (−19.0%) | 55.71 | 40.87 |

Best current decode figure: **75.96 tok/s** (GEN 64 warm, depth 1),
vs the phase-15 headline of 72.66 tok/s.

## Why deeper is slower here (the structural finding)

Per-cycle cost breakdown at depth 1 (21.81 ms/cycle): CPU-missed expert
computation 10.52 ms, RAM-tier wait 4.69 ms, other host work 4.39 ms,
drafter 2.08 ms. The CPU-miss portion **scales almost linearly with the
number of verified tokens** (5.27 → 10.52 → 21.42–25.62 ms for T = 1/2/4),
because expert overlap between tokens is only 1.08–1.24× — speculation
cannot amortise work that lives on the CPU side of the tier. The drafter
also has a physical floor: reading the full-vocab head costs ≥1.48 ms per
draft step.

GPU-only conversion of the verify path gives 87.6 tok/s (T=4, τ=2.333) —
that is the ceiling of this approach on this configuration, and it is
below 100. **Conclusion: 100 tok/s is not reachable on a single P100 with
the tiered layout by speculative decoding alone**; depth 1 is the optimum,
and the remaining levers are worth single-digit percentages.

## Reproducibility note

The public engine patch is the phase-15 state. The speculative path
(stage-1 work) is not yet reflected in the published patch.
