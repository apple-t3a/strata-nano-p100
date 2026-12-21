# What did not work — measured failures and rejected routes

Success logs tell you where to go; this file is the map of holes already
fallen into, with the measured cost of each. All figures are from the same
machine and model as the README headline unless stated.

## Two P100s, layer-split: slower than one card

Splitting the model across two P100s (second card on a PCIe x1 riser)
measured **~19.4 tok/s bare, ~20.6 with CPU-miss execution** — less than
half of the single x16 card at the same stage (45.7). The partial-sum
synchronization between cards dominates everything else. If a second card
is used at all, the untested candidate shape is asymmetric: a dedicated
miss-expert compute device that only receives activations, not a symmetric
split.

## Tiered offload over PCIe x1: the link is the wall

Before the card moved to the x16 slot, the SSD+RAM tiered configuration on
x1 topped out around **4–9.6 tok/s warm** depending on budget. Moving the
weights from HDD to SSD roughly doubled cold speed and quartered load time,
but warm speed barely moved: staging volume over the x1 link was the
bottleneck, not the disk. No cache policy fixes a link that cannot carry
the miss traffic; measure link width first.

## All-resident: fast, but rejected on principle

Keeping every expert resident works and was the correctness starting point
(2.4 tok/s before optimization), but it pins the whole card for one model.
The tiered design exists so the GPU is free when the model is not running.
That constraint, not speed, decided the architecture.

## CPU threads: SMT hurt badly

Raising CPU-miss execution to 16 threads (SMT siblings) collapsed GEN 64
warm from **65.61 to 43.79 tok/s**. Physical cores only (7 threads here).
Related: stealing 2 experts per layer for the CPU (`CPU_STEAL=2`) was right
when the GPU shadow was long, and wrong once kernels got faster — steal=1
won on both GEN 64 and GEN 256. Retune steal whenever GPU speed changes.

## VRAM budget: more residency was not faster

10.8 GiB residency raised hit rate but measured marginally **slower** than
10.5 GiB (70.25 vs 70.72 tok/s at GEN 64), with SSD-boundary miss jitter.
10.9 GiB leaves 42 MiB free; 10.9–11.0 GiB is the OOM boundary at 4K
context. Budget by measured headroom, not by "as much as fits".

## Kernel-level dead ends

- **Constant-memory LUTs with divergent indexing** serialize on sm_60
  (replay). The exp path cost 26.9 ms before moving the table to warp
  shuffles/registers (6.98 ms after). This one is easy to write by accident.
- **Shared-memory-heavy tiles** killed occupancy (34 KB smem → 12.5%).
  Splitting tiles to 14.7 KB restored 50% occupancy and ~20% speed.
- **R=4 unrolling** on some projections (`sh_dn`, `dense_dn`, `gdp_wo`,
  `dsa_wo`) made things worse (+0.29 ms) through zero-skip load imbalance
  and fewer waves; it only paid on `sh_up`/`dense_up`.
- **Attention fusion and CUDA graphs** were evaluated and not adopted:
  attention was already bandwidth-bound GEMV, and per-layer host
  synchronization blocks graph capture in this design.
- **Async 2D copies for down-projection staging** changed nothing
  measurable; staging volume, not copy mechanics, was the cost at that
  stage.

## Measurement traps that cost real time

- **Profiler numbers are not plain numbers.** Synchronization inside
  profiling inflates absolutes; judge changes on plain runs.
- **Cold/warm confusion**: an early "227 MiB/token staged" figure included
  prefill file reads and sent analysis in the wrong direction. Misses were
  ~39/token.
- **Short-prompt prefill**: a 32-token prompt produced ~19 tok/s
  "prefill", which is fixed-cost noise, not capability. Measure prefill at
  2,000+ tokens or not at all.
- **RAM silently at DDR4-2133** after a BIOS reset (DOCP off) while
  CPU-miss execution was becoming the bottleneck. Enabling DOCP
  (2666 here) was worth real tok/s. Check the speed in effect, not the
  speed on the box.
- **Self-reported numbers from other agents/tools** were treated as
  unverified until re-measured; one widely-quoted figure did not reproduce
  (26.1 claimed, 11.5–11.6 measured) and the gap was concentrated in a
  single synchronization path.

## Known open caveat: zero-skip saves compute, not bytes

The ~89% exact zeros after squared-ReLU let the CPU down-projection skip
columns bit-identically. On the GPU side, with the current weight layout,
block skipping reduces arithmetic but **not bytes read** (sector/cache-line
granularity) — bandwidth savings would need a transposed weight layout.
That is the main known next step, and it is not done yet.
