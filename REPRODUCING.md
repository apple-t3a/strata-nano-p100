# Reproducing the P100 result — setup record

> Status: the engine changes are published in [engine/](engine/) as a patch
> against upstream Strata plus the new source files (see
> [engine/README.md](engine/README.md) for how to apply them). This page is
> the exact setup record behind the headline numbers, not a turnkey
> installer; the exact build/run command lines are not recorded here yet.

## Hardware (as measured)

| | |
|---|---|
| GPU | Tesla P100 16 GB (Pascal, sm_60), PCIe **Gen3 x16** slot |
| CPU | AMD Ryzen 7 3700X (CPU-miss execution pinned to physical cores) |
| RAM | 48 GB DDR4-2666 (DOCP on — see the failure log for why this matters) |
| Storage | Model weights on SSD; a 32 GiB RAM tier sits in front of it |
| OS | Windows 11 |

Link width is the first thing to check on your own machine. The same card on
a Gen3 **x1** riser measured 5.18 tok/s where x16 measured 30.83 tok/s at
the same stage of the work. Verify with `nvidia-smi -q` before designing
anything around the card, and verify which physical card each device index
refers to after any slot change — `nvidia-smi` order and CUDA order differ.

## Build constraints (sm_60)

- CUDA 12.8 + MSVC 14.44, target arch 60. CUDA 13 drops Pascal; do not take
  an engine update that moves the CUDA major version without checking.
- Missing instructions and their replacements: `__dp4a` (sm_61+) → software
  substitute, WMMA (sm_70+) → SIMT path, `__match_any_sync` → ballot-based
  substitute.

## Model and tiering settings

- Weights: MXFP4 (the format the experts ship in), served from SSD.
- VRAM expert residency budget: **10.5 GiB** (3,373 of 20,480 expert slots).
  10.8 GiB is the measured safe ceiling; 10.9–11.0 GiB is the OOM boundary
  at 4K context. 10.5 measured marginally faster than 10.8 anyway.
- RAM tier: 32 GiB, pinned (`cudaHostRegister`). Pageable staging was a
  hidden 10.71 ms/token; pinning took it to 0.02 ms/token.
- Eviction: static pinning from a recorded route profile + SLRU. Take the
  profile from real generation distribution, not from a verification prompt.
- Cache-missed experts are **executed on the CPU** (AVX2, PSHUFB register
  LUT) instead of being fetched; only activations cross the bus.

Environment variables for the measured configuration:

```
FNX_NANO_TIER_VRAM_GIB=10.5
FNX_NANO_TIER_POLICY=slru
FNX_NANO_CPU_MISS=1
FNX_NANO_CPU_PROMO=0
FNX_NANO_CPU_STEAL=1
FNX_NANO_ROUTER_F16=1
```


## Benchmark protocol (so numbers are comparable)

- Report **plain** runs (no profiling synchronization) for tok/s; use the
  profiler only for breakdowns — its absolute values inflate.
- Separate **cold** (first run, file reads included) from **warm** (second
  run). Headline: GEN 64 warm 72.66 tok/s, GEN 256 warm 66.37, GEN 512
  warm 65.79, GEN 64 cold 42.96.
- State generation length. Speed falls as KV grows (64→512 tokens cost
  roughly 7 tok/s here), so a bare tok/s figure without GEN is not
  comparable.
- Correctness gate for every adopted change: top-1 agreement 32/32 against
  the llama.cpp reference on prefill and decode paths, mean KL ≈ 1.7e-03.
  Changes that degraded output were rejected regardless of speed.
- Long-prompt prefill is **not** benchmarked yet; do not quote the
  32-token-prompt figures as prefill speed. Context cap in this build:
  16,384 tokens; the sparse-attention path beyond 2K KV is implemented but
  not numerically verified.

## What to measure on your machine first

1. PCIe link width/generation of the P100 slot.
2. RAM speed actually in effect (DOCP/XMP on or silently off after a BIOS
   reset) — CPU-miss execution makes RAM bandwidth a first-order term.
3. VRAM headroom at your context length before raising the residency budget.
4. Miss breakdown (VRAM / RAM / file) per token, not just tok/s.
