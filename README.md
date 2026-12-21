# Nano on a Tesla P100 — Mistral 5 Nano (NemoChonk-Nano-95B-A7B) at 72.7 tok/s on sm_60

Running Mistral's 95B MoE **NemoChonk-Nano-95B-A7B** on a single **Tesla P100 16 GB (Pascal, sm_60)** — a card the official Strata release explicitly lists as *not supported* for this model — at **72.7 tokens/s** decode, with output verified against a reference implementation.

This repository collects the measured results, the reproduction setup, and the Pascal optimization playbook behind the work. The engine changes are in [engine/](engine/): a patch against [Strata](https://github.com/Niko1221/Strata) (MIT, by Niko Veit) plus the new Nano/sm_60 source files. No model weights are distributed here.

## Headline results (single P100, PCIe Gen3 x16)

| Generation length | Decode speed |
|---|---|
| 64 tokens (warm) | **72.66 tok/s** |
| 256 tokens (warm) | 66.37 tok/s |
| 512 tokens (warm) | 65.79 tok/s |
| 64 tokens (cold) | 42.96 tok/s |

- Model: MXFP4 weights (the format the experts ship in), served from SSD.
- Correctness: top-1 agreement 32/32 against the llama.cpp reference on both prefill and decode paths; mean KL ≈ 1.7e-03. Optimizations marked "adopted" in the log are bit-identical unless stated otherwise.
- Full per-phase log: [RESULTS-phase15.md](RESULTS-phase15.md)
- Prefill (Phase 17): 129 tok/s at 512 prompt tokens, **413 tok/s at 8,192**,
  **446 tok/s at 16,368** — see [RESULTS-phase17.md](RESULTS-phase17.md).
  The engine patch below is still the Phase 15 state, so it does not yet
  reproduce the prefill numbers.

## Environment

| | |
|---|---|
| GPU | Tesla P100 16 GB, PCIe Gen3 x16 (a second P100 on a x1 riser is present but unused for this model) |
| CPU | AMD Ryzen 7 3700X |
| RAM | 48 GB DDR4-2666 (DOCP) |
| Engine | Strata working copy, custom sm_60 build (MSVC + CUDA 12.8) with a hand-written Nano trunk |
| Tiering | 10.5 GiB VRAM expert residency + 32 GiB RAM tier, SLRU eviction, missed experts executed on CPU (AVX2) |
| OS | Windows 11 |

## How it got from 2.4 to 72.7 tok/s

The starting point was a correct-but-slow all-resident build at 2.4 tok/s. The gains came from, in order: fixing a per-token no-op synchronization, replacing divergent constant-table lookups with warp shuffles, a RAM-pinned staging tier, SLRU eviction driven by a recorded route profile, executing cache-missed experts on the CPU instead of fetching them, exploiting the measured ~89% exact zeros after the squared-ReLU activation, and a series of MXFP4 kernel rewrites for sm_60 (PRMT + packed half2 arithmetic). A two-GPU split was measured and rejected (19–21 tok/s — cross-card partial-sum synchronization dominates); the details are in the results log.

The reusable lessons are distilled in [P100-PLAYBOOK.md](P100-PLAYBOOK.md): link-width measurement before design, sm_60 kernel rules, tiered offload design, CPU-miss execution, activation sparsity, and the measurement/verification discipline used throughout.

More: [REPRODUCING.md](REPRODUCING.md) (setup and benchmark procedure), [FAILURES.md](FAILURES.md) (approaches that were measured and rejected), [README.ja.md](README.ja.md) (Japanese).

## Engine source

The code is in [engine/](engine/): a patch against upstream Strata (base commit `781d7d5`) plus the new Nano/sm_60 source files. See [engine/README.md](engine/README.md) for how to apply it.

## Notes and limits

- The published engine patch is the Phase 15 (decode) state; Phase 17 prefill results are recorded in [RESULTS-phase17.md](RESULTS-phase17.md) and a refreshed patch is pending.
- Context is capped at 16,384 tokens in this build; the sparse-attention path beyond 2K KV is implemented but not yet numerically verified.
- Speculative decoding (the official DMTP-5 drafter) is under study, not implemented.

## Credits

- Engine base: Strata by Niko Veit (MIT).
- Model: Mistral AI, NemoChonk-Nano-95B-A7B-Preview (modified MIT open-weight license).
