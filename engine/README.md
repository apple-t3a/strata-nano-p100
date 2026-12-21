# Engine source — Mistral 5 Nano on Tesla P100 (sm_60)

The source changes behind the results in this repository: a from-scratch
NemoChonk-Nano trunk for Strata, sm_60 (Pascal GP100) kernels, and the
tiered SSD/RAM offload configuration that reached **72.66 tok/s** on a
single Tesla P100 16 GB.

## State of this snapshot

Phase-15 final state (the configuration that produced the published
numbers), with one disclosed exception: `nano_trunk.cu` also contains two
later, opt-in instrumentation additions — a hidden-state dump
(`FNX_NANO_DUMPHEAD`, for speculative-decoding acceptance measurement)
and a prefill profiler (`FNX_NANO_PF_PROF`). Both are environment-gated,
off by default, and verified not to change generation output
(top-1 32/32, KL 0 against the phase-15 build).

## Base

- Upstream: https://github.com/Niko1221/Strata (MIT License)
- Base commit: `781d7d55abe30e99eb9394a8601f68536cf99f6c`

## How to apply

Clone this repository and upstream Strata side by side, then apply the
patch and copy the new files over the upstream tree. PowerShell (the
measured environment is Windows):

```powershell
git clone https://github.com/apple-t3a/strata-nano-p100.git
git clone https://github.com/Niko1221/Strata.git
cd Strata
git checkout 781d7d55abe30e99eb9394a8601f68536cf99f6c
git apply ..\strata-nano-p100\engine\strata-nano-p100.patch
Copy-Item ..\strata-nano-p100\engine\src\split\src\* engine\src\split\src\
Copy-Item ..\strata-nano-p100\engine\src\split\tools\* engine\src\split\tools\
```

The same steps in POSIX shell:

```sh
git clone https://github.com/apple-t3a/strata-nano-p100.git
git clone https://github.com/Niko1221/Strata.git
cd Strata
git checkout 781d7d55abe30e99eb9394a8601f68536cf99f6c
git apply ../strata-nano-p100/engine/strata-nano-p100.patch
cp ../strata-nano-p100/engine/src/split/src/* engine/src/split/src/
cp ../strata-nano-p100/engine/src/split/tools/* engine/src/split/tools/
```

## Contents

- `strata-nano-p100.patch` — all modifications to upstream files
  (30 files, +1,563 / −141 lines): Nano geometry support in the model
  layer, Pascal fallbacks (`__dp4a` software path, WMMA SIMT path,
  `__match_any_sync` ballot path), tier/residency wiring.
- New files (under `engine/src/split/`):
  - `src/nano_trunk.cu` / `nano_trunk.cuh` — the Nano trunk (~4,800 lines)
  - `src/nano_hc.cuh` — hyper-connection implementation for Nano
  - `src/nano_cpu_moe.hpp` — CPU missed-expert execution (AVX2)
  - `src/nano_tensors.hpp` — GGUF tensor reader support for Nano
  - `src/nano_iq2_tables.cuh` — IQ2_XXS tables
  - `src/pascal_compat.cuh` — sm_60 compatibility shims
  - `tools/` — parity / tensor / HC test programs
  - (`qwen4_tensors.hpp`, `tools/qwen4_tensor_test.cpp` — from the
    earlier Qwen4 work in the same tree; not part of the Nano path.)

## Build (as measured)

- Windows, MSVC 14.44, CUDA 12.8, arch 60, the `FNX_NANO` build of the
  split engine (single-card configuration).
- Runtime configuration for the published numbers:
  `FNX_NANO_TIER_POLICY=slru`, `FNX_NANO_CPU_MISS=1`,
  `FNX_NANO_CPU_PROMO=0`, `FNX_NANO_CPU_STEAL=1`, VRAM tier budget
  10.5 GiB, weights on SSD (MXFP4), one P100 on a PCIe Gen3 x16 link.

## License

Upstream Strata is MIT (see its `LICENSE`). These changes are offered
under the same MIT terms.
