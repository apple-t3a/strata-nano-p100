// Phase 13 Stage 2: Host-CPU AVX2 PSHUFB MXFP4 routed-expert executor for Mistral 5 Nano.
// Runs missed experts directly out of Tier 2 host RAM in parallel with GPU Attention + Shared +
// GPU-hit experts (U4 shadow window), avoiding PCIe weight DMA and split-phase GPU launches.
//
// Geometry (1-card Nano MXFP4): LATENT=768 (24 blocks, 408 B/row), FF=4096 (128 blocks, 2176 B/row),
// slot = [up: FF * 408 B | down: LATENT * 2176 B] = 3,342,336 B (3.1875 MiB).
// Path 2A (default): AVX2 PSHUFB register LUT + FP32 FMA (rel_l2 ~3.6e-7, ~0.145 ms/expert on Zen 2 7T).
// Path 2B (opt-in):  AVX2 PSHUFB + Q8_0 maddubs/maddwd (~0.133 ms/expert, rel_l2 ~4.5e-3).
#pragma once

#if FNX_NANO

#if !defined(__CUDA_ARCH__) && defined(_MSC_VER) && (defined(_M_X64) || defined(_M_AMD64))
#define FNX_NANO_CPU_AVX2_AVAIL 1
#include <immintrin.h>
#include <intrin.h>
#elif !defined(__CUDA_ARCH__) && defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
#define FNX_NANO_CPU_AVX2_AVAIL 1
#include <immintrin.h>
#include <cpuid.h>
#else
#define FNX_NANO_CPU_AVX2_AVAIL 0
#endif

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#include "nano_tensors.hpp"

namespace fnx {
namespace nano_cpu {

constexpr int kLatent = nano::LATENT;       // 768
constexpr int kUpBlk = kLatent / 32;        // 24
constexpr size_t kUpRowBytes = kUpBlk * 17; // 408

struct Tables {
    alignas(16) int8_t fp4_int[16] = {
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12
    };
    float fp4_f32[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    float e8m0[256] = {};
    float e8m0_half[256] = {};
    bool avx2_ok = false;

    Tables() {
        for (int e = 0; e < 256; ++e) {
            float s;
            if (e == 0) {
                uint32_t u = 0x00400000u;
                std::memcpy(&s, &u, 4);
            } else if (e == 255) {
                s = std::ldexp(1.0f, 128);
            } else {
                uint32_t u = (uint32_t) e << 23;
                std::memcpy(&s, &u, 4);
            }
            e8m0[e] = s;
            e8m0_half[e] = s * 0.5f;
        }
#if FNX_NANO_CPU_AVX2_AVAIL
#ifdef _MSC_VER
        int info[4] = {};
        __cpuid(info, 0);
        if (info[0] >= 7) {
            int i1[4] = {}, i7[4] = {};
            __cpuid(i1, 1);
            __cpuidex(i7, 7, 0);
            const bool osxsave = (i1[2] & (1 << 27)) != 0;
            const bool avx = (i1[2] & (1 << 28)) != 0;
            const bool fma = (i1[2] & (1 << 12)) != 0;
            const bool avx2 = (i7[1] & (1 << 5)) != 0;
            if (osxsave && avx && fma && avx2) {
                const unsigned long long xcr0 = _xgetbv(0);
                avx2_ok = (xcr0 & 0x6) == 0x6;
            }
        }
#else
        avx2_ok = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
#endif
    }
};

inline const Tables& tables() {
    static const Tables t;
    return t;
}

inline float act_relu_tanh_sqr(float u) {
    if (u <= 0.0f) return 0.0f;
    const float c = 16.0f * std::tanh(u * (1.0f / 16.0f));
    return c * c;
}

inline void matvec_scalar_rows(const uint8_t* W, size_t rb, int nblk, const float* x,
                               float* out, int r0, int r1, bool do_act, float wt) {
    const Tables& T = tables();
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = W + (size_t) r * rb;
        float acc = 0.0f;
        for (int b = 0; b < nblk; ++b) {
            const uint8_t* blk = row + (size_t) b * 17;
            const uint8_t* qs = blk + 1;
            const float* xb = x + (size_t) b * 32;
            float s = 0.0f;
            for (int j = 0; j < 16; ++j) {
                const uint8_t q = qs[j];
                s += T.fp4_f32[q & 0xFu] * xb[j] + T.fp4_f32[q >> 4] * xb[j + 16];
            }
            acc += s * T.e8m0[blk[0]];
        }
        out[r] = do_act ? act_relu_tanh_sqr(acc) : (acc * wt);
    }
}

#if FNX_NANO_CPU_AVX2_AVAIL
inline float hsum8(__m256 x) {
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}

// Phase 15 Change 6A: 4-row unrolled AVX2 PSHUFB FP32 up-projection with cross-row NTA prefetch
// (eliminates row-boundary DDR4 stalls across 408B rows and avoids L3 pollution from streaming weights).
inline void matvec_avx2_f32_up_rows(const uint8_t* W, size_t rb, int nblk, const float* x,
                                    float* out, int r0, int r1) {
    const Tables& T = tables();
    const __m128i kv = _mm_load_si128((const __m128i*) T.fp4_int);
    const __m128i m4 = _mm_set1_epi8(0x0F);
    const float* ehalf = T.e8m0_half;
    int r = r0;
    if (r + 3 < r1) {
        const uint8_t* q0 = W + (size_t) r * rb;
        for (size_t po = 0; po < rb; po += 64) {
            _mm_prefetch((const char*) (q0 + po), _MM_HINT_NTA);
            _mm_prefetch((const char*) (q0 + rb + po), _MM_HINT_NTA);
            _mm_prefetch((const char*) (q0 + 2 * rb + po), _MM_HINT_NTA);
            _mm_prefetch((const char*) (q0 + 3 * rb + po), _MM_HINT_NTA);
        }
    }
    for (; r + 3 < r1; r += 4) {
        const uint8_t* p0 = W + (size_t) r * rb;
        const uint8_t* p1 = p0 + rb;
        const uint8_t* p2 = p1 + rb;
        const uint8_t* p3 = p2 + rb;
        const uint8_t* n0 = (r + 4 < r1) ? (p3 + rb) : nullptr;
        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps();
        __m256 a3 = _mm256_setzero_ps();
        for (int b = 0; b < nblk; ++b) {
            if (n0 && ((b & 3) == 0 || b == 22)) {
                const size_t po = (b == 22) ? 384 : (size_t) (b << 4);
                _mm_prefetch((const char*) (n0 + po), _MM_HINT_NTA);
                _mm_prefetch((const char*) (n0 + rb + po), _MM_HINT_NTA);
                _mm_prefetch((const char*) (n0 + 2 * rb + po), _MM_HINT_NTA);
                _mm_prefetch((const char*) (n0 + 3 * rb + po), _MM_HINT_NTA);
            }
            const float* xb = x + (size_t) b * 32;
            const __m256 x0 = _mm256_loadu_ps(xb);
            const __m256 x1 = _mm256_loadu_ps(xb + 8);
            const __m256 x2 = _mm256_loadu_ps(xb + 16);
            const __m256 x3 = _mm256_loadu_ps(xb + 24);
            const size_t off = (size_t) b * 17;
            auto do_row = [&](const uint8_t* p, __m256& a) {
                const uint8_t* blk = p + off;
                const __m128i q = _mm_loadu_si128((const __m128i*) (blk + 1));
                const __m128i lo = _mm_shuffle_epi8(kv, _mm_and_si128(q, m4));
                const __m128i hi = _mm_shuffle_epi8(kv, _mm_and_si128(_mm_srli_epi16(q, 4), m4));
                __m256 s = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), x0);
                s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), x1, s);
                s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), x2, s);
                s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), x3, s);
                a = _mm256_fmadd_ps(s, _mm256_set1_ps(ehalf[blk[0]]), a);
            };
            do_row(p0, a0);
            do_row(p1, a1);
            do_row(p2, a2);
            do_row(p3, a3);
        }
        out[r]     = act_relu_tanh_sqr(hsum8(a0));
        out[r + 1] = act_relu_tanh_sqr(hsum8(a1));
        out[r + 2] = act_relu_tanh_sqr(hsum8(a2));
        out[r + 3] = act_relu_tanh_sqr(hsum8(a3));
    }
    for (; r < r1; ++r) {
        const uint8_t* p0 = W + (size_t) r * rb;
        __m256 a0 = _mm256_setzero_ps();
        for (int b = 0; b < nblk; ++b) {
            const float* xb = x + (size_t) b * 32;
            const uint8_t* blk = p0 + (size_t) b * 17;
            const __m128i q = _mm_loadu_si128((const __m128i*) (blk + 1));
            const __m128i lo = _mm_shuffle_epi8(kv, _mm_and_si128(q, m4));
            const __m128i hi = _mm_shuffle_epi8(kv, _mm_and_si128(_mm_srli_epi16(q, 4), m4));
            __m256 s = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), _mm256_loadu_ps(xb));
            s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), _mm256_loadu_ps(xb + 8), s);
            s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), _mm256_loadu_ps(xb + 16), s);
            s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), _mm256_loadu_ps(xb + 24), s);
            a0 = _mm256_fmadd_ps(s, _mm256_set1_ps(ehalf[blk[0]]), a0);
        }
        out[r] = act_relu_tanh_sqr(hsum8(a0));
    }
    _mm256_zeroupper();
}

// Phase 15 Change 6A: Exact sparse-block + 8-elem quarter-mask 4-row unrolled AVX2 FP32 down-projection.
// Exploits ReLU^2 sparsity (89.3% zero elems, 45.5% zero 8-elem quarters, 24.7% zero 16-elem halves,
// 9.8% zero 32-elem blocks): skips DRAM loads for all-zero 32-blocks and skips unused halves/quarters
// via 15-way compile-time specialization (zero inner branches, 100% bit-exact FP32 vs dense Path 2A).
struct NzBlk {
    uint16_t b;
    uint16_t off;
    uint8_t qmask;   // bit0:[0..7], bit1:[8..15], bit2:[16..23], bit3:[24..31]
};

inline int build_nz_blocks(const float* x, int nblk, NzBlk* dst) {
    const __m256 z = _mm256_setzero_ps();
    int n = 0;
    for (int b = 0; b < nblk; ++b) {
        const float* xb = x + (size_t) b * 32;
        uint8_t qm = 0;
        if (_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(xb),      z, _CMP_NEQ_OQ))) qm |= 1u;
        if (_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(xb + 8),  z, _CMP_NEQ_OQ))) qm |= 2u;
        if (_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(xb + 16), z, _CMP_NEQ_OQ))) qm |= 4u;
        if (_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(xb + 24), z, _CMP_NEQ_OQ))) qm |= 8u;
        if (qm) {
            dst[n++] = {(uint16_t) b, (uint16_t) (b * 17), qm};
        }
    }
    return n;
}

template <uint8_t QM>
inline void down_blk_row(const uint8_t* blk, const __m256& x0, const __m256& x1, const __m256& x2, const __m256& x3,
                         __m128i kv, __m128i m4, const float* ehalf, __m256& a) {
    constexpr bool need_b0 = (QM & 0x5u) != 0;   // q0 or q2 -> bytes 1..8
    constexpr bool need_b1 = (QM & 0xAu) != 0;   // q1 or q3 -> bytes 9..16
    __m128i q;
    if constexpr (need_b0 && need_b1) q = _mm_loadu_si128((const __m128i*) (blk + 1));
    else if constexpr (need_b0)       q = _mm_loadl_epi64((const __m128i*) (blk + 1));
    else                              q = _mm_loadl_epi64((const __m128i*) (blk + 9));
    __m256 s;
    constexpr bool has0 = (QM & 1u) != 0;
    constexpr bool has01 = (QM & 3u) != 0;
    constexpr bool has012 = (QM & 7u) != 0;
    if constexpr (has01) {
        const __m128i lo = _mm_shuffle_epi8(kv, _mm_and_si128(q, m4));
        if constexpr (has0) {
            s = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), x0);
        }
        if constexpr ((QM & 2u) != 0) {
            const __m128i lo1 = need_b0 ? _mm_srli_si128(lo, 8) : lo;
            const __m256 w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo1));
            if constexpr (has0) s = _mm256_fmadd_ps(w1, x1, s);
            else                s = _mm256_mul_ps(w1, x1);
        }
    }
    if constexpr ((QM & 0xCu) != 0) {
        const __m128i hi = _mm_shuffle_epi8(kv, _mm_and_si128(_mm_srli_epi16(q, 4), m4));
        if constexpr ((QM & 4u) != 0) {
            const __m256 w2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi));
            if constexpr (has01) s = _mm256_fmadd_ps(w2, x2, s);
            else                 s = _mm256_mul_ps(w2, x2);
        }
        if constexpr ((QM & 8u) != 0) {
            const __m128i hi1 = need_b0 ? _mm_srli_si128(hi, 8) : hi;
            const __m256 w3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi1));
            if constexpr (has012) s = _mm256_fmadd_ps(w3, x3, s);
            else                  s = _mm256_mul_ps(w3, x3);
        }
    }
    a = _mm256_fmadd_ps(s, _mm256_set1_ps(ehalf[blk[0]]), a);
}

template <uint8_t QM>
inline void down_blk4(const uint8_t* p0, const uint8_t* p1, const uint8_t* p2, const uint8_t* p3,
                      size_t off, const float* xb, __m128i kv, __m128i m4, const float* ehalf,
                      __m256& a0, __m256& a1, __m256& a2, __m256& a3) {
    __m256 x0{}, x1{}, x2{}, x3{};
    if constexpr (QM & 1u) x0 = _mm256_loadu_ps(xb);
    if constexpr (QM & 2u) x1 = _mm256_loadu_ps(xb + 8);
    if constexpr (QM & 4u) x2 = _mm256_loadu_ps(xb + 16);
    if constexpr (QM & 8u) x3 = _mm256_loadu_ps(xb + 24);
    down_blk_row<QM>(p0 + off, x0, x1, x2, x3, kv, m4, ehalf, a0);
    down_blk_row<QM>(p1 + off, x0, x1, x2, x3, kv, m4, ehalf, a1);
    down_blk_row<QM>(p2 + off, x0, x1, x2, x3, kv, m4, ehalf, a2);
    down_blk_row<QM>(p3 + off, x0, x1, x2, x3, kv, m4, ehalf, a3);
}

inline void matvec_avx2_f32_down_sparse(const uint8_t* W, size_t rb, const NzBlk* nz, int nnz,
                                        const float* x, float* out, int r0, int r1, float wt) {
    if (nnz == 0) {
        for (int r = r0; r < r1; ++r) out[r] = 0.0f;
        return;
    }
    const Tables& T = tables();
    const __m128i kv = _mm_load_si128((const __m128i*) T.fp4_int);
    const __m128i m4 = _mm_set1_epi8(0x0F);
    const float* ehalf = T.e8m0_half;
    int r = r0;
    for (; r + 3 < r1; r += 4) {
        const uint8_t* p0 = W + (size_t) r * rb;
        const uint8_t* p1 = p0 + rb;
        const uint8_t* p2 = p1 + rb;
        const uint8_t* p3 = p2 + rb;
        const uint8_t* n0 = (r + 4 < r1) ? (p3 + rb) : nullptr;
        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps();
        __m256 a3 = _mm256_setzero_ps();
        for (int k = 0; k < nnz; ++k) {
            if (k + 12 < nnz) {
                const size_t po = nz[k + 12].off;
                _mm_prefetch((const char*) (p0 + po), _MM_HINT_NTA);
                _mm_prefetch((const char*) (p1 + po), _MM_HINT_NTA);
                _mm_prefetch((const char*) (p2 + po), _MM_HINT_NTA);
                _mm_prefetch((const char*) (p3 + po), _MM_HINT_NTA);
            } else if (n0) {
                const int nk = k + 12 - nnz;
                if (nk < nnz) {
                    const size_t po = nz[nk].off;
                    _mm_prefetch((const char*) (n0 + po), _MM_HINT_NTA);
                    _mm_prefetch((const char*) (n0 + rb + po), _MM_HINT_NTA);
                    _mm_prefetch((const char*) (n0 + 2 * rb + po), _MM_HINT_NTA);
                    _mm_prefetch((const char*) (n0 + 3 * rb + po), _MM_HINT_NTA);
                }
            }
            const size_t off = nz[k].off;
            const float* xb = x + (size_t) nz[k].b * 32;
            switch (nz[k].qmask) {
                case 1:  down_blk4<1> (p0, p1, p2, p3, off, xb, kv, m4, ehalf, a0, a1, a2, a3); break;
                case 2:  down_blk4<2> (p0, p1, p2, p3, off, xb, kv, m4, ehalf, a0, a1, a2, a3); break;
                case 3:  down_blk4<3> (p0, p1, p2, p3, off, xb, kv, m4, ehalf, a0, a1, a2, a3); break;
                case 4:  down_blk4<4> (p0, p1, p2, p3, off, xb, kv, m4, ehalf, a0, a1, a2, a3); break;
                case 5:  down_blk4<5> (p0, p1, p2, p3, off, xb, kv, m4, ehalf, a0, a1, a2, a3); break;
                case 6:  down_blk4<6> (p0, p1, p2, p3, off, xb, kv, m4, ehalf, a0, a1, a2, a3); break;
                case 7:  down_blk4<7> (p0, p1, p2, p3, off, xb, kv, m4, ehalf, a0, a1, a2, a3); break;
                case 8:  down_blk4<8> (p0, p1, p2, p3, off, xb, kv, m4, ehalf, a0, a1, a2, a3); break;
                case 9:  down_blk4<9> (p0, p1, p2, p3, off, xb, kv, m4, ehalf, a0, a1, a2, a3); break;
                case 10: down_blk4<10>(p0, p1, p2, p3, off, xb, kv, m4, ehalf, a0, a1, a2, a3); break;
                case 11: down_blk4<11>(p0, p1, p2, p3, off, xb, kv, m4, ehalf, a0, a1, a2, a3); break;
                case 12: down_blk4<12>(p0, p1, p2, p3, off, xb, kv, m4, ehalf, a0, a1, a2, a3); break;
                case 13: down_blk4<13>(p0, p1, p2, p3, off, xb, kv, m4, ehalf, a0, a1, a2, a3); break;
                case 14: down_blk4<14>(p0, p1, p2, p3, off, xb, kv, m4, ehalf, a0, a1, a2, a3); break;
                default: down_blk4<15>(p0, p1, p2, p3, off, xb, kv, m4, ehalf, a0, a1, a2, a3); break;
            }
        }
        out[r]     = hsum8(a0) * wt;
        out[r + 1] = hsum8(a1) * wt;
        out[r + 2] = hsum8(a2) * wt;
        out[r + 3] = hsum8(a3) * wt;
    }
    for (; r < r1; ++r) {
        const uint8_t* p0 = W + (size_t) r * rb;
        __m256 a0 = _mm256_setzero_ps();
        for (int k = 0; k < nnz; ++k) {
            const uint8_t* blk = p0 + nz[k].off;
            const float* xb = x + (size_t) nz[k].b * 32;
            const __m128i q = _mm_loadu_si128((const __m128i*) (blk + 1));
            const __m128i lo = _mm_shuffle_epi8(kv, _mm_and_si128(q, m4));
            const __m128i hi = _mm_shuffle_epi8(kv, _mm_and_si128(_mm_srli_epi16(q, 4), m4));
            __m256 s = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), _mm256_loadu_ps(xb));
            s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), _mm256_loadu_ps(xb + 8), s);
            s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), _mm256_loadu_ps(xb + 16), s);
            s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), _mm256_loadu_ps(xb + 24), s);
            a0 = _mm256_fmadd_ps(s, _mm256_set1_ps(ehalf[blk[0]]), a0);
        }
        out[r] = hsum8(a0) * wt;
    }
    _mm256_zeroupper();
}

struct Q8Vec {
    alignas(32) int8_t qs[FF_CARD_MAX];
    alignas(32) float d[FF_CARD_MAX / 32];
};

inline void quantize_q8_avx2(const float* x, int n, Q8Vec& q, bool nonneg) {
    const int nb = n / 32;
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    for (int b = 0; b < nb; ++b) {
        const float* xb = x + (size_t) b * 32;
        __m256 v0 = _mm256_loadu_ps(xb), v1 = _mm256_loadu_ps(xb + 8);
        __m256 v2 = _mm256_loadu_ps(xb + 16), v3 = _mm256_loadu_ps(xb + 24);
        __m256 m01 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, v0), _mm256_andnot_ps(sign_mask, v1));
        __m256 m23 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, v2), _mm256_andnot_ps(sign_mask, v3));
        __m256 mx = _mm256_max_ps(m01, m23);
        __m128 m4 = _mm_max_ps(_mm256_extractf128_ps(mx, 1), _mm256_castps256_ps128(mx));
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        m4 = _mm_max_ss(m4, _mm_movehdup_ps(m4));
        const float amax = _mm_cvtss_f32(m4);
        const float maxq = nonneg ? 255.0f : 127.0f;
        const float d = amax / maxq;
        const float id = d > 0.0f ? (1.0f / d) : 0.0f;
        q.d[b] = d;
        const __m256 vid = _mm256_set1_ps(id);
        __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(v0, vid));
        __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(v1, vid));
        __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(v2, vid));
        __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(v3, vid));
        __m128i p01 = _mm_packs_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256(i0, 1));
        __m128i p23 = _mm_packs_epi32(_mm256_castsi256_si128(i1), _mm256_extracti128_si256(i1, 1));
        __m128i p45 = _mm_packs_epi32(_mm256_castsi256_si128(i2), _mm256_extracti128_si256(i2, 1));
        __m128i p67 = _mm_packs_epi32(_mm256_castsi256_si128(i3), _mm256_extracti128_si256(i3, 1));
        __m128i b0 = nonneg ? _mm_packus_epi16(p01, p23) : _mm_packs_epi16(p01, p23);
        __m128i b1 = nonneg ? _mm_packus_epi16(p45, p67) : _mm_packs_epi16(p45, p67);
        _mm_store_si128((__m128i*) (q.qs + b * 32), b0);
        _mm_store_si128((__m128i*) (q.qs + b * 32 + 16), b1);
    }
    _mm256_zeroupper();
}

// Path 2B: Q8_0 activation + AVX2 PSHUFB + vpmaddubsw + vpmaddwd
inline void matvec_avx2_q8_rows(const uint8_t* W, size_t rb, int nblk, const Q8Vec& xq,
                                float* out, int r0, int r1, bool do_act, bool x_nonneg, float wt) {
    const Tables& T = tables();
    const __m128i kv = _mm_load_si128((const __m128i*) T.fp4_int);
    const __m128i m4 = _mm_set1_epi8(0x0F);
    const __m256i ones = _mm256_set1_epi16(1);
    const float* ehalf = T.e8m0_half;
    int r = r0;
    for (; r + 1 < r1; r += 2) {
        const uint8_t* p0 = W + (size_t) r * rb;
        const uint8_t* p1 = p0 + rb;
        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
        for (int b = 0; b < nblk; ++b) {
            const __m256i yv = _mm256_load_si256((const __m256i*) (xq.qs + b * 32));
            const float dx = xq.d[b];
            {
                const uint8_t* blk = p0 + (size_t) b * 17;
                if (b + 8 < nblk) _mm_prefetch((const char*) (blk + 136), _MM_HINT_T0);
                const __m128i q = _mm_loadu_si128((const __m128i*) (blk + 1));
                const __m128i lo = _mm_shuffle_epi8(kv, _mm_and_si128(q, m4));
                const __m128i hi = _mm_shuffle_epi8(kv, _mm_and_si128(_mm_srli_epi16(q, 4), m4));
                const __m256i v = _mm256_set_m128i(hi, lo);
                const __m256i prod = x_nonneg ? _mm256_maddubs_epi16(yv, v)
                                              : _mm256_maddubs_epi16(_mm256_abs_epi8(v), _mm256_sign_epi8(yv, v));
                const __m256i p32 = _mm256_madd_epi16(prod, ones);
                a0 = _mm256_fmadd_ps(_mm256_set1_ps(ehalf[blk[0]] * dx), _mm256_cvtepi32_ps(p32), a0);
            }
            {
                const uint8_t* blk = p1 + (size_t) b * 17;
                if (b + 8 < nblk) _mm_prefetch((const char*) (blk + 136), _MM_HINT_T0);
                const __m128i q = _mm_loadu_si128((const __m128i*) (blk + 1));
                const __m128i lo = _mm_shuffle_epi8(kv, _mm_and_si128(q, m4));
                const __m128i hi = _mm_shuffle_epi8(kv, _mm_and_si128(_mm_srli_epi16(q, 4), m4));
                const __m256i v = _mm256_set_m128i(hi, lo);
                const __m256i prod = x_nonneg ? _mm256_maddubs_epi16(yv, v)
                                              : _mm256_maddubs_epi16(_mm256_abs_epi8(v), _mm256_sign_epi8(yv, v));
                const __m256i p32 = _mm256_madd_epi16(prod, ones);
                a1 = _mm256_fmadd_ps(_mm256_set1_ps(ehalf[blk[0]] * dx), _mm256_cvtepi32_ps(p32), a1);
            }
        }
        const float v0 = hsum8(a0), v1 = hsum8(a1);
        out[r] = do_act ? act_relu_tanh_sqr(v0) : (v0 * wt);
        out[r + 1] = do_act ? act_relu_tanh_sqr(v1) : (v1 * wt);
    }
    for (; r < r1; ++r) {
        const uint8_t* p0 = W + (size_t) r * rb;
        __m256 a0 = _mm256_setzero_ps();
        for (int b = 0; b < nblk; ++b) {
            const __m256i yv = _mm256_load_si256((const __m256i*) (xq.qs + b * 32));
            const uint8_t* blk = p0 + (size_t) b * 17;
            const __m128i q = _mm_loadu_si128((const __m128i*) (blk + 1));
            const __m128i lo = _mm_shuffle_epi8(kv, _mm_and_si128(q, m4));
            const __m128i hi = _mm_shuffle_epi8(kv, _mm_and_si128(_mm_srli_epi16(q, 4), m4));
            const __m256i v = _mm256_set_m128i(hi, lo);
            const __m256i prod = x_nonneg ? _mm256_maddubs_epi16(yv, v)
                                          : _mm256_maddubs_epi16(_mm256_abs_epi8(v), _mm256_sign_epi8(yv, v));
            const __m256i p32 = _mm256_madd_epi16(prod, ones);
            a0 = _mm256_fmadd_ps(_mm256_set1_ps(ehalf[blk[0]] * xq.d[b]), _mm256_cvtepi32_ps(p32), a0);
        }
        const float v0 = hsum8(a0);
        out[r] = do_act ? act_relu_tanh_sqr(v0) : (v0 * wt);
    }
    _mm256_zeroupper();
}
#endif

// Persistent 2-stage hybrid spin/sleep worker pool (caller = tid 0, workers = 1..nt-1).
// Spins with _mm_pause() across layers of active generation (sub-microsecond wakeup),
// then sleeps on condition_variable after ~4 ms of idle time (0% idle CPU).
struct CpuMoePool {
    int nt = 0;
    bool pin_phys = false;
    std::vector<std::thread> workers;
    std::atomic<int> gen{0};
    std::atomic<int> done{0};
    std::atomic<bool> stop{false};
    std::atomic<int> sleepers{0};
    std::mutex sleep_mtx;
    std::condition_variable sleep_cv;

    // Active job parameters
    int mode = 1;       // 1 = FP32 act (Path 2A), 2 = Q8_0 act (Path 2B)
    int step = 0;       // 0 = up + act, 1 = down * wt
    int nm = 0;
    int ffl = FF_CARD_MAX;
    size_t up_stride = 0;
    size_t dn_rb = 0;
    const uint8_t* ptrs[TOPK] = {};
    float wts[TOPK] = {};
    const float* lat = nullptr;
    float* out_base = nullptr;
    alignas(64) float acts[TOPK][FF_CARD_MAX] = {};
#if FNX_NANO_CPU_AVX2_AVAIL
    NzBlk nz_blks[TOPK][FF_CARD_MAX / 32] = {};
    int nz_cnt[TOPK] = {};
    Q8Vec lat_q8;
    Q8Vec act_q8[TOPK];
#endif

    void ensure(int want_nt) {
        if (nt > 0) return;
        const int hw = (int) std::thread::hardware_concurrency();
        if (want_nt <= 0) want_nt = 7;
        if (hw > 0 && want_nt > hw) want_nt = hw;
        if (want_nt < 1) want_nt = 1;
        nt = want_nt;
        (void) tables();
        pin_phys = (hw >= 2 * nt && nt <= 8);
        for (int t = 1; t < nt; ++t) {
            const bool pp = pin_phys;
            workers.emplace_back([this, t, pp] {
#ifdef _WIN32
                // Pin worker threads to distinct physical cores (2, 4, 6, ..., 2*t),
                // while caller thread pins to core 0, leaving core 14 free for OS + CUDA driver when nt=7.
                if (pp) SetThreadAffinityMask(GetCurrentThread(), 1ull << (t * 2));
#endif
                int seen = 0;
                while (true) {
                    int g = gen.load(std::memory_order_acquire);
                    if (g == seen) {
                        // Active spin window (~4 ms) so inter-layer dispatch has < 1 us latency
                        bool woke = false;
                        for (int sp = 0; sp < 400000; ++sp) {
#if FNX_NANO_CPU_AVX2_AVAIL
                            _mm_pause();
#endif
                            g = gen.load(std::memory_order_acquire);
                            if (g != seen || stop.load(std::memory_order_relaxed)) { woke = true; break; }
                        }
                        if (!woke) {
                            sleepers.fetch_add(1, std::memory_order_seq_cst);
                            if (gen.load(std::memory_order_seq_cst) == seen && !stop.load(std::memory_order_relaxed)) {
                                std::unique_lock<std::mutex> lk(sleep_mtx);
                                sleep_cv.wait(lk, [&] {
                                    return gen.load(std::memory_order_acquire) != seen || stop.load(std::memory_order_relaxed);
                                });
                            }
                            sleepers.fetch_sub(1, std::memory_order_relaxed);
                            g = gen.load(std::memory_order_acquire);
                        }
                    }
                    seen = g;
                    if (stop.load(std::memory_order_relaxed)) return;
                    run_slice(t);
                    done.fetch_add(1, std::memory_order_release);
                }
            });
        }
    }

    void run_slice(int tid) {
        const bool use_avx2 = tables().avx2_ok;
        if (step == 0) {
            const int total = nm * ffl;
            const int r0 = (total * tid) / nt;
            const int r1 = (total * (tid + 1)) / nt;
            int cur = r0;
            while (cur < r1) {
                const int m = cur / ffl;
                const int lo = cur % ffl;
                const int hi = std::min(ffl, lo + (r1 - cur));
#if FNX_NANO_CPU_AVX2_AVAIL
                if (use_avx2 && mode == 2)
                    matvec_avx2_q8_rows(ptrs[m], kUpRowBytes, kUpBlk, lat_q8, acts[m], lo, hi, true, false, 1.0f);
                else if (use_avx2)
                    matvec_avx2_f32_up_rows(ptrs[m], kUpRowBytes, kUpBlk, lat, acts[m], lo, hi);
                else
#endif
                    matvec_scalar_rows(ptrs[m], kUpRowBytes, kUpBlk, lat, acts[m], lo, hi, true, 1.0f);
                cur += (hi - lo);
            }
        } else {
            const int dn_blk = ffl >> 5;
            const int total = nm * kLatent;
            const int r0 = (total * tid) / nt;
            const int r1 = (total * (tid + 1)) / nt;
            int cur = r0;
            while (cur < r1) {
                const int m = cur / kLatent;
                const int lo = cur % kLatent;
                const int hi = std::min(kLatent, lo + (r1 - cur));
                float* dst = out_base + (size_t) m * kLatent;
#if FNX_NANO_CPU_AVX2_AVAIL
                if (use_avx2 && mode == 2)
                    matvec_avx2_q8_rows(ptrs[m] + up_stride, dn_rb, dn_blk, act_q8[m], dst, lo, hi, false, true, wts[m]);
                else if (use_avx2)
                    matvec_avx2_f32_down_sparse(ptrs[m] + up_stride, dn_rb, nz_blks[m], nz_cnt[m], acts[m], dst, lo, hi, wts[m]);
                else
#endif
                    matvec_scalar_rows(ptrs[m] + up_stride, dn_rb, dn_blk, acts[m], dst, lo, hi, false, wts[m]);
                cur += (hi - lo);
            }
        }
    }

    void dispatch(int st) {
        step = st;
        if (nt <= 1) {
            run_slice(0);
            return;
        }
        done.store(0, std::memory_order_relaxed);
        gen.fetch_add(1, std::memory_order_seq_cst);
        if (sleepers.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(sleep_mtx);
            sleep_cv.notify_all();
        }
        run_slice(0);
        while (done.load(std::memory_order_acquire) < nt - 1) {
#if FNX_NANO_CPU_AVX2_AVAIL
            _mm_pause();
#endif
        }
    }

    void run_layer(int m_mode, int n_miss, int ff_local, size_t up_s, size_t dn_row_bytes,
                   const uint8_t* const* exps, const float* x_lat, const float* w_in, float* out_tmp_lat) {
#ifdef _WIN32
        thread_local bool caller_pinned = false;
        if (pin_phys && !caller_pinned) {
            SetThreadAffinityMask(GetCurrentThread(), 1ull << 0);
            caller_pinned = true;
        }
#endif
        mode = m_mode;
        nm = n_miss;
        ffl = ff_local;
        up_stride = up_s;
        dn_rb = dn_row_bytes;
        lat = x_lat;
        out_base = out_tmp_lat;
        for (int i = 0; i < nm; ++i) { ptrs[i] = exps[i]; wts[i] = w_in[i]; }
#if FNX_NANO_CPU_AVX2_AVAIL
        if (mode == 2 && tables().avx2_ok) quantize_q8_avx2(x_lat, kLatent, lat_q8, false);
#endif
        dispatch(0);
#if FNX_NANO_CPU_AVX2_AVAIL
        if (tables().avx2_ok) {
            if (mode == 2) {
                for (int i = 0; i < nm; ++i) quantize_q8_avx2(acts[i], ffl, act_q8[i], true);
            } else {
                const int dn_blk = ffl >> 5;
                for (int i = 0; i < nm; ++i) nz_cnt[i] = build_nz_blocks(acts[i], dn_blk, nz_blks[i]);
            }
        }
#endif
        dispatch(1);
    }

    ~CpuMoePool() {
        stop.store(true, std::memory_order_release);
        gen.fetch_add(1, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(sleep_mtx);
            sleep_cv.notify_all();
        }
        for (auto& w : workers)
            if (w.joinable()) w.join();
    }
};

inline CpuMoePool& pool() {
    static CpuMoePool p;
    return p;
}

}  // namespace nano_cpu
}  // namespace fnx

#endif  // FNX_NANO
