#pragma once
// Pascal (sm_60, GP100) fallbacks for the three instructions the prompt-path kernels were written
// against and this card does not have: DP4A (sm_61+), WMMA (sm_70+) and __match_any_sync (sm_70+).
// Included by kernels.cu only, after qdot.cuh. Everything below is compiled only for a CUDA arch
// below the one that has the instruction (FNX_ARCH branches); sm_70+ and HIP builds see none of
// it, and the names it shadows are shadowed inside this TU alone.
//
// The integer forms are exact: the same byte products and adds as the instructions'. The WMMA
// forms are the tiles' own math redone as f32 FMA loops at the call sites (attn_prompt.cuh,
// qsa.cuh) through the element helpers at the bottom: same operands, same accumulation targets,
// but a sequential summation order where the tensor cores sum in their own tree order, so a tile
// out of this path is the same math, not the same bits as a tensor-core tile. tools/
// pascal_compat_test.cu checks every form here against CPU references.

#include <cuda_fp16.h>

#include <cstdint>

#if !FNX_HIP && FNX_ARCH < 61
// __dp4a(a, b, c): four byte products added to c, signed (the int overload) or unsigned. ggml's
// ggml_cuda_dp4a spells the signed one the same way for __CUDA_ARCH__ < 610 (qdot.cuh's qd_dp4a
// keeps its own guarded copy; this one is for the call sites that name the instruction itself).
// The nibble dots in moe_q4k.cuh pass values 0..15 in the signed operand, where the signed and
// unsigned readings of a byte agree, so the one signed form serves them too.
__device__ __forceinline__ int fnx_dp4a_s60(int a, int b, int c) {
    const int8_t* a8 = reinterpret_cast<const int8_t*>(&a);
    const int8_t* b8 = reinterpret_cast<const int8_t*>(&b);
    return c + a8[0] * b8[0] + a8[1] * b8[1] + a8[2] * b8[2] + a8[3] * b8[3];
}
__device__ __forceinline__ unsigned fnx_dp4a_s60(unsigned a, unsigned b, unsigned c) {
    const uint8_t* a8 = reinterpret_cast<const uint8_t*>(&a);
    const uint8_t* b8 = reinterpret_cast<const uint8_t*>(&b);
    return c + (unsigned) (a8[0] * b8[0] + a8[1] * b8[1] + a8[2] * b8[2] + a8[3] * b8[3]);
}
#define __dp4a fnx_dp4a_s60
#endif

#if !FNX_HIP && FNX_ARCH < 70
// __match_any_sync(mask, v): the mask of the lanes in mask whose v equals the caller's. Ballot
// form: each distinct value present is broadcast from its first lane and its group balloted off,
// until none are left; a lane keeps the group it is in. The intrinsic's own rule applies: every
// lane of mask calls, with the same mask, converged.
__device__ __forceinline__ unsigned fnx_match_any_s60(unsigned mask, unsigned v) {
    const int lane = (int) (threadIdx.x & 31);
    unsigned peers = 0, todo = mask;
    while (todo) {
        const int first = __ffs(todo) - 1;
        const unsigned fv = __shfl_sync(mask, v, first);
        const unsigned group = __ballot_sync(mask, v == fv);
        if ((group >> lane) & 1u) peers = group;
        todo &= ~group;
    }
    return peers;
}
#define __match_any_sync fnx_match_any_s60

// The WMMA tiles' elements as plain f32 dots; the call sites keep the tiles' shared-memory
// layouts and stores, only the fragment machinery is replaced by these.
// a Q.K partial over 32 dims (attn_prompt.cuh's S tile: one warp's k-slice of the 16x16 tile)
__device__ __forceinline__ float fnx_qk32_s60(const __half* q, const __half* k) {
    float s = 0.f;
#pragma unroll
    for (int d = 0; d < 32; ++d) s = fmaf(__half2float(q[d]), __half2float(k[d]), s);
    return s;
}
// a P.V element over npos positions: p contiguous, v strided by ldv (attn_prompt.cuh's P V tile)
__device__ __forceinline__ float fnx_pv_s60(const __half* p, const __half* v, int ldv, int npos) {
    float s = 0.f;
    for (int i = 0; i < npos; ++i) s = fmaf(__half2float(p[i]), __half2float(v[(size_t) i * ldv]), s);
    return s;
}
// a QSA score tile element: the query in its f16 hi/lo split against one pooled key, the two
// halves dotted apart and added, as the tensor path's two mma passes accumulate them
// (qsa.cuh's k_idx_score_tc)
__device__ __forceinline__ float fnx_qsa_dot_s60(const __half* qh, const __half* ql, const __half* k, int dim) {
    float hi = 0.f, lo = 0.f;
#pragma unroll 4
    for (int d = 0; d < dim; ++d) {
        hi = fmaf(__half2float(qh[d]), __half2float(k[d]), hi);
        lo = fmaf(__half2float(ql[d]), __half2float(k[d]), lo);
    }
    return hi + lo;
}
#endif
