// Mistral 5 Nano's trunk (phase 7 / phase 9): see nano_trunk.cuh for the design.
// The arithmetic mirrors llama.cpp's nemochonk trunk (PR #35028 tree, src/models/nemochonk.cpp)
// and the ggml kernels it runs (gated_delta_net.cu, ggml-cpu/ops.cpp).
//
// Phase 9 optimizations:
// 1. Dynamic 3-tier routed-expert cache (Model::nano_pool): global VRAM CLOCK pool strictly
//    within FNX_NANO_TIER_VRAM_GIB + pre-sliced contiguous host RAM tier + pinned double-buffered
//    async H2D DMA on b.st2 overlapped with latent_down + shared expert on b.st.
// 2. 56-SM batched parallel expert kernels (k_exp_up / k_exp_down for MXFP4, IQ2_XXS, Q2_K):
//    coalesced weight loads into shared memory, bank-conflict-free padded activation staging,
//    LUT + bit-shift E8M0 (no ldexpf), all TOPK picks in 2 launches + deterministic k_sum_lat.
// 3. GPU-side HOSTRING FP32 all-reduce (k_nano_allreduce_f32, FNX_NANO_GPU_SUM=0 for host fallback)
//    with fused MoE partial sums (lat_part + shared down in one all-reduce) and GPU top-10 routing.
// 4. Split q8_1 twin for nt.xq, single quantize per sublayer, fused GDP q/k/v via q8s_gemv_segs,
//    64-thread k_delta, cached getenv flags, and stream-ordered argmax/isel fixes.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "engine.hpp"
#include "engine_impl.hpp"
#include "env.hpp"
#include "kernels.hpp"
#include "model.hpp"
#include "nano_iq2_tables.cuh"
#include "nano_tensors.hpp"
#include "nano_trunk.cuh"
#include "nano_cpu_moe.hpp"

namespace fnx {
#include "nano_hc.cuh"
}  // namespace fnx

namespace fnx {
namespace {

[[noreturn]] void fail(const std::string& what) { throw std::runtime_error("nano trunk: " + what); }

void ck2(cudaError_t e, const char* what) {
    if (e != cudaSuccess) fail(std::string(what) + ": " + cudaGetErrorString(e));
}

template <typename T>
T* dalloc2(size_t n) {
    void* p = nullptr;
    ck2(cudaMalloc(&p, n * sizeof(T)), "cudaMalloc");
    own([p] { cudaFree(p); });
    return (T*) p;
}

template <typename T>
T* halloc2(size_t n, unsigned flags = cudaHostAllocPortable) {
    void* p = nullptr;
    ck2(cudaHostAlloc(&p, n * sizeof(T), flags), "cudaHostAlloc");
    own([p] { cudaFreeHost(p); });
    return (T*) p;
}

// Cached diagnostic / control flags (avoids ~800 CRT getenv calls per token).
struct NanoFlags {
    bool dbg = false;
    bool tier_stats = false;
    bool prof = false;
    bool prof2 = false;
    bool pf_prof = false;
    bool gpu_sum = true;
    int cpu_miss = 1;
    int cpu_threads = 7;
    int cpu_promo = 0;
    int cpu_promo_min = 2;
    int cpu_promo_max_miss = 0;
    int cpu_promo_batch = 1;
    int cpu_steal = 2;
    float cpu_promo_ratio = 1.0f;
    const char* dump_raw = nullptr;
    const char* dump_state = nullptr;
    int dump_state_l = 0;
    const char* dump_logits = nullptr;
    const char* dump_ids = nullptr;
    const char* dump_lat = nullptr;
    const char* dump_xs = nullptr;
    const char* dump_allu = nullptr;
    const char* dump_u = nullptr;
    const char* dump_allv = nullptr;
    const char* dump_v = nullptr;
    const char* dump_allr = nullptr;
    const char* dump_r = nullptr;
    const char* dump_head = nullptr;
};

const NanoFlags& nano_flags() {
    static const NanoFlags f = [] {
        NanoFlags x;
        x.dbg = env_flag("FNX_NANO_DBG");
        x.tier_stats = env_flag("FNX_NANO_TIER_STATS");
        const int pm = (int) env_int("FNX_NANO_PROF", 0);
        x.prof = (pm == 1);
        x.prof2 = (pm == 2);
        x.pf_prof = env_flag("FNX_NANO_PF_PROF");
        x.gpu_sum = env_int("FNX_NANO_GPU_SUM", 1) != 0 && NCARD == 2;
        x.cpu_miss = (int) env_int("FNX_NANO_CPU_MISS", NCARD == 1 ? 1 : 0);
        x.cpu_threads = (int) env_int("FNX_NANO_CPU_THREADS", 7);
        x.cpu_promo = (int) env_int("FNX_NANO_CPU_PROMO", 0);
        x.cpu_promo_min = (int) env_int("FNX_NANO_CPU_PROMO_MIN", 2);
        x.cpu_promo_max_miss = (int) env_int("FNX_NANO_CPU_PROMO_MAX", 0);
        x.cpu_promo_batch = std::max(1, std::min(NanoTrunk::MAX_PROMO_BATCH, (int) env_int("FNX_NANO_CPU_PROMO_BATCH", 1)));
        x.cpu_steal = std::max(0, std::min(TOPK, (int) env_int("FNX_NANO_CPU_STEAL", 1)));
        if (const char* pr = std::getenv("FNX_NANO_CPU_PROMO_RATIO")) {
            const float v = (float) std::atof(pr);
            if (v >= 1.0f) x.cpu_promo_ratio = v;
        }
        x.dump_raw = std::getenv("FNX_NANO_DUMPRAW");
        x.dump_state = std::getenv("FNX_NANO_DUMPSTATE");
        x.dump_state_l = std::getenv("FNX_NANO_STATE_L") ? std::atoi(std::getenv("FNX_NANO_STATE_L")) : 0;
        x.dump_logits = std::getenv("FNX_NANO_DUMPLOGITS");
        x.dump_ids = std::getenv("FNX_NANO_DUMPIDS");
        x.dump_lat = std::getenv("FNX_NANO_DUMPLAT");
        x.dump_xs = std::getenv("FNX_NANO_DUMPXS");
        x.dump_allu = std::getenv("FNX_NANO_DUMPALLU");
        x.dump_u = std::getenv("FNX_NANO_DUMPU");
        x.dump_allv = std::getenv("FNX_NANO_DUMPALLV");
        x.dump_v = std::getenv("FNX_NANO_DUMPV");
        x.dump_allr = std::getenv("FNX_NANO_DUMPALLR");
        x.dump_r = std::getenv("FNX_NANO_DUMPR");
        x.dump_head = std::getenv("FNX_NANO_DUMPHEAD");
        return x;
    }();
    return f;
}

// ------------------------------------------------------------------ small kernels

// the streams start as the token embedding on every stream
__global__ void k_expand_emb(const float* __restrict__ emb, float* __restrict__ R, int T) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * N) return;
    const float v = emb[i];
    float* r = R + (size_t) (i / N) * D + i % N;
#pragma unroll
    for (int c = 0; c < HC; ++c) r[(size_t) c * N] = v;
}

// L2 normalization of rows of 128 (GDP's q and k after the conv): y = x / max(||x||, eps)
__global__ void k_l2norm128(float* __restrict__ x, int rows, float eps) {
    __shared__ float red[32];
    const int r = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    float* xr = x + (size_t) r * HS;
    float ss = 0.f;
    for (int i = threadIdx.x; i < HS; i += blockDim.x) ss += xr[i] * xr[i];
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        ss = lane < (int) (blockDim.x / 32) ? red[lane] : 0.f;
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        if (lane == 0) red[0] = 1.f / fmaxf(sqrtf(ss), eps);
    }
    __syncthreads();
    const float s = red[0];
    for (int i = threadIdx.x; i < HS; i += blockDim.x) xr[i] *= s;
}

// GDP's per-(stage, head) decay and beta: g = softplus(alpha + dt) * a (a, dt of the global key
// head), beta sigmoided. alpha is [T][nk], beta [T][GDP_HH * nk] in [stage][head] order
__global__ void k_gdp_gb(const float* __restrict__ alpha, const float* __restrict__ beta, const float* __restrict__ a,
                         const float* __restrict__ dt, float* __restrict__ g, float* __restrict__ bsig, int T, int k0, int nk) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * nano::GDP_HH * nk) return;
    const int t = i / (nano::GDP_HH * nk), rem = i % (nano::GDP_HH * nk), hk = rem % nk;
    const int stg = rem / nk;
    const int kh = k0 + hk;
    const float al = alpha[(size_t) t * nk + hk] + dt[kh];
    const float sp = al > 20.f ? al : log1pf(expf(al));   // softplus, ggml's form
    g[i] = stg == 0 ? sp * a[kh] : 0.f;   // llama pads g with zeros past the first sub-step: decay acts once per token
    bsig[i] = 1.f / (1.f + expf(-beta[i]));
}

// the causal conv over one token stream, a thread a channel, tokens in order inside the thread:
// out = w0 x[t-3] + w1 x[t-2] + w2 x[t-1] + w3 x[t] (ggml's ssm_conv tap order), then silu.
__global__ void k_conv(float* __restrict__ qbuf, float* __restrict__ kbuf, float* __restrict__ vbuf, float* __restrict__ state,
                       const float* __restrict__ w, const int* __restrict__ map, int nq, int nk_, int nv_, int T) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    const int nloc = nq + nk_ + nv_;
    if (ch >= nloc) return;
    const float* wc = w + (size_t) map[ch] * 4;
    float h0 = state[(size_t) ch * 3], h1 = state[(size_t) ch * 3 + 1], h2 = state[(size_t) ch * 3 + 2];
    float* buf = ch < nq ? qbuf : ch < nq + nk_ ? kbuf : vbuf;
    const int off = ch < nq ? ch : ch < nq + nk_ ? ch - nq : ch - nq - nk_;
    const int stride = ch < nq ? nq : ch < nq + nk_ ? nk_ : nv_;
    for (int t = 0; t < T; ++t) {
        float& cur = buf[(size_t) t * stride + off];
        const float v = wc[0] * h0 + wc[1] * h1 + wc[2] * h2 + wc[3] * cur;
        h0 = h1, h1 = h2, h2 = cur;
        cur = v / (1.f + expf(-v));   // silu
    }
    state[(size_t) ch * 3] = h0, state[(size_t) ch * 3 + 1] = h1, state[(size_t) ch * 3 + 2] = h2;
}

// Phase 15: register-only coalesced gated delta net over packed [NGDP][nk][GDP_VHS][HS] state.
// Grid = (nk, 4) = 96 blocks, Block = 128 threads (4 warps, 4 cols/warp, 8 lanes/col).
// Each lane holds 4 float4s (16 floats = 0 bytes stack frame / local memory) with 128-byte coalesced
// float4 loads/stores and 3-step warp-shuffle reductions.
__global__ void __launch_bounds__(128) k_delta(const float* __restrict__ qbuf, const float* __restrict__ kbuf,
                                               const float* __restrict__ vbuf, const float* __restrict__ g,
                                               const float* __restrict__ bsig, float* __restrict__ S,
                                               float* __restrict__ out, int T, int nk, int nv) {
    static_assert(nano::GDP_VHS * 2 == HS, "GDP_VHS is half of HS");
    static_assert(HS == 128 && nano::GDP_VHS == 64, "k_delta assumes HS=128, GDP_VHS=64");
    const int hk = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int sub_col = lane >> 3, sub_row = lane & 7;
    const int col = blockIdx.y * 16 + warp * 4 + sub_col;
    __shared__ __align__(16) float sk[HS];
    float4* const sk4 = reinterpret_cast<float4*>(sk);
    float4* const Sp4 = reinterpret_cast<float4*>(S + ((size_t) hk * nano::GDP_VHS + col) * HS);
    float4 s0 = Sp4[sub_row];
    float4 s1 = Sp4[sub_row + 8];
    float4 s2 = Sp4[sub_row + 16];
    float4 s3 = Sp4[sub_row + 24];
    const float vscale = 1.f / sqrtf((float) HS);
    for (int t = 0; t < T; ++t) {
#pragma unroll
        for (int st = 0; st < nano::GDP_HH; ++st) {
            const float* kr = kbuf + ((size_t) t * nano::GDP_HH + st) * nk * HS + (size_t) hk * HS;
            sk[tid] = kr[tid];
            __syncthreads();
            const float4 k0 = sk4[sub_row];
            const float4 k1 = sk4[sub_row + 8];
            const float4 k2 = sk4[sub_row + 16];
            const float4 k3 = sk4[sub_row + 24];
            const float dec = (st == 0) ? expf(g[((size_t) t * nano::GDP_HH + st) * nk + hk]) : 1.f;
            const float beta = bsig[((size_t) t * nano::GDP_HH + st) * nk + hk];
            float kv = fmaf(s0.x, k0.x, fmaf(s0.y, k0.y, fmaf(s0.z, k0.z, s0.w * k0.w)));
            kv = fmaf(s1.x, k1.x, fmaf(s1.y, k1.y, fmaf(s1.z, k1.z, fmaf(s1.w, k1.w, kv))));
            kv = fmaf(s2.x, k2.x, fmaf(s2.y, k2.y, fmaf(s2.z, k2.z, fmaf(s2.w, k2.w, kv))));
            kv = fmaf(s3.x, k3.x, fmaf(s3.y, k3.y, fmaf(s3.z, k3.z, fmaf(s3.w, k3.w, kv))));
            kv += __shfl_xor_sync(0xffffffffu, kv, 4);
            kv += __shfl_xor_sync(0xffffffffu, kv, 2);
            kv += __shfl_xor_sync(0xffffffffu, kv, 1);
            const float vv = vbuf[((size_t) t * nano::GDP_HH + st) * nv * nano::GDP_VHS + (size_t) hk * nano::GDP_VHS + col];
            const float delta = (vv - dec * kv) * beta;
            s0.x = fmaf(k0.x, delta, dec * s0.x); s0.y = fmaf(k0.y, delta, dec * s0.y);
            s0.z = fmaf(k0.z, delta, dec * s0.z); s0.w = fmaf(k0.w, delta, dec * s0.w);
            s1.x = fmaf(k1.x, delta, dec * s1.x); s1.y = fmaf(k1.y, delta, dec * s1.y);
            s1.z = fmaf(k1.z, delta, dec * s1.z); s1.w = fmaf(k1.w, delta, dec * s1.w);
            s2.x = fmaf(k2.x, delta, dec * s2.x); s2.y = fmaf(k2.y, delta, dec * s2.y);
            s2.z = fmaf(k2.z, delta, dec * s2.z); s2.w = fmaf(k2.w, delta, dec * s2.w);
            s3.x = fmaf(k3.x, delta, dec * s3.x); s3.y = fmaf(k3.y, delta, dec * s3.y);
            s3.z = fmaf(k3.z, delta, dec * s3.z); s3.w = fmaf(k3.w, delta, dec * s3.w);
            __syncthreads();
        }
        const float* qr = qbuf + (size_t) t * nk * HS + (size_t) hk * HS;
        sk[tid] = qr[tid];
        __syncthreads();
        const float4 q0 = sk4[sub_row];
        const float4 q1 = sk4[sub_row + 8];
        const float4 q2 = sk4[sub_row + 16];
        const float4 q3 = sk4[sub_row + 24];
        float o = fmaf(s0.x, q0.x, fmaf(s0.y, q0.y, fmaf(s0.z, q0.z, s0.w * q0.w)));
        o = fmaf(s1.x, q1.x, fmaf(s1.y, q1.y, fmaf(s1.z, q1.z, fmaf(s1.w, q1.w, o))));
        o = fmaf(s2.x, q2.x, fmaf(s2.y, q2.y, fmaf(s2.z, q2.z, fmaf(s2.w, q2.w, o))));
        o = fmaf(s3.x, q3.x, fmaf(s3.y, q3.y, fmaf(s3.z, q3.z, fmaf(s3.w, q3.w, o))));
        o += __shfl_xor_sync(0xffffffffu, o, 4);
        o += __shfl_xor_sync(0xffffffffu, o, 2);
        o += __shfl_xor_sync(0xffffffffu, o, 1);
        if (sub_row == 0) {
            float* orow = out + ((size_t) t * nk + hk) * HS;
            orow[col] = o * vscale;
            orow[col + nano::GDP_VHS] = 0.f;
        }
        if (t + 1 < T) __syncthreads();
    }
    Sp4[sub_row] = s0;
    Sp4[sub_row + 8] = s1;
    Sp4[sub_row + 16] = s2;
    Sp4[sub_row + 24] = s3;
}

// GDP's output: the first GDP_VHS columns a head, gated by silu(attn_gate), RMSNormed over the
// head's GDP_VHS with ssm_norm (llama: mul by silu(z), rms_norm, mul by the norm weight)
__global__ void k_gdp_gate(const float* __restrict__ raw, const float* __restrict__ gate, const float* __restrict__ norm,
                           float* __restrict__ inner, int T, int k0, int nk, float eps) {
    __shared__ float red[32];
    __shared__ float vals[nano::GDP_VHS];
    const int t = blockIdx.x / nk, hk = blockIdx.x % nk, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const float* r = raw + ((size_t) t * nk + hk) * HS;
    const float* gt = gate + ((size_t) t * nk + hk) * nano::GDP_VHS;
    float* o = inner + ((size_t) t * nk + hk) * nano::GDP_VHS;
    float ss = 0.f;
    for (int j = threadIdx.x; j < nano::GDP_VHS; j += blockDim.x) {
        const float gv = gt[j];
        const float v = r[j] * (gv / (1.f + expf(-gv)));
        vals[j] = v;
        ss += v * v;
    }
    for (int o2 = 16; o2 > 0; o2 >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o2);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        ss = lane < (int) (blockDim.x / 32) ? red[lane] : 0.f;
        for (int o2 = 16; o2 > 0; o2 >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o2);
        if (lane == 0) red[0] = rsqrtf(ss / (float) nano::GDP_VHS + eps);
    }
    __syncthreads();
    const float rs = red[0];
    const int kh = k0 + hk;
    for (int j = threadIdx.x; j < nano::GDP_VHS; j += blockDim.x) o[j] = vals[j] * rs * norm[(size_t) kh * nano::GDP_VHS + j];
}

// LayerNorm with weight and bias (the DSA indexer's two norms), a block a row
__global__ void k_layernorm(float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b, int n, float eps, int T) {
    __shared__ float red[32];
    const int t = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    float* xr = x + (size_t) t * n;
    float mean = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) mean += xr[i];
    for (int o = 16; o > 0; o >>= 1) mean += __shfl_xor_sync(0xffffffffu, mean, o);
    if (lane == 0) red[warp] = mean;
    __syncthreads();
    if (warp == 0) {
        mean = lane < (int) (blockDim.x / 32) ? red[lane] : 0.f;
        for (int o = 16; o > 0; o >>= 1) mean += __shfl_xor_sync(0xffffffffu, mean, o);
        if (lane == 0) red[0] = mean / (float) n;
    }
    __syncthreads();
    mean = red[0];
    float var = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float d = xr[i] - mean;
        var += d * d;
    }
    for (int o = 16; o > 0; o >>= 1) var += __shfl_xor_sync(0xffffffffu, var, o);
    if (lane == 0) red[warp] = var;
    __syncthreads();
    if (warp == 0) {
        var = lane < (int) (blockDim.x / 32) ? red[lane] : 0.f;
        for (int o = 16; o > 0; o >>= 1) var += __shfl_xor_sync(0xffffffffu, var, o);
        if (lane == 0) red[0] = rsqrtf(var / (float) n + eps);
    }
    __syncthreads();
    const float rs = red[0];
    for (int i = threadIdx.x; i < n; i += blockDim.x) xr[i] = (xr[i] - mean) * rs * w[i] + b[i];
}

// Phase 15: fused T=1 GDP pre-delta kernel: k_gdp_gb + k_conv + k_l2norm128(q) + k_l2norm128(k)
// in ONE 132-block x 128-thread launch (132*128 = 16,896 conv channels, zero wasted threads).
__global__ void __launch_bounds__(128) k_gdp_pre_fused(
    const float* __restrict__ alpha, const float* __restrict__ beta, const float* __restrict__ a,
    const float* __restrict__ dt, float* __restrict__ gbuf, float* __restrict__ bsig,
    float* __restrict__ qbuf, float* __restrict__ kbuf, float* __restrict__ vbuf,
    float* __restrict__ state, const float* __restrict__ conv_w, const int* __restrict__ conv_map,
    int k0, int nk, int nv) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;   // 0..127
    if (bid == 0 && tid < nano::GDP_HH * nk) {
        const int hk = tid % nk, stg = tid / nk;
        const int kh = k0 + hk;
        const float al = alpha[hk] + dt[kh];
        const float sp = al > 20.f ? al : log1pf(expf(al));
        gbuf[tid] = (stg == 0) ? sp * a[kh] : 0.f;
        bsig[tid] = 1.f / (1.f + expf(-beta[tid]));
    }
    const int nq = nk * HS;
    const int nk_ = nano::GDP_HH * nk * HS;
    const int ch = bid * 128 + tid;
    const int nloc = nq + nk_ + nano::GDP_HH * nv * nano::GDP_VHS;
    if (ch >= nloc) return;
    const float* wc = conv_w + (size_t) conv_map[ch] * 4;
    float* cs = state + (size_t) ch * 3;
    const float h0 = cs[0], h1 = cs[1], h2 = cs[2];
    float* buf_ptr = (ch < nq) ? (qbuf + ch) : (ch < nq + nk_) ? (kbuf + (ch - nq)) : (vbuf + (ch - nq - nk_));
    const float cur = *buf_ptr;
    const float cv = wc[0] * h0 + wc[1] * h1 + wc[2] * h2 + wc[3] * cur;
    cs[0] = h1; cs[1] = h2; cs[2] = cur;
    const float sv = cv / (1.f + expf(-cv));
    if (ch < nq + nk_) {
        // q or k head: block = 128 threads = exact 1 head -> in-register L2 norm
        __shared__ float red[4];
        const int warp = tid >> 5, lane = tid & 31;
        float ss = sv * sv;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        if (lane == 0) red[warp] = ss;
        __syncthreads();
        if (warp == 0) {
            ss = lane < 4 ? red[lane] : 0.f;
            ss += __shfl_xor_sync(0xffffffffu, ss, 2);
            ss += __shfl_xor_sync(0xffffffffu, ss, 1);
            if (lane == 0) red[0] = 1.f / fmaxf(sqrtf(ss), 1e-6f);
        }
        __syncthreads();
        *buf_ptr = sv * red[0];
    } else {
        *buf_ptr = sv;
    }
}

// Phase 15: fused T=1 GDP gate + RMSNorm + Q8_1 split-twin quantize (eliminates quantize_q8_1 launch & inner reload).
__global__ void __launch_bounds__(64) k_gdp_gate_q8(
    const float* __restrict__ raw, const float* __restrict__ gate, const float* __restrict__ norm,
    int8_t* __restrict__ tq, float* __restrict__ td, int k0, int nk, float eps) {
    __shared__ float red[2];
    const int hk = blockIdx.x;
    const int j = threadIdx.x;       // 0..63 = 2 warps = 2 exact 32-element Q8 blocks
    const int warp = j >> 5, lane = j & 31;
    const float* r = raw + (size_t) hk * HS;
    const float* gt = gate + (size_t) hk * nano::GDP_VHS;
    const float gv = gt[j];
    const float v = r[j] * (gv / (1.f + expf(-gv)));
    float ss = v * v;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    const float rs = rsqrtf((red[0] + red[1]) / (float) nano::GDP_VHS + eps);
    const float o = v * rs * norm[(size_t) (k0 + hk) * nano::GDP_VHS + j];
    // Warp-level Q8_1 split-twin quantization (exact match to k_quantize)
    float amax = fabsf(o);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    const float d = amax / 127.0f;
    const int8_t qv = amax == 0.0f ? 0 : (int8_t) roundf(o / d);
    const int blk = hk * 2 + warp;
    tq[blk * 32 + lane] = qv;
    if (lane == 0) td[blk] = __half2float(__float2half(d));
}

// Phase 15: vectorized 768-thread (1 float4/thread) T=1 HC read + Q8_1 split-twin quantize.
// Zero shared xs[3072] buffer; 8 threads per 32-element Q8 block -> 3 warp shuffles for amax!
__device__ __forceinline__ void hc_read_q8_block(
    const float* __restrict__ R, const float* __restrict__ read_w, const float* __restrict__ norm,
    float eps, float* __restrict__ out_f, int8_t* __restrict__ tq, float* __restrict__ td) {
    __shared__ float red[24];
    const int tid = threadIdx.x;     // 0..767 (24 warps, 1 float4 per thread -> 3072 floats)
    const int warp = tid >> 5, lane = tid & 31;
    const float4* R4 = reinterpret_cast<const float4*>(R);
    constexpr int N4 = N / 4;        // 768
    const float r0w = read_w[0], r1w = read_w[1], r2w = read_w[2];
    const float4 a0 = R4[tid];
    const float4 a1 = R4[N4 + tid];
    const float4 a2 = R4[2 * N4 + tid];
    float4 v;
    v.x = fmaf(r2w, a2.x, fmaf(r1w, a1.x, r0w * a0.x));
    v.y = fmaf(r2w, a2.y, fmaf(r1w, a1.y, r0w * a0.y));
    v.z = fmaf(r2w, a2.z, fmaf(r1w, a1.z, r0w * a0.z));
    v.w = fmaf(r2w, a2.w, fmaf(r1w, a1.w, r0w * a0.w));
    float ss = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        ss = lane < 24 ? red[lane] : 0.f;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        if (lane == 0) red[0] = rsqrtf(ss / (float) N + eps);
    }
    __syncthreads();
    const float rs = red[0];
    const float4 nw = reinterpret_cast<const float4*>(norm)[tid];
    float4 mv;
    mv.x = v.x * rs * nw.x; mv.y = v.y * rs * nw.y; mv.z = v.z * rs * nw.z; mv.w = v.w * rs * nw.w;
    if (out_f) reinterpret_cast<float4*>(out_f)[tid] = mv;
    if (tq) {
        // 8 threads per 32-element block (lane&7 = 0..7 -> 4 Q8 blocks per warp)
        float amax = fmaxf(fmaxf(fabsf(mv.x), fabsf(mv.y)), fmaxf(fabsf(mv.z), fabsf(mv.w)));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        const float d = amax / 127.0f;
        char4 q4;
        if (amax == 0.0f) {
            q4 = make_char4(0, 0, 0, 0);
        } else {
            const float inv = 1.0f / d;
            q4 = make_char4((int8_t) roundf(mv.x * inv), (int8_t) roundf(mv.y * inv),
                            (int8_t) roundf(mv.z * inv), (int8_t) roundf(mv.w * inv));
        }
        reinterpret_cast<char4*>(tq)[tid] = q4;
        if ((lane & 7) == 0) td[tid >> 3] = __half2float(__float2half(d));
    }
}

__global__ void __launch_bounds__(768) k_hc_read_q8(
    const float* __restrict__ R, const float* __restrict__ read_w, const float* __restrict__ norm,
    float eps, float* __restrict__ out_f, int8_t* __restrict__ tq, float* __restrict__ td) {
    hc_read_q8_block(R, read_w, norm, eps, out_f, tq, td);
}

// Fused MoE + Attention HC read + dual Q8_1 quantize in 1 launch (grid=2, block=768)
__global__ void __launch_bounds__(768) k_hc_moe_attn_read_q8(
    const float* __restrict__ R,
    const float* __restrict__ moe_r, const float* __restrict__ moe_n, float* __restrict__ xs, int8_t* __restrict__ xs_tq, float* __restrict__ xs_td,
    const float* __restrict__ attn_r, const float* __restrict__ attn_n, float* __restrict__ x, int8_t* __restrict__ x_tq, float* __restrict__ x_td,
    float eps) {
    if (blockIdx.x == 0) hc_read_q8_block(R, moe_r, moe_n, eps, xs, xs_tq, xs_td);
    else hc_read_q8_block(R, attn_r, attn_n, eps, x, x_tq, x_td);
}

// Fused HC write + next HC read + Q8_1 quantize (eliminates 32 hc_ffn_read + 32 quantize launches & R/x round-trips)
__global__ void __launch_bounds__(768) k_hc_write_read_q8(
    float* __restrict__ R, const uint16_t* __restrict__ mix, const float* __restrict__ write_w,
    const float* __restrict__ u, const float* __restrict__ read_w, const float* __restrict__ norm,
    float eps, float* __restrict__ out_f, int8_t* __restrict__ tq, float* __restrict__ td) {
    __shared__ float red[24];
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    float4* R4 = reinterpret_cast<float4*>(R);
    constexpr int N4 = N / 4;
    const float4 r0 = R4[tid], r1 = R4[N4 + tid], r2 = R4[2 * N4 + tid];
    const float4 ut = reinterpret_cast<const float4*>(u)[tid];
    float m[9];
#pragma unroll
    for (int k = 0; k < 9; ++k) m[k] = __half2float(__ushort_as_half(mix[k]));
    const float w0 = write_w[0], w1 = write_w[1], w2 = write_w[2];
    auto mix4 = [](float c0, float c1, float c2, float cw, float4 a0, float4 a1, float4 a2, float4 uu) -> float4 {
        float4 o;
        o.x = fmaf(c2, a2.x, fmaf(c1, a1.x, fmaf(c0, a0.x, cw * uu.x)));
        o.y = fmaf(c2, a2.y, fmaf(c1, a1.y, fmaf(c0, a0.y, cw * uu.y)));
        o.z = fmaf(c2, a2.z, fmaf(c1, a1.z, fmaf(c0, a0.z, cw * uu.z)));
        o.w = fmaf(c2, a2.w, fmaf(c1, a1.w, fmaf(c0, a0.w, cw * uu.w)));
        return o;
    };
    const float4 n0 = mix4(m[0], m[1], m[2], w0, r0, r1, r2, ut);
    const float4 n1 = mix4(m[3], m[4], m[5], w1, r0, r1, r2, ut);
    const float4 n2 = mix4(m[6], m[7], m[8], w2, r0, r1, r2, ut);
    R4[tid] = n0; R4[N4 + tid] = n1; R4[2 * N4 + tid] = n2;
    const float rw0 = read_w[0], rw1 = read_w[1], rw2 = read_w[2];
    float4 v;
    v.x = fmaf(rw2, n2.x, fmaf(rw1, n1.x, rw0 * n0.x));
    v.y = fmaf(rw2, n2.y, fmaf(rw1, n1.y, rw0 * n0.y));
    v.z = fmaf(rw2, n2.z, fmaf(rw1, n1.z, rw0 * n0.z));
    v.w = fmaf(rw2, n2.w, fmaf(rw1, n1.w, rw0 * n0.w));
    float ss = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        ss = lane < 24 ? red[lane] : 0.f;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        if (lane == 0) red[0] = rsqrtf(ss / (float) N + eps);
    }
    __syncthreads();
    const float rs = red[0];
    const float4 nw = reinterpret_cast<const float4*>(norm)[tid];
    float4 mv;
    mv.x = v.x * rs * nw.x; mv.y = v.y * rs * nw.y; mv.z = v.z * rs * nw.z; mv.w = v.w * rs * nw.w;
    if (out_f) reinterpret_cast<float4*>(out_f)[tid] = mv;
    float amax = fmaxf(fmaxf(fabsf(mv.x), fabsf(mv.y)), fmaxf(fabsf(mv.z), fabsf(mv.w)));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    const float d = amax / 127.0f;
    char4 q4;
    if (amax == 0.0f) {
        q4 = make_char4(0, 0, 0, 0);
    } else {
        const float inv = 1.0f / d;
        q4 = make_char4((int8_t) roundf(mv.x * inv), (int8_t) roundf(mv.y * inv),
                        (int8_t) roundf(mv.z * inv), (int8_t) roundf(mv.w * inv));
    }
    reinterpret_cast<char4*>(tq)[tid] = q4;
    if ((lane & 7) == 0) td[tid >> 3] = __half2float(__float2half(d));
}

// Vectorized float4 T=1 HC write spread across 24 SMs (24 blocks x 32 threads = 768 float4 = 3072 floats),
// optionally fusing u = a + b to eliminate k_add on MoE layers.
__global__ void __launch_bounds__(32) k_hc_write_f4(
    float* __restrict__ R, const uint16_t* __restrict__ mix, const float* __restrict__ write_w,
    const float* __restrict__ a, const float* __restrict__ b) {
    const int tid = blockIdx.x * 32 + threadIdx.x;   // 0..767
    float4* R4 = reinterpret_cast<float4*>(R);
    constexpr int N4 = N / 4;
    const float4 r0 = R4[tid], r1 = R4[N4 + tid], r2 = R4[2 * N4 + tid];
    float4 ut = reinterpret_cast<const float4*>(a)[tid];
    if (b) {
        const float4 bt = reinterpret_cast<const float4*>(b)[tid];
        ut.x += bt.x; ut.y += bt.y; ut.z += bt.z; ut.w += bt.w;
    }
    float m[9];
#pragma unroll
    for (int k = 0; k < 9; ++k) m[k] = __half2float(__ushort_as_half(mix[k]));
    const float w0 = write_w[0], w1 = write_w[1], w2 = write_w[2];
    auto mix4 = [](float c0, float c1, float c2, float cw, float4 a0, float4 a1, float4 a2, float4 uu) -> float4 {
        float4 o;
        o.x = fmaf(c2, a2.x, fmaf(c1, a1.x, fmaf(c0, a0.x, cw * uu.x)));
        o.y = fmaf(c2, a2.y, fmaf(c1, a1.y, fmaf(c0, a0.y, cw * uu.y)));
        o.z = fmaf(c2, a2.z, fmaf(c1, a1.z, fmaf(c0, a0.z, cw * uu.z)));
        o.w = fmaf(c2, a2.w, fmaf(c1, a1.w, fmaf(c0, a0.w, cw * uu.w)));
        return o;
    };
    R4[tid] = mix4(m[0], m[1], m[2], w0, r0, r1, r2, ut);
    R4[N4 + tid] = mix4(m[3], m[4], m[5], w1, r0, r1, r2, ut);
    R4[2 * N4 + tid] = mix4(m[6], m[7], m[8], w2, r0, r1, r2, ut);
}

// Phase 15: fused T=1 squared-ReLU tanh clamp + Q8_1 split-twin quantize (1 warp per 32-element block)
__global__ void __launch_bounds__(256) k_relu_clamp_sqr_q8(
    const float* __restrict__ x, int8_t* __restrict__ tq, float* __restrict__ td, int n) {
    const int blk = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (blk * 32 >= n) return;
    const float u = x[(size_t) blk * 32 + lane];
    const float c = 16.f * tanhf(u * 0.0625f);
    const float r = c > 0.f ? c : 0.f;
    const float v = r * r;
    float amax = v;   // v >= 0
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    const float d = amax / 127.0f;
    tq[(size_t) blk * 32 + lane] = amax == 0.0f ? 0 : (int8_t) roundf(v / d);
    if (lane == 0) td[blk] = __half2float(__float2half(d));
}

// Phase 15: fused T=1 RMSNorm + Q8_1 split-twin quantize for LATENT=768 (1 block x 768 threads = 24 warps = 24 Q8 blocks)
__global__ void __launch_bounds__(768) k_rmsnorm_lat_q8(
    const float* __restrict__ x, const float* __restrict__ w, float eps,
    int8_t* __restrict__ tq, float* __restrict__ td) {
    __shared__ float red[24];
    const int tid = threadIdx.x;   // 0..767
    const int warp = tid >> 5, lane = tid & 31;
    const float xi = x[tid];
    float ss = xi * xi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        ss = lane < 24 ? red[lane] : 0.f;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        if (lane == 0) red[0] = rsqrtf(ss / (float) nano::LATENT + eps);
    }
    __syncthreads();
    const float v = xi * red[0] * w[tid];
    float amax = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    const float d = amax / 127.0f;
    tq[tid] = amax == 0.0f ? 0 : (int8_t) roundf(v / d);
    if (lane == 0) td[warp] = __half2float(__float2half(d));
}

// Phase 15 Wave 4B: FP16 router GEMV (halves HBM2 bandwidth 176 -> 88 MB/tok & frees 84 MiB VRAM).
// T==1: 512 blocks x 64 threads (1 row/block, 2 warps/row = 9.14 waves on 56 SMs), streamed uint4.
__global__ void __launch_bounds__(64) k_gemv_f16_router_t1(
    const uint16_t* __restrict__ W, const float* __restrict__ x, float* __restrict__ y) {
    __shared__ float red[2];
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int row = blockIdx.x;
    if (row >= NEXP) return;
    const uint4* w4 = reinterpret_cast<const uint4*>(W + (size_t) row * N);
    const float4* x4 = reinterpret_cast<const float4*>(x);
    constexpr int NW4 = N / 8;   // 3072 / 8 = 384 uint4s
    float acc = 0.f;
#pragma unroll 2
    for (int j = warp * 32 + lane; j < NW4; j += 64) {
        const uint4 w = __ldg(w4 + j);
        const float4 xa = x4[2 * j];
        const float4 xb = x4[2 * j + 1];
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&w.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&w.y));
        const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&w.z));
        const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&w.w));
        acc = fmaf(f0.x, xa.x, fmaf(f0.y, xa.y, fmaf(f1.x, xa.z, fmaf(f1.y, xa.w, acc))));
        acc = fmaf(f2.x, xb.x, fmaf(f2.y, xb.y, fmaf(f3.x, xb.z, fmaf(f3.y, xb.w, acc))));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) red[warp] = acc;
    __syncthreads();
    if (tid == 0) y[row] = red[0] + red[1];
}

// Multi-token T >= 1 FP16 router GEMV (prefill path): 1 warp per row, grid = (ceil(NEXP/8), T).
__global__ void __launch_bounds__(256) k_gemv_f16_router_multi(
    const uint16_t* __restrict__ W, const float* __restrict__ x, float* __restrict__ y, int T) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;
    const int t = blockIdx.y;
    if (row >= NEXP || t >= T) return;
    const uint4* w4 = reinterpret_cast<const uint4*>(W + (size_t) row * N);
    const float4* x4 = reinterpret_cast<const float4*>(x + (size_t) t * N);
    constexpr int NW4 = N / 8;
    float acc = 0.f;
    for (int j = lane; j < NW4; j += 32) {
        const uint4 w = __ldg(w4 + j);
        const float4 xa = x4[2 * j];
        const float4 xb = x4[2 * j + 1];
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&w.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&w.y));
        const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&w.z));
        const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&w.w));
        acc = fmaf(f0.x, xa.x, fmaf(f0.y, xa.y, fmaf(f1.x, xa.z, fmaf(f1.y, xa.w, acc))));
        acc = fmaf(f2.x, xb.x, fmaf(f2.y, xb.y, fmaf(f3.x, xb.z, fmaf(f3.y, xb.w, acc))));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) y[(size_t) t * NEXP + row] = acc;
}

// Phase 15 Wave 4A: 2-stage, 1-__syncthreads() T=1 top-10 router (8 warps x 64 experts -> 80 candidates -> warp 0 top-10).
// Exact bit-identical arithmetic and tie-breaking vs k_nano_route, direct mapped-host write without __threadfence_system().
__global__ void __launch_bounds__(256) k_nano_route_t1(
    const float* __restrict__ logits, const float* __restrict__ bias,
    int* __restrict__ ids, float* __restrict__ wts,
    int* __restrict__ pin_ids, float* __restrict__ pin_wts) {
    static_assert(NEXP == 512, "k_nano_route_t1 assumes NEXP == 512");
    __shared__ float cs[80];
    __shared__ float cp[80];
    __shared__ int ci[80];
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int e0 = warp * 64 + lane;
    const int e1 = e0 + 32;
    const float p0 = 1.f / (1.f + expf(-logits[e0]));
    const float p1 = 1.f / (1.f + expf(-logits[e1]));
    float s0 = p0 + bias[e0];
    float s1 = p1 + bias[e1];
    // Stage 1: each warp extracts its local top-10 (0 __syncthreads!)
    for (int k = 0; k < TOPK; ++k) {
        float v = s0;
        int idx = e0;
        float pv = p0;
        if (s1 > v) { v = s1; idx = e1; pv = p1; }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, v, o);
            const int oi = __shfl_xor_sync(0xffffffffu, idx, o);
            const float op = __shfl_xor_sync(0xffffffffu, pv, o);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; pv = op; }
        }
        if (lane == 0) {
            cs[warp * TOPK + k] = v;
            cp[warp * TOPK + k] = pv;
            ci[warp * TOPK + k] = idx;
        }
        if (idx == e0) s0 = -INFINITY;
        else if (idx == e1) s1 = -INFINITY;
    }
    __syncthreads();
    // Stage 2: warp 0 merges 80 candidates (3 per lane) in 10 warp-shuffle rounds (0 __syncthreads!)
    if (warp == 0) {
        const int a0 = lane, a1 = lane + 32, a2 = lane + 64;
        float v0 = cs[a0], v1 = cs[a1], v2 = (a2 < 80) ? cs[a2] : -INFINITY;
        int i0 = ci[a0], i1 = ci[a1], i2 = (a2 < 80) ? ci[a2] : NEXP;
        float q0 = cp[a0], q1 = cp[a1], q2 = (a2 < 80) ? cp[a2] : 0.f;
        int my_id = 0;
        float my_p = 0.f;
        for (int k = 0; k < TOPK; ++k) {
            float v = v0; int idx = i0; float pv = q0;
            if (v1 > v || (v1 == v && i1 < idx)) { v = v1; idx = i1; pv = q1; }
            if (v2 > v || (v2 == v && i2 < idx)) { v = v2; idx = i2; pv = q2; }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, v, o);
                const int oi = __shfl_xor_sync(0xffffffffu, idx, o);
                const float op = __shfl_xor_sync(0xffffffffu, pv, o);
                if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; pv = op; }
            }
            if (lane == k) { my_id = idx; my_p = pv; }
            if (idx == i0) v0 = -INFINITY;
            else if (idx == i1) v1 = -INFINITY;
            else if (idx == i2) v2 = -INFINITY;
        }
        float sum = (lane < TOPK) ? my_p : 0.f;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        const float inv = 3.16f / fmaxf(sum, 6.103515625e-5f);
        if (lane < TOPK) {
            const float wv = my_p * inv;
            ids[lane] = my_id;
            wts[lane] = wv;
            if (pin_ids) {
                pin_ids[lane] = my_id;
                pin_wts[lane] = wv;
            }
        }
    }
}

// Phase 15 Wave 4A: dedicated T==1 split-Q8S GEMV kernels for Nano:
// - Up to 6 segments fused in one launch (GDP: q+k+v+gate+alpha+beta; DSA: q+k+v+idx_k)
// - Optional zero-block skip (td[b] == 0) for ReLU^2 inputs (sh_down, ffn_down)
// - Optional mapped-host mirror output (latent_down -> nt.lat + nt.pin_lat simultaneously!)
// - Dedicated 16-lane warp kernel for cols == 768 (latent_up: 0 wasted lanes!)
__device__ __forceinline__ int nano_dp4a(int a, int b, int c) {
#if __CUDA_ARCH__ >= 610
    return __dp4a(a, b, c);
#else
    const int8_t* a8 = reinterpret_cast<const int8_t*>(&a);
    const int8_t* b8 = reinterpret_cast<const int8_t*>(&b);
    return c + a8[0] * b8[0] + a8[1] * b8[1] + a8[2] * b8[2] + a8[3] * b8[3];
#endif
}

struct NanoQ8Segs6 {
    const int8_t* q[6];
    const uint16_t* d[6];
    float* out[6];
    int end[6];
};

__device__ __forceinline__ int seg6_of(const NanoQ8Segs6& g, int row) {
    return row < g.end[0] ? 0 : row < g.end[1] ? 1 : row < g.end[2] ? 2 : row < g.end[3] ? 3 : row < g.end[4] ? 4 : 5;
}
template <typename F>
__device__ __forceinline__ F seg6_pick(int s, F a0, F a1, F a2, F a3, F a4, F a5) {
    return s == 0 ? a0 : s == 1 ? a1 : s == 2 ? a2 : s == 3 ? a3 : s == 4 ? a4 : a5;
}

template <int R, int THR = 128>
__global__ void __launch_bounds__(THR) k_q8s_segs6_t1(
    const NanoQ8Segs6 g, int rows, int cols, const int8_t* __restrict__ tq, const float* __restrict__ td) {
    // All GDP (3072,6144,6144,3072,24,48) and DSA (4096,128,128,64,32) segment sizes are multiples of 8 >= R:
    // every warp lies strictly inside ONE segment, saving 14 pointer registers -> full SM occupancy!
    constexpr int ROWS_BLK = (THR / 32) * R;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = blockIdx.x * ROWS_BLK + warp * R;
    if (row0 >= rows) return;
    const int nb = cols >> 5;
    const int s = seg6_of(g, row0);
    const int base = seg6_pick(s, 0, g.end[0], g.end[1], g.end[2], g.end[3], g.end[4]);
    const int lr0 = row0 - base;
    const int8_t* const q_base = seg6_pick(s, g.q[0], g.q[1], g.q[2], g.q[3], g.q[4], g.q[5]) + (size_t) lr0 * cols;
    const uint16_t* const d_base = seg6_pick(s, g.d[0], g.d[1], g.d[2], g.d[3], g.d[4], g.d[5]) + (size_t) lr0 * nb;
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.f;
#pragma unroll 2
    for (int c = lane * 16; c < cols; c += 512) {
        const int b = c >> 5;
        const int4 a = *reinterpret_cast<const int4*>(tq + c);
        const float da = td[b];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int4 w = __ldg(reinterpret_cast<const int4*>(q_base + (size_t) r * cols + c));
            const float dw = __half2float(__ushort_as_half(__ldg(d_base + (size_t) r * nb + b)));
            int p = nano_dp4a(w.x, a.x, 0);
            p = nano_dp4a(w.y, a.y, p);
            p = nano_dp4a(w.z, a.z, p);
            p = nano_dp4a(w.w, a.w, p);
            acc[r] = fmaf(dw * da, (float) p, acc[r]);
        }
    }
    float* const out_base = seg6_pick(s, g.out[0], g.out[1], g.out[2], g.out[3], g.out[4], g.out[5]) + lr0;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float v = acc[r];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) out_base[r] = v;
    }
}

template <int R, bool SKIP_ZERO, int THR = 128>
__global__ void __launch_bounds__(THR) k_q8s_single_t1(
    const int8_t* __restrict__ wq, const uint16_t* __restrict__ wd, int rows, int cols,
    const int8_t* __restrict__ tq, const float* __restrict__ td,
    float* __restrict__ out, float* __restrict__ mirror_out) {
    constexpr int ROWS_BLK = (THR / 32) * R;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = blockIdx.x * ROWS_BLK + warp * R;
    if (row0 >= rows) return;
    const int nb = cols >> 5;
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.f;
#pragma unroll 2
    for (int c = lane * 16; c < cols; c += 512) {
        const int b = c >> 5;
        const float da = td[b];
        if constexpr (SKIP_ZERO) {
            if (da == 0.f) continue;
        }
        const int4 a = *reinterpret_cast<const int4*>(tq + c);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = row0 + r;
            if (row >= rows) break;
            const int4 w = __ldg(reinterpret_cast<const int4*>(wq + (size_t) row * cols + c));
            const float dw = __half2float(__ushort_as_half(__ldg(wd + (size_t) row * nb + b)));
            int s = nano_dp4a(w.x, a.x, 0);
            s = nano_dp4a(w.y, a.y, s);
            s = nano_dp4a(w.z, a.z, s);
            s = nano_dp4a(w.w, a.w, s);
            acc[r] = fmaf(dw * da, (float) s, acc[r]);
        }
    }
    float val[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float v = acc[r];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        val[r] = v;
        if (lane == 0 && row0 + r < rows) out[row0 + r] = v;
    }
    if (lane == 0 && mirror_out) {
        if constexpr (R == 2) {
            if (row0 + 1 < rows) *reinterpret_cast<float2*>(mirror_out + row0) = make_float2(val[0], val[1]);
            else if (row0 < rows) mirror_out[row0] = val[0];
        } else {
#pragma unroll
            for (int r = 0; r < R; ++r)
                if (row0 + r < rows) mirror_out[row0 + r] = val[r];
        }
    }
}

// 16-lane half-warp Q8S GEMV for cols == 768 (latent_up): 3 full iterations of 16 lanes = 100% lane utilization!
template <int R, int THR = 128>
__global__ void __launch_bounds__(THR) k_q8s_cols768_t1(
    const int8_t* __restrict__ wq, const uint16_t* __restrict__ wd, int rows,
    const int8_t* __restrict__ tq, const float* __restrict__ td, float* __restrict__ out) {
    constexpr int COLS = 768, NB = 24;
    constexpr int HW_PER_BLK = THR / 16;
    const int hw = threadIdx.x >> 4, sl = threadIdx.x & 15;
    const int row0 = blockIdx.x * (HW_PER_BLK * R) + hw * R;
    if (row0 >= rows) return;
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.f;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int c = k * 256 + sl * 16;
        const int b = c >> 5;
        const int4 a = *reinterpret_cast<const int4*>(tq + c);
        const float da = td[b];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = row0 + r;
            if (row >= rows) break;
            const int4 w = __ldg(reinterpret_cast<const int4*>(wq + (size_t) row * COLS + c));
            const float dw = __half2float(__ushort_as_half(__ldg(wd + (size_t) row * NB + b)));
            int s = nano_dp4a(w.x, a.x, 0);
            s = nano_dp4a(w.y, a.y, s);
            s = nano_dp4a(w.z, a.z, s);
            s = nano_dp4a(w.w, a.w, s);
            acc[r] = fmaf(dw * da, (float) s, acc[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float v = acc[r];
        v += __shfl_xor_sync(0xffffffffu, v, 8);
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        if (sl == 0 && row0 + r < rows) out[row0 + r] = v;
    }
}

// Phase 15 Wave 6B: fused T=1 Q8S up-projection + relu(16*tanh(u/16))^2 + Q8_1 split-twin quantize!
// 256 threads = 8 warps x 4 rows = 32 consecutive rows/block = EXACTLY 1 Q8_1 block.
// Eliminates nt.sh_act/nt.ffnbuf DRAM write+read and 32 k_relu_clamp_sqr_q8 launches/tok!
template <int R = 4>
__global__ void __launch_bounds__(256) k_q8s_up_relu_q8_t1(
    const int8_t* __restrict__ wq, const uint16_t* __restrict__ wd, int rows, int cols,
    const int8_t* __restrict__ in_tq, const float* __restrict__ in_td,
    int8_t* __restrict__ out_tq, float* __restrict__ out_td) {
    static_assert(R == 4, "8 warps x 4 rows = 32 rows = 1 Q8 block");
    __shared__ float su[32];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int blk = blockIdx.x;
    const int row0 = blk * 32 + warp * 4;
    const int nb = cols >> 5;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 2
    for (int c = lane * 16; c < cols; c += 512) {
        const int b = c >> 5;
        const int4 a = *reinterpret_cast<const int4*>(in_tq + c);
        const float da = in_td[b];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int row = row0 + r;
            const int4 w = __ldg(reinterpret_cast<const int4*>(wq + (size_t) row * cols + c));
            const float dw = __half2float(__ushort_as_half(__ldg(wd + (size_t) row * nb + b)));
            int s = nano_dp4a(w.x, a.x, 0);
            s = nano_dp4a(w.y, a.y, s);
            s = nano_dp4a(w.z, a.z, s);
            s = nano_dp4a(w.w, a.w, s);
            acc[r] = fmaf(dw * da, (float) s, acc[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        float v = acc[r];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) su[warp * 4 + r] = v;
    }
    __syncthreads();
    if (warp == 0) {
        const float u = su[lane];
        const float c = 16.f * tanhf(u * 0.0625f);
        const float rv = c > 0.f ? c : 0.f;
        const float v = rv * rv;
        float amax = v;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float d = amax / 127.0f;
        out_tq[(size_t) blk * 32 + lane] = amax == 0.0f ? 0 : (int8_t) roundf(v / d);
        if (lane == 0) out_td[blk] = __half2float(__float2half(d));
    }
}

// Phase 15 Wave 6C: fused T=1 single-launch router GEMV (FP16) + top-10 + latent_down (Q8S)!
// Grid = 448 blocks x 128 threads (448/56 = 8.000 exact waves!):
//   - Blocks [0..255]: 256 x 2 rows = 512 rows of FP16 router GEMV (scheduled FIRST!) -> last block
//     runs 4-warp top-10 reading L2-coherent __ldcg(logits) IN PARALLEL with latent_down on the other 55 SMs!
//   - Blocks [256..447]: 192 x 4 warps = 768 rows of latent_down (writes nt.lat + 192 coalesced float4 pin_lat)
__device__ int g_route_done = 0;

__global__ void __launch_bounds__(128) k_nano_route_and_lat_t1(
    const uint16_t* __restrict__ W_f16, const float* __restrict__ xs, const float* __restrict__ bias,
    float* __restrict__ logits, int* __restrict__ ids, float* __restrict__ wts,
    int* __restrict__ pin_ids, float* __restrict__ pin_wts,
    const int8_t* __restrict__ lat_wq, const uint16_t* __restrict__ lat_wd,
    const int8_t* __restrict__ xs_tq, const float* __restrict__ xs_td,
    float* __restrict__ lat_out, float* __restrict__ pin_lat) {
    static_assert(NEXP == 512 && nano::LATENT == 768, "k_nano_route_and_lat_t1 assumes NEXP=512, LATENT=768");
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    if (blockIdx.x >= 256) {
        __shared__ float slat[4];
        const int lb = blockIdx.x - 256;
        const int row = lb * 4 + warp;
        constexpr int NB = N >> 5;
        const int8_t* wqr = lat_wq + (size_t) row * N;
        const uint16_t* wdr = lat_wd + (size_t) row * NB;
        float acc = 0.f;
#pragma unroll 2
        for (int c = lane * 16; c < N; c += 512) {
            const int b = c >> 5;
            const int4 a = *reinterpret_cast<const int4*>(xs_tq + c);
            const float da = xs_td[b];
            const int4 w = __ldg(reinterpret_cast<const int4*>(wqr + c));
            const float dw = __half2float(__ushort_as_half(__ldg(wdr + b)));
            int s = nano_dp4a(w.x, a.x, 0);
            s = nano_dp4a(w.y, a.y, s);
            s = nano_dp4a(w.z, a.z, s);
            s = nano_dp4a(w.w, a.w, s);
            acc = fmaf(dw * da, (float) s, acc);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
        if (lane == 0) {
            lat_out[row] = acc;
            slat[warp] = acc;
        }
        __syncthreads();
        if (tid == 0 && pin_lat) {
            *reinterpret_cast<float4*>(pin_lat + lb * 4) = make_float4(slat[0], slat[1], slat[2], slat[3]);
        }
        return;
    }

    // Router FP16 GEMV: 256 blocks [0..255] x 2 rows/block (2 warps/row)
    __shared__ float red[2][2];
    __shared__ int is_last;
    const int rb = blockIdx.x;
    const int sub_row = warp >> 1, hw = warp & 1;
    const int row = rb * 2 + sub_row;
    const uint4* w4 = reinterpret_cast<const uint4*>(W_f16 + (size_t) row * N);
    const float4* x4 = reinterpret_cast<const float4*>(xs);
    constexpr int NW4 = N / 8;
    float acc = 0.f;
#pragma unroll 2
    for (int j = hw * 32 + lane; j < NW4; j += 64) {
        const uint4 w = __ldg(w4 + j);
        const float4 xa = x4[2 * j];
        const float4 xb = x4[2 * j + 1];
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&w.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&w.y));
        const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&w.z));
        const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&w.w));
        acc = fmaf(f0.x, xa.x, fmaf(f0.y, xa.y, fmaf(f1.x, xa.z, fmaf(f1.y, xa.w, acc))));
        acc = fmaf(f2.x, xb.x, fmaf(f2.y, xb.y, fmaf(f3.x, xb.z, fmaf(f3.y, xb.w, acc))));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) red[sub_row][hw] = acc;
    __syncthreads();
    if (tid < 2) {
        logits[rb * 2 + tid] = red[tid][0] + red[tid][1];
        __threadfence();
    }
    __syncthreads();
    if (tid == 0) is_last = (atomicAdd(&g_route_done, 1) == 255) ? 1 : 0;
    __syncthreads();
    if (!is_last) return;
    if (tid == 0) g_route_done = 0;

    // Last block: 4 warps x 128 experts -> 40 candidates -> warp 0 exact top-10
    __shared__ float cs[40];
    __shared__ float cp[40];
    __shared__ int ci[40];
    const int e0 = warp * 128 + lane, e1 = e0 + 32, e2 = e0 + 64, e3 = e0 + 96;
    const float p0 = 1.f / (1.f + expf(-__ldcg(&logits[e0])));
    const float p1 = 1.f / (1.f + expf(-__ldcg(&logits[e1])));
    const float p2 = 1.f / (1.f + expf(-__ldcg(&logits[e2])));
    const float p3 = 1.f / (1.f + expf(-__ldcg(&logits[e3])));
    float s0 = p0 + bias[e0], s1 = p1 + bias[e1], s2 = p2 + bias[e2], s3 = p3 + bias[e3];
    for (int k = 0; k < TOPK; ++k) {
        float v = s0; int idx = e0; float pv = p0;
        if (s1 > v) { v = s1; idx = e1; pv = p1; }
        if (s2 > v) { v = s2; idx = e2; pv = p2; }
        if (s3 > v) { v = s3; idx = e3; pv = p3; }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, v, o);
            const int oi = __shfl_xor_sync(0xffffffffu, idx, o);
            const float op = __shfl_xor_sync(0xffffffffu, pv, o);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; pv = op; }
        }
        if (lane == 0) { cs[warp * TOPK + k] = v; cp[warp * TOPK + k] = pv; ci[warp * TOPK + k] = idx; }
        if (idx == e0) s0 = -INFINITY;
        else if (idx == e1) s1 = -INFINITY;
        else if (idx == e2) s2 = -INFINITY;
        else if (idx == e3) s3 = -INFINITY;
    }
    __syncthreads();
    if (warp == 0) {
        const int a0 = lane, a1 = lane + 32;
        float v0 = cs[a0], v1 = (a1 < 40) ? cs[a1] : -INFINITY;
        int i0 = ci[a0], i1 = (a1 < 40) ? ci[a1] : NEXP;
        float q0 = cp[a0], q1 = (a1 < 40) ? cp[a1] : 0.f;
        int my_id = 0;
        float my_p = 0.f;
        for (int k = 0; k < TOPK; ++k) {
            float v = v0; int idx = i0; float pv = q0;
            if (v1 > v || (v1 == v && i1 < idx)) { v = v1; idx = i1; pv = q1; }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, v, o);
                const int oi = __shfl_xor_sync(0xffffffffu, idx, o);
                const float op = __shfl_xor_sync(0xffffffffu, pv, o);
                if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; pv = op; }
            }
            if (lane == k) { my_id = idx; my_p = pv; }
            if (idx == i0) v0 = -INFINITY;
            else if (idx == i1) v1 = -INFINITY;
        }
        float sum = (lane < TOPK) ? my_p : 0.f;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        const float inv = 3.16f / fmaxf(sum, 6.103515625e-5f);
        if (lane < TOPK) {
            const float wv = my_p * inv;
            ids[lane] = my_id;
            wts[lane] = wv;
            if (pin_ids) { pin_ids[lane] = my_id; pin_wts[lane] = wv; }
        }
    }
}

// plain RMSNorm with a weight, a block a row (the MoE's latent aggregate)
__global__ void k_rmsnorm_w(float* __restrict__ x, const float* __restrict__ w, int n, float eps, int T) {
    __shared__ float red[32];
    const int t = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    float* xr = x + (size_t) t * n;
    float ss = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += xr[i] * xr[i];
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        ss = lane < (int) (blockDim.x / 32) ? red[lane] : 0.f;
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        if (lane == 0) red[0] = rsqrtf(ss / (float) n + eps);
    }
    __syncthreads();
    const float rs = red[0];
    for (int i = threadIdx.x; i < n; i += blockDim.x) xr[i] = xr[i] * rs * w[i];
}

// the squared ReLU with llama's tanh clamp: relu(16 * tanh(u / 16))^2 (build_relu_clamp + sqr)
__global__ void k_relu_clamp_sqr(float* __restrict__ x, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float u = x[i];
    const float c = 16.f * tanhf(u / 16.f);
    const float r = c > 0.f ? c : 0.f;
    x[i] = r * r;
}

__global__ void k_add(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ o, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) o[i] = a[i] + b[i];
}

__global__ void k_scale(float* __restrict__ x, size_t n, float s) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= s;
}

// ------------------------------------------------------------------ DSA

// Phase 15 Wave 6B: fused T=1 DSA store + LayerNorm(kidx) in 1 block x HD (256) threads
__global__ void __launch_bounds__(256) k_dsa_store_ln_t1(
    const float* __restrict__ dkvc, const float* __restrict__ kidx,
    const float* __restrict__ kn_w, const float* __restrict__ kn_b,
    float* __restrict__ kc, float* __restrict__ vc, float* __restrict__ ik,
    int pos0, float eps_ln) {
    static_assert(HD == 256 && QSA_KEY == 128, "k_dsa_store_ln_t1 assumes HD=256, QSA_KEY=128");
    __shared__ float red[4];
    const int d = threadIdx.x;   // 0..255
    kc[(size_t) pos0 * HD + d] = dkvc[d];
    vc[(size_t) pos0 * HD + d] = dkvc[HD + d];
    const int warp = d >> 5, lane = d & 31;
    const float x = (d < QSA_KEY) ? kidx[d] : 0.f;
    float s = x;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (lane == 0 && warp < 4) red[warp] = s;
    __syncthreads();
    const float mean = (red[0] + red[1] + red[2] + red[3]) * (1.f / (float) QSA_KEY);
    const float df = (d < QSA_KEY) ? (x - mean) : 0.f;
    float v = df * df;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane == 0 && warp < 4) red[warp] = v;
    __syncthreads();
    if (d < QSA_KEY) {
        const float rs = rsqrtf((red[0] + red[1] + red[2] + red[3]) * (1.f / (float) QSA_KEY) + eps_ln);
        ik[(size_t) pos0 * QSA_KEY + d] = df * rs * kn_w[d] + kn_b[d];
    }
}

// Phase 15 Wave 6B: fused T=1 DSA scores + softmax + V-weighted sum + Q8_1 split-twin quantize (nkv <= QSA_TOP_K).
// Eliminates nt.scores DRAM write+read, nt.rawbuf write+read, quantize_q8_1 launch, and cuts expf() calls by 256x!
__global__ void __launch_bounds__(256) k_dsa_flash_q8_t1(
    const float* __restrict__ dq, const float* __restrict__ kc, const float* __restrict__ vc,
    int8_t* __restrict__ out_tq, float* __restrict__ out_td, int pos0) {
    static_assert(HD == 256, "k_dsa_flash_q8_t1 assumes HD=256");
    __shared__ float sc[QSA_TOP_K];
    __shared__ float sq[HD];
    __shared__ float red[8];
    const int h = blockIdx.x;
    const int d = threadIdx.x;   // 0..255 (8 warps = 8 Q8 blocks per head!)
    const int warp = d >> 5, lane = d & 31;
    const int n = pos0 + 1;
    sq[d] = dq[(size_t) h * HD + d] * rsqrtf((float) HD);
    __syncthreads();
    // Phase 1: 8 warps compute scores sc[0..pos0] in parallel (0 __syncthreads inside loop!)
    for (int j = warp; j < n; j += 8) {
        const float* kj = kc + (size_t) j * HD;
        float s = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) s = fmaf(sq[lane + k * 32], kj[lane + k * 32], s);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (lane == 0) sc[j] = s;
    }
    __syncthreads();
    // Phase 2: softmax over sc[0..pos0] in shared memory -> overwrite sc[j] with unnormalized weight (1 expf per pos!)
    float m = -INFINITY;
    for (int j = d; j < n; j += 256) m = fmaxf(m, sc[j]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0) red[warp] = m;
    __syncthreads();
    m = fmaxf(fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3])),
              fmaxf(fmaxf(red[4], red[5]), fmaxf(red[6], red[7])));
    float l = 0.f;
    for (int j = d; j < n; j += 256) {
        const float w = expf(sc[j] - m);
        sc[j] = w;
        l += w;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) l += __shfl_xor_sync(0xffffffffu, l, o);
    if (lane == 0) red[warp] = l;
    __syncthreads();
    const float il = 1.f / ((red[0] + red[1] + red[2] + red[3]) + (red[4] + red[5] + red[6] + red[7]));
    // Phase 3: weighted V sum (1 thread per dim d = 0..255)
    float o = 0.f;
    for (int j = 0; j < n; ++j) o = fmaf(sc[j], vc[(size_t) j * HD + d], o);
    o *= il;
    // Phase 4: in-register warp Q8_1 quantize directly into nt.xq_tq/td (each warp of 32 dims = 1 Q8 block!)
    float amax = fabsf(o);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    const float sc_q = amax / 127.0f;
    out_tq[(size_t) h * HD + d] = amax == 0.0f ? 0 : (int8_t) roundf(o / sc_q);
    if (lane == 0) out_td[h * (HD >> 5) + warp] = __half2float(__float2half(sc_q));
}

// this chunk's k, v and indexer keys into the caches at pos0 (the caches are [max_ctx][dim])
__global__ void k_dsa_store(const float* __restrict__ dkvc, const float* __restrict__ kidx, float* __restrict__ kc,
                            float* __restrict__ vc, float* __restrict__ ik, int T, int pos0, int max_ctx) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * HD) return;
    const int t = i / HD, d = i % HD;
    const int pos = pos0 + t;
    kc[(size_t) pos * HD + d] = dkvc[(size_t) t * HD + d];
    vc[(size_t) pos * HD + d] = dkvc[(size_t) (T + t) * HD + d];   // dkvc is planar: all k rows, then all v rows
    if (d < QSA_KEY) ik[(size_t) pos * QSA_KEY + d] = kidx[(size_t) t * QSA_KEY + d];
}

// scores[t][h][j] = (q_h . k_j) / sqrt(HD) for every cached position j
__global__ void k_dsa_scores(const float* __restrict__ dq, const float* __restrict__ kc, float* __restrict__ scores, int T,
                             int nkv, int max_ctx, int nq) {
    const int t = blockIdx.x / nq, h = blockIdx.x % nq;
    const float* q = dq + ((size_t) t * nq + h) * HD;   // dq is packed [T][nq][HD]; scores keeps the NQH stride
    float* sc = scores + ((size_t) t * NQH + h) * max_ctx;
    const float scale = 1.f / sqrtf((float) HD);
    for (int j = threadIdx.x; j < nkv; j += blockDim.x) {
        const float* k = kc + (size_t) j * HD;
        float s = 0.f;
        for (int d = 0; d < HD; ++d) s += q[d] * k[d];
        sc[j] = s * scale;
    }
}

// out[t][h][d] = softmax_j(scores) . v_j[d]: dense over j <= pos0 + t, or over isel[0..nsel)
// when sparse (the indexer's picks). A block a (t, h), a thread a value dim.
__global__ void k_dsa_attn(const float* __restrict__ scores, const float* __restrict__ vc, const int* __restrict__ isel,
                           float* __restrict__ out, int T, int pos0, int max_ctx, int nsel, bool sparse, int nq) {
    __shared__ float red[32];
    const int t = blockIdx.x / nq, h = blockIdx.x % nq, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const float* sc = scores + ((size_t) t * NQH + h) * max_ctx;
    const int n = sparse ? nsel : pos0 + t + 1;
    auto at = [&](int u) { return sparse ? isel[u] : u; };
    float m = -INFINITY;
    for (int u = threadIdx.x; u < n; u += blockDim.x) m = fmaxf(m, sc[at(u)]);
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0) red[warp] = m;
    __syncthreads();
    if (warp == 0) {
        m = lane < (int) (blockDim.x / 32) ? red[lane] : -INFINITY;
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        if (lane == 0) red[0] = m;
    }
    __syncthreads();
    m = red[0];
    float l = 0.f;
    for (int u = threadIdx.x; u < n; u += blockDim.x) l += expf(sc[at(u)] - m);
    for (int o = 16; o > 0; o >>= 1) l += __shfl_xor_sync(0xffffffffu, l, o);
    if (lane == 0) red[warp] = l;
    __syncthreads();
    if (warp == 0) {
        l = lane < (int) (blockDim.x / 32) ? red[lane] : 0.f;
        for (int o = 16; o > 0; o >>= 1) l += __shfl_xor_sync(0xffffffffu, l, o);
        if (lane == 0) red[0] = l;
    }
    __syncthreads();
    const float il = 1.f / red[0];
    const int d = threadIdx.x;
    float o = 0.f;
    for (int u = 0; u < n; ++u) {
        const int j = at(u);
        o += expf(sc[j] - m) * il * vc[(size_t) j * HD + d];
    }
    out[((size_t) t * nq + h) * HD + d] = o;
}

// the lightning indexer's scores for one token: score_j = sum_h w_h * relu(q_h . kidx_j)
__global__ void k_idx_scores(const float* __restrict__ qidx, const float* __restrict__ widx, const float* __restrict__ ik,
                             float* __restrict__ out, int n) {
    __shared__ float sq[QSA_HEADS][QSA_KEY];
    __shared__ float sw[QSA_HEADS];
    for (int i = threadIdx.x; i < QSA_HEADS * QSA_KEY; i += blockDim.x) ((float*) sq)[i] = qidx[i];
    if (threadIdx.x < QSA_HEADS) sw[threadIdx.x] = widx[threadIdx.x];
    __syncthreads();
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < n; j += gridDim.x * blockDim.x) {
        const float* k = ik + (size_t) j * QSA_KEY;
        float s = 0.f;
        for (int h = 0; h < QSA_HEADS; ++h) {
            float d = 0.f;
            for (int i = 0; i < QSA_KEY; ++i) d += sq[h][i] * k[i];
            s += sw[h] * fmaxf(d, 0.f);
        }
        out[j] = s;
    }
}

// ------------------------------------------------------------------ GPU routing & experts (phase 9)

// GPU top-10 routing per token: exact match to host sigmoid + bias selection, lower index wins ties,
// normalized sigmoid weights scaled by 3.16. Eliminates host logits D2H + ids/wts H2D round trips.
__global__ void k_nano_route(const float* __restrict__ logits, const float* __restrict__ bias,
                             int* __restrict__ ids, float* __restrict__ wts, int T) {
    static_assert(NEXP == 512, "k_nano_route assumes NEXP == 512");
    const int t = blockIdx.x;
    const int tid = threadIdx.x;   // 0..255 (8 warps, 2 experts per thread)
    const int warp = tid >> 5, lane = tid & 31;
    const float* r = logits + (size_t) t * NEXP;
    const float p0 = 1.f / (1.f + expf(-r[tid]));
    const float p1 = 1.f / (1.f + expf(-r[tid + 256]));
    float s0 = p0 + bias[tid];
    float s1 = p1 + bias[tid + 256];
    __shared__ float sw[8];
    __shared__ int si[8];
    __shared__ float sp[NEXP];
    __shared__ int pick_id[TOPK];
    __shared__ float pick_p[TOPK];
    sp[tid] = p0;
    sp[tid + 256] = p1;
    __syncthreads();
    for (int k = 0; k < TOPK; ++k) {
        float v = s0;
        int idx = tid;
        if (s1 > v) { v = s1; idx = tid + 256; }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, v, o);
            const int oi = __shfl_xor_sync(0xffffffffu, idx, o);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (lane == 0) { sw[warp] = v; si[warp] = idx; }
        __syncthreads();
        if (warp == 0) {
            float bv = lane < 8 ? sw[lane] : -INFINITY;
            int bi = lane < 8 ? si[lane] : NEXP;
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) {
                pick_id[k] = bi;
                pick_p[k] = sp[bi];
            }
        }
        __syncthreads();
        const int chosen = pick_id[k];
        if (chosen == tid) s0 = -INFINITY;
        else if (chosen == tid + 256) s1 = -INFINITY;
    }
    if (tid == 0) {
        float sum = 0.f;
        for (int k = 0; k < TOPK; ++k) sum += pick_p[k];
        const float inv = 3.16f / fmaxf(sum, 6.103515625e-5f);
        for (int k = 0; k < TOPK; ++k) {
            ids[(size_t) t * TOPK + k] = pick_id[k];
            wts[(size_t) t * TOPK + k] = pick_p[k] * inv;
        }
    }
}

// E2M1 FP4 LUT (exact ggml kvalues_mxfp4 halved): eliminates 32 ldexpf() calls per block
__device__ __constant__ float kFp4Lut[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

__device__ __forceinline__ float e8m0_mul(float s, uint8_t e) {
    if (e == 0) return s * __uint_as_float(0x00400000u);   // 2^-127
    if (e == 255) return ldexpf(s, 128);
    return s * __uint_as_float((uint32_t) e << 23);        // 2^(e-127)
}

__device__ __forceinline__ float mxfp4_block_dot_fast(const uint8_t* __restrict__ blk, const float* __restrict__ x) {
    const uint8_t* qs = blk + 1;
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const uint8_t q = qs[j];
        s = fmaf(kFp4Lut[q & 0xFu], x[j], s);
        s = fmaf(kFp4Lut[q >> 4], x[j + 16], s);
    }
    return e8m0_mul(s, blk[0]);
}

// Same dot as mxfp4_block_dot_fast, but the E2M1 LUT comes from a warp shuffle
// (lane i holds kFp4Lut[i & 15] in a register) instead of __constant__ memory.
// Indexed __constant__ reads with per-lane divergent addresses replay serially
// in the constant cache; a shuffle is single-cycle and conflict-free. The
// arithmetic (values, order, FMA sequence) is unchanged: bit-identical.
// ALL 32 lanes of the warp must call this convergently (full-mask shuffle).
__device__ __forceinline__ float mxfp4_block_dot_shfl(const uint8_t* __restrict__ blk, const float* __restrict__ x, float lut_reg) {
    const uint8_t* qs = blk + 1;
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const uint8_t q = qs[j];
        s = fmaf(__shfl_sync(0xffffffffu, lut_reg, q & 0xFu), x[j], s);
        s = fmaf(__shfl_sync(0xffffffffu, lut_reg, q >> 4), x[j + 16], s);
    }
    return e8m0_mul(s, blk[0]);
}

// One 32-value group g (0..7) of an IQ2_XXS 256-value block dotted with x[0..32)
__device__ __forceinline__ float iq2_group_dot(const uint8_t* __restrict__ blk, int g, const float* __restrict__ x) {
    uint16_t uh;
    memcpy(&uh, blk, 2);
    const float d = __half2float(__ushort_as_half(uh));
    const uint8_t* qs = blk + 2 + 8 * g;
    uint32_t a0, a1;
    memcpy(&a0, qs, 4);
    memcpy(&a1, qs + 4, 4);
    const float db = d * (0.5f + (float) (a1 >> 28)) * 0.25f;
    const uint8_t* ab = (const uint8_t*) &a0;
    float sum = 0.f;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint64_t grid = nano::IQ2XXS_GRID[ab[l]];
        const uint8_t signs = nano::IQ2XS_KSIGNS[(a1 >> (7 * l)) & 127];
        float s = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float gv = (float) ((grid >> (8 * j)) & 0xff);
            const float xv = x[l * 8 + j];
            s += (signs & nano::IQ2XS_KMASK[j]) ? -gv * xv : gv * xv;
        }
        sum += db * s;
    }
    return sum;
}

struct NanoHitMap {
    int slots[TOPK];
    int picks[TOPK];
};

struct NanoCpuMap {
    int cpu_idx[TOPK];
};

// Batched parallel MXFP4 up-projection across all T * TOPK picks and all SMs:
// Grid = (ceil(ffl / 32), T * TOPK), Block = 256 (8 warps, 4 rows/warp).
// Coalesced u32 row loads into shared wbuf, padded sx (stride 33 per 32 floats) -> 0 bank conflicts.
__global__ void __launch_bounds__(256) k_exp_up_mxfp4(const char* __restrict__ base, size_t stride, size_t row_bytes,
                                                      const int* __restrict__ slot_ids, const float* __restrict__ lat,
                                                      float* __restrict__ act, int ffl, const int* __restrict__ pick_phase, int phase) {
    constexpr int NBLK = nano::LATENT / 32;   // 24
    static_assert(NBLK <= 32, "one warp covers all LATENT blocks");
    __shared__ float sx[NBLK * 33];
    __shared__ uint32_t wbuf[8][104];         // 24 * 17 = 408 bytes = 102 u32s
    const int pick = blockIdx.y;
    if (pick_phase && pick_phase[pick] != phase) return;   // phase 10: hit/staged split launch (block-uniform)
    const int t = pick / TOPK;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float* xr = lat + (size_t) t * nano::LATENT;
    for (int i = threadIdx.x; i < nano::LATENT; i += 256)
        sx[(i >> 5) * 33 + (i & 31)] = xr[i];
    __syncthreads();
    const char* W = base + (size_t) slot_ids[pick] * stride;
    float* o = act + (size_t) pick * ffl;
    const int nwords = (int) (row_bytes >> 2);
    const int row0 = blockIdx.x * 32 + warp * 4;
    const float lut_reg = kFp4Lut[lane & 15];
#pragma unroll 1
    for (int r = 0; r < 4; ++r) {
        const int row = row0 + r;
        if (row >= ffl) break;
        const uint32_t* wsrc = reinterpret_cast<const uint32_t*>(W + (size_t) row * row_bytes);
        for (int wi = lane; wi < nwords; wi += 32) wbuf[warp][wi] = __ldg(wsrc + wi);
        __syncwarp();
        // All lanes call the shuffle dot convergently; lanes >= NBLK read block 0
        // as a dummy and contribute 0 to the reduction, exactly as before.
        const int bc = lane < NBLK ? lane : 0;
        const uint8_t* blk = reinterpret_cast<const uint8_t*>(wbuf[warp]) + bc * 17;
        const float d = mxfp4_block_dot_shfl(blk, sx + bc * 33, lut_reg);
        float acc = lane < NBLK ? d : 0.f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
        if (lane == 0) {
            const float c = 16.f * tanhf(acc / 16.f);
            const float rv = c > 0.f ? c : 0.f;
            o[row] = rv * rv;
        }
    }
}

// Phase 15 Wave 6B: MXFP4 v3 — drops all 16 per-pair HMUL2(*16384) calls by pre-scaling shared activations
// by 2^+6 (exp_up) or 2^+7 (exp_dn) and absorbing the constant power-of-2 into row epilogue (0 extra ops!).
__device__ __forceinline__ int mxfp4_v2_xslot(int j) {
    // Maps block element j in [0..31] to its paired uint4 slot in shared memory:
    // u_k.x=(4k+0,4k+2), u_k.y=(4k+16,4k+18), u_k.z=(4k+1,4k+3), u_k.w=(4k+17,4k+19).
    return ((j & 12) << 1) | ((j & 1) << 2) | ((j >> 4) << 1) | ((j & 2) >> 1);
}

__device__ __forceinline__ __half2 fp4_e2m1_raw(uint32_t s_a, uint32_t m_a) {
    const uint32_t bits = (s_a & 0x80008000u) | (m_a & 0x0E000E00u);
    return *reinterpret_cast<const __half2*>(&bits);
}

__device__ __forceinline__ float mxfp4_block_dot_v3(const uint32_t* __restrict__ wrow_u32, int blk_idx,
                                                    const __half* __restrict__ xh) {
    const uint32_t byte_off = (uint32_t) (blk_idx * 17);
    const uint32_t wq = byte_off >> 2;
    const uint32_t rem = byte_off & 3u;
    const uint32_t v0 = __ldg(wrow_u32 + wq);
    const uint32_t v1 = __ldg(wrow_u32 + wq + 1);
    const uint32_t v2 = __ldg(wrow_u32 + wq + 2);
    const uint32_t v3 = __ldg(wrow_u32 + wq + 3);
    const uint32_t v4 = __ldg(wrow_u32 + wq + 4);
    const uint8_t e = (uint8_t) ((v0 >> (rem << 3)) & 0xFFu);
    const uint32_t sq = (rem + 1u) << 3;
    const uint32_t q0 = __funnelshift_rc(v0, v1, sq);
    const uint32_t q1 = __funnelshift_rc(v1, v2, sq);
    const uint32_t q2 = __funnelshift_rc(v2, v3, sq);
    const uint32_t q3 = __funnelshift_rc(v3, v4, sq);

    const uint4* x4 = reinterpret_cast<const uint4*>(xh);
    const uint4 u0 = x4[0], u1 = x4[1], u2 = x4[2], u3 = x4[3];

    __half2 a0 = __hmul2(fp4_e2m1_raw(q0 << 12, q0 << 9), *reinterpret_cast<const __half2*>(&u0.x));
    __half2 a1 = __hmul2(fp4_e2m1_raw(q0 << 8,  q0 << 5), *reinterpret_cast<const __half2*>(&u0.y));
    a0 = __hfma2(fp4_e2m1_raw(q0 << 4,  q0 << 1), *reinterpret_cast<const __half2*>(&u0.z), a0);
    a1 = __hfma2(fp4_e2m1_raw(q0,       q0 >> 3), *reinterpret_cast<const __half2*>(&u0.w), a1);

    a0 = __hfma2(fp4_e2m1_raw(q1 << 12, q1 << 9), *reinterpret_cast<const __half2*>(&u1.x), a0);
    a1 = __hfma2(fp4_e2m1_raw(q1 << 8,  q1 << 5), *reinterpret_cast<const __half2*>(&u1.y), a1);
    a0 = __hfma2(fp4_e2m1_raw(q1 << 4,  q1 << 1), *reinterpret_cast<const __half2*>(&u1.z), a0);
    a1 = __hfma2(fp4_e2m1_raw(q1,       q1 >> 3), *reinterpret_cast<const __half2*>(&u1.w), a1);

    a0 = __hfma2(fp4_e2m1_raw(q2 << 12, q2 << 9), *reinterpret_cast<const __half2*>(&u2.x), a0);
    a1 = __hfma2(fp4_e2m1_raw(q2 << 8,  q2 << 5), *reinterpret_cast<const __half2*>(&u2.y), a1);
    a0 = __hfma2(fp4_e2m1_raw(q2 << 4,  q2 << 1), *reinterpret_cast<const __half2*>(&u2.z), a0);
    a1 = __hfma2(fp4_e2m1_raw(q2,       q2 >> 3), *reinterpret_cast<const __half2*>(&u2.w), a1);

    a0 = __hfma2(fp4_e2m1_raw(q3 << 12, q3 << 9), *reinterpret_cast<const __half2*>(&u3.x), a0);
    a1 = __hfma2(fp4_e2m1_raw(q3 << 8,  q3 << 5), *reinterpret_cast<const __half2*>(&u3.y), a1);
    a0 = __hfma2(fp4_e2m1_raw(q3 << 4,  q3 << 1), *reinterpret_cast<const __half2*>(&u3.z), a0);
    a1 = __hfma2(fp4_e2m1_raw(q3,       q3 >> 3), *reinterpret_cast<const __half2*>(&u3.w), a1);

    const float2 f2 = __half22float2(__hadd2(a0, a1));
    return e8m0_mul(f2.x + f2.y, e);
}

// Compact T=1 decode variant taking NanoHitMap by value (zero H2D memcpy / event sync overhead).
// Phase 15 Wave 6B: 1,920 B smem, zero HMUL2(*16384), FP16 pre-scaled act_h output (halves act traffic!),
// 128 rows/block (grid.x=32 -> 1 single residency wave on 56 SMs!).
__global__ void __launch_bounds__(256) k_exp_up_mxfp4_hits(const char* __restrict__ base, size_t stride, size_t row_bytes,
                                                           NanoHitMap hm, const float* __restrict__ lat,
                                                           __half* __restrict__ act_h, int ffl) {
    constexpr int NBLK = nano::LATENT / 32;   // 24
    constexpr int SX_STRIDE = 40;             // 40 halfs = 80 B -> 0 bank conflicts on LDS.128
    __shared__ __align__(16) __half sx[NBLK * SX_STRIDE];
    const int idx = blockIdx.y;
    const int pick = hm.picks[idx];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    // Scale lat by 2^+6 (64.0): safe up to |lat|<=1023, product w_raw*(lat*64) = E2M1*lat*2^-8 -> acc*256 = true dot.
    for (int i = threadIdx.x; i < nano::LATENT; i += 256) {
        sx[(i >> 5) * SX_STRIDE + mxfp4_v2_xslot(i & 31)] = __float2half_rn(lat[i] * 64.0f);
    }
    __syncthreads();
    const char* W = base + (size_t) hm.slots[idx] * stride;
    __half* o = act_h + (size_t) pick * ffl;
    const int sub_row = lane >> 3;   // 0..3
    const int sub_blk = lane & 7;    // 0..7
    const int row_base = blockIdx.x * 128 + warp * 16;
#pragma unroll 1
    for (int grp = 0; grp < 4; ++grp) {
        const int row = row_base + grp * 4 + sub_row;
        if (row >= ffl) break;
        const uint32_t* wrow = reinterpret_cast<const uint32_t*>(W + (size_t) row * row_bytes);
        float acc = mxfp4_block_dot_v3(wrow, sub_blk, sx + sub_blk * SX_STRIDE);
        acc += mxfp4_block_dot_v3(wrow, sub_blk + 8, sx + (sub_blk + 8) * SX_STRIDE);
        acc += mxfp4_block_dot_v3(wrow, sub_blk + 16, sx + (sub_blk + 16) * SX_STRIDE);
        acc += __shfl_xor_sync(0xffffffffu, acc, 4);
        acc += __shfl_xor_sync(0xffffffffu, acc, 2);
        acc += __shfl_xor_sync(0xffffffffu, acc, 1);
        if (sub_blk == 0) {
            // true_dot = acc * 256 -> true_dot / 16 = acc * 16; store rv^2 * 128 in FP16 (max 32768 <= 65504!)
            const float c = 16.f * tanhf(acc * 16.f);
            const float rv = c > 0.f ? c : 0.f;
            o[row] = __float2half_rn((rv * rv) * 128.0f);
        }
    }
}

// Batched parallel MXFP4 down-projection across all T * TOPK picks and all SMs:
// Grid = (ceil(LATENT / 32), T * TOPK), Block = 256 (8 warps, 4 rows/warp).
// Writes weighted rows to tmp_lat[pick][LATENT]; k_sum_lat reduces deterministically in slot order.
__global__ void __launch_bounds__(256) k_exp_down_mxfp4(const char* __restrict__ base, size_t stride, size_t row_bytes,
                                                        const int* __restrict__ slot_ids, const float* __restrict__ wts,
                                                        const float* __restrict__ act, float* __restrict__ tmp_lat, int ffl,
                                                        const int* __restrict__ pick_phase, int phase) {
    constexpr int MAX_BLK = FF_CARD_MAX / 32;            // 64
    constexpr int MAX_W32 = (MAX_BLK * 17 + 3) / 4 + 2;  // 274
    __shared__ float sa[MAX_BLK * 33];
    __shared__ uint32_t wbuf[8][MAX_W32];
    const int pick = blockIdx.y;
    if (pick_phase && pick_phase[pick] != phase) return;   // phase 10: hit/staged split launch (block-uniform)
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float* ar = act + (size_t) pick * ffl;
    for (int i = threadIdx.x; i < ffl; i += 256)
        sa[(i >> 5) * 33 + (i & 31)] = ar[i];
    __syncthreads();
    const char* W = base + (size_t) slot_ids[pick] * stride;
    const float wt = wts[pick];
    float* o = tmp_lat + (size_t) pick * nano::LATENT;
    const int nblk = ffl >> 5;
    const int nwords = (int) (row_bytes >> 2);
    const int row0 = blockIdx.x * 32 + warp * 4;
    const float lut_reg = kFp4Lut[lane & 15];
#pragma unroll 1
    for (int r = 0; r < 4; ++r) {
        const int row = row0 + r;
        if (row >= nano::LATENT) break;
        const uint32_t* wsrc = reinterpret_cast<const uint32_t*>(W + (size_t) row * row_bytes);
        for (int wi = lane; wi < nwords; wi += 32) wbuf[warp][wi] = __ldg(wsrc + wi);
        __syncwarp();
        float acc = 0.f;
        const uint8_t* wbytes = reinterpret_cast<const uint8_t*>(wbuf[warp]);
        // Shuffle dot needs all 32 lanes convergent: iterate block groups
        // uniformly and let lanes past nblk read block 0 as a dummy (their
        // partial is not accumulated). Per-lane accumulation order is unchanged.
        for (int b0 = 0; b0 < nblk; b0 += 32) {
            const int bb = b0 + lane;
            const int bc = bb < nblk ? bb : 0;
            const float d = mxfp4_block_dot_shfl(wbytes + bc * 17, sa + bc * 33, lut_reg);
            if (bb < nblk) acc += d;
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
        if (lane == 0) o[row] = wt * acc;
    }
}

// Compact T=1 decode variant taking NanoHitMap by value (zero H2D memcpy / event sync overhead).
// Phase 15 Wave 6B: reads pre-scaled FP16 act_h (act * 128) directly (half memory traffic, zero F2H convert),
// zero HMUL2(*16384) via mxfp4_block_dot_v3, skips HBM2 loads on zero 32-blocks, 4 rows/warp (grid.x=24).
__global__ void __launch_bounds__(256) k_exp_down_mxfp4_hits(const char* __restrict__ base, size_t stride, size_t row_bytes,
                                                             NanoHitMap hm, const float* __restrict__ wts,
                                                             const __half* __restrict__ act_h, float* __restrict__ tmp_lat, int ffl) {
    constexpr int MAX_BLK = FF_CARD_MAX / 32;   // 128
    constexpr int SA_STRIDE = 40;               // 40 halfs = 80 B -> 0 bank conflicts on LDS.128
    __shared__ __align__(16) __half sa[MAX_BLK * SA_STRIDE];
    __shared__ uint8_t sa_nz[MAX_BLK];
    const int idx = blockIdx.y;
    const int pick = hm.picks[idx];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nblk = ffl >> 5;
    const __half* ar = act_h + (size_t) pick * ffl;
    const int xslot = mxfp4_v2_xslot(lane);
    for (int b = warp; b < nblk; b += 8) {
        const __half h = ar[(size_t) b * 32 + lane];
        sa[b * SA_STRIDE + xslot] = h;
        const int nz = __any_sync(0xffffffffu, (__half_as_ushort(h) & 0x7FFFu) != 0);
        if (lane == 0) sa_nz[b] = (uint8_t) nz;
    }
    __syncthreads();
    const char* W = base + (size_t) hm.slots[idx] * stride;
    const float wt128 = wts[pick] * 128.f;
    float* o = tmp_lat + (size_t) pick * nano::LATENT;
    const int row0 = blockIdx.x * 32 + warp * 4;
#pragma unroll 1
    for (int r = 0; r < 4; ++r) {
        const int row = row0 + r;
        if (row >= nano::LATENT) break;
        const uint32_t* wrow = reinterpret_cast<const uint32_t*>(W + (size_t) row * row_bytes);
        float acc = 0.f;
        for (int b = lane; b < nblk; b += 32) {
            if (sa_nz[b]) {
                acc += mxfp4_block_dot_v3(wrow, b, sa + b * SA_STRIDE);
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
        if (lane == 0) o[row] = wt128 * acc;
    }
}

// Batched parallel IQ2_XXS up-projection: 768 = 3 blocks * 8 groups = 24 groups (row_bytes = 198 = 99 u16s)
__global__ void __launch_bounds__(256) k_exp_up_iq2(const char* __restrict__ base, size_t stride, size_t row_bytes,
                                                    const int* __restrict__ slot_ids, const float* __restrict__ lat,
                                                    float* __restrict__ act, int ffl, const int* __restrict__ pick_phase, int phase) {
    constexpr int NGRP = nano::LATENT / 32;   // 24
    __shared__ float sx[NGRP * 33];
    __shared__ uint16_t wbuf[8][100];         // 3 * 66 = 198 bytes = 99 u16s
    const int pick = blockIdx.y;
    if (pick_phase && pick_phase[pick] != phase) return;   // phase 10: hit/staged split launch (block-uniform)
    const int t = pick / TOPK;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float* xr = lat + (size_t) t * nano::LATENT;
    for (int i = threadIdx.x; i < nano::LATENT; i += 256)
        sx[(i >> 5) * 33 + (i & 31)] = xr[i];
    __syncthreads();
    const char* W = base + (size_t) slot_ids[pick] * stride;
    float* o = act + (size_t) pick * ffl;
    const int nhalves = (int) (row_bytes >> 1);
    const int row0 = blockIdx.x * 32 + warp * 4;
#pragma unroll 1
    for (int r = 0; r < 4; ++r) {
        const int row = row0 + r;
        if (row >= ffl) break;
        const uint16_t* wsrc = reinterpret_cast<const uint16_t*>(W + (size_t) row * row_bytes);
        for (int wi = lane; wi < nhalves; wi += 32) wbuf[warp][wi] = __ldg(wsrc + wi);
        __syncwarp();
        float acc = 0.f;
        if (lane < NGRP) {
            const uint8_t* blk = reinterpret_cast<const uint8_t*>(wbuf[warp]) + (lane >> 3) * 66;
            acc = iq2_group_dot(blk, lane & 7, sx + lane * 33);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
        if (lane == 0) {
            const float c = 16.f * tanhf(acc / 16.f);
            const float rv = c > 0.f ? c : 0.f;
            o[row] = rv * rv;
        }
    }
}

// Batched parallel IQ2_XXS down-projection: ffl = 2048 -> 8 blocks * 8 groups = 64 groups (528 B = 132 u32s)
__global__ void __launch_bounds__(256) k_exp_down_iq2(const char* __restrict__ base, size_t stride, size_t row_bytes,
                                                      const int* __restrict__ slot_ids, const float* __restrict__ wts,
                                                      const float* __restrict__ act, float* __restrict__ tmp_lat, int ffl,
                                                      const int* __restrict__ pick_phase, int phase) {
    constexpr int MAX_GRP = FF_CARD_MAX / 32;                 // 64
    constexpr int MAX_W32 = (FF_CARD_MAX / 256) * 66 / 4 + 2; // 134
    __shared__ float sa[MAX_GRP * 33];
    __shared__ uint32_t wbuf[8][MAX_W32];
    const int pick = blockIdx.y;
    if (pick_phase && pick_phase[pick] != phase) return;   // phase 10: hit/staged split launch (block-uniform)
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float* ar = act + (size_t) pick * ffl;
    for (int i = threadIdx.x; i < ffl; i += 256)
        sa[(i >> 5) * 33 + (i & 31)] = ar[i];
    __syncthreads();
    const char* W = base + (size_t) slot_ids[pick] * stride;
    const float wt = wts[pick];
    float* o = tmp_lat + (size_t) pick * nano::LATENT;
    const int ngrp = ffl >> 5;
    const int nwords = (int) (row_bytes >> 2);
    const int row0 = blockIdx.x * 32 + warp * 4;
#pragma unroll 1
    for (int r = 0; r < 4; ++r) {
        const int row = row0 + r;
        if (row >= nano::LATENT) break;
        const uint32_t* wsrc = reinterpret_cast<const uint32_t*>(W + (size_t) row * row_bytes);
        for (int wi = lane; wi < nwords; wi += 32) wbuf[warp][wi] = __ldg(wsrc + wi);
        __syncwarp();
        float acc = 0.f;
        const uint8_t* wbytes = reinterpret_cast<const uint8_t*>(wbuf[warp]);
        for (int grp = lane; grp < ngrp; grp += 32)
            acc += iq2_group_dot(wbytes + (grp >> 3) * 66, grp & 7, sa + grp * 33);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
        if (lane == 0) o[row] = wt * acc;
    }
}

// Batched parallel Q2_K down-projection: ffl = 2048 -> 8 blocks * 16 sub-blocks (672 B = 168 u32s)
__global__ void __launch_bounds__(256) k_exp_down_q2k(const char* __restrict__ base, size_t stride, size_t row_bytes,
                                                      const int* __restrict__ slot_ids, const float* __restrict__ wts,
                                                      const float* __restrict__ act, float* __restrict__ tmp_lat, int ffl,
                                                      const int* __restrict__ pick_phase, int phase) {
    constexpr int MAX_GRP = FF_CARD_MAX / 32;                 // 64
    constexpr int MAX_W32 = (FF_CARD_MAX / 256) * 84 / 4 + 2; // 170
    __shared__ float sa[MAX_GRP * 33];
    __shared__ uint32_t wbuf[8][MAX_W32];
    const int pick = blockIdx.y;
    if (pick_phase && pick_phase[pick] != phase) return;   // phase 10: hit/staged split launch (block-uniform)
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float* ar = act + (size_t) pick * ffl;
    for (int i = threadIdx.x; i < ffl; i += 256)
        sa[(i >> 5) * 33 + (i & 31)] = ar[i];
    __syncthreads();
    const char* W = base + (size_t) slot_ids[pick] * stride;
    const float wt = wts[pick];
    float* o = tmp_lat + (size_t) pick * nano::LATENT;
    const int nsub = (ffl / 256) * 16;
    const int nwords = (int) (row_bytes >> 2);
    const int row0 = blockIdx.x * 32 + warp * 4;
#pragma unroll 1
    for (int r = 0; r < 4; ++r) {
        const int row = row0 + r;
        if (row >= nano::LATENT) break;
        const uint32_t* wsrc = reinterpret_cast<const uint32_t*>(W + (size_t) row * row_bytes);
        for (int wi = lane; wi < nwords; wi += 32) wbuf[warp][wi] = __ldg(wsrc + wi);
        __syncwarp();
        float acc = 0.f;
        const uint8_t* wbytes = reinterpret_cast<const uint8_t*>(wbuf[warp]);
        for (int sb = lane; sb < nsub; sb += 32) {
            const int blk_idx = sb >> 4, is = sb & 15;
            const int half = is >> 3, j = (is >> 1) & 3, s = is & 1;
            const int shift = 2 * j;
            const uint8_t* blk = wbytes + blk_idx * 84;
            uint16_t uh, um;
            memcpy(&uh, blk + 80, 2);
            memcpy(&um, blk + 82, 2);
            const float d = __half2float(__ushort_as_half(uh)), mn = __half2float(__ushort_as_half(um));
            const uint8_t scv = blk[is];
            const float dl = d * (float) (scv & 0xF), ml = mn * (float) (scv >> 4);
            const uint8_t* qq = blk + 16 + half * 32 + s * 16;
            const int elem_off = blk_idx * 256 + half * 128 + j * 32 + s * 16;
            const float* xx = sa + (elem_off >> 5) * 33 + (elem_off & 16);
#pragma unroll
            for (int l = 0; l < 16; ++l)
                acc = fmaf(dl * (float) ((qq[l] >> shift) & 3) - ml, xx[l], acc);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
        if (lane == 0) o[row] = wt * acc;
    }
}

// Deterministic slot-order reduction: lat_part[t][i] = sum_{k=0..TOPK-1} tmp_lat[t][k][i]
__global__ void k_sum_lat(const float* __restrict__ tmp_lat, float* __restrict__ lat_part, int T) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * nano::LATENT) return;
    const int t = idx / nano::LATENT, i = idx % nano::LATENT;
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < TOPK; ++k) s += tmp_lat[((size_t) t * TOPK + k) * nano::LATENT + i];
    lat_part[idx] = s;
}

// Phase 15 Wave 6B: fused k_sum_lat_cpu + k_rmsnorm_lat_q8 in 1 block x 768 threads!
// Merges GPU hits (tmp_lat) + zero-copy mapped CPU misses (cpu_tmp_lat), RMSNorms with routed_norm,
// and writes Q8_1 split twin directly into xq_tq/xq_td (eliminates 28 launches & nt.lat DRAM round-trip!).
__global__ void __launch_bounds__(768) k_sum_rmsnorm_lat_q8(
    const float* __restrict__ tmp_lat, const float* __restrict__ cpu_tmp_lat, NanoCpuMap cm,
    const float* __restrict__ w, float eps, int8_t* __restrict__ tq, float* __restrict__ td) {
    __shared__ float red[24];
    const int tid = threadIdx.x;   // 0..767
    const int warp = tid >> 5, lane = tid & 31;
    float xi = 0.f;
#pragma unroll
    for (int k = 0; k < TOPK; ++k) {
        const int ci = cm.cpu_idx[k];
        xi += (ci >= 0) ? cpu_tmp_lat[(size_t) ci * nano::LATENT + tid]
                        : tmp_lat[(size_t) k * nano::LATENT + tid];
    }
    float ss = xi * xi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        ss = lane < 24 ? red[lane] : 0.f;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        if (lane == 0) red[0] = rsqrtf(ss / (float) nano::LATENT + eps);
    }
    __syncthreads();
    const float v = xi * red[0] * w[tid];
    float amax = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    const float d = amax / 127.0f;
    tq[tid] = amax == 0.0f ? 0 : (int8_t) roundf(v / d);
    if (lane == 0) td[warp] = __half2float(__float2half(d));
}

// Phase 13 Stage 2: exact k = 0..TOPK-1 deterministic reduction merging GPU hits (tmp_lat[k])
// and CPU-computed misses (cpu_tmp_lat[cm.cpu_idx[k]]) taking NanoCpuMap by value (zero H2D).
__global__ void k_sum_lat_cpu(const float* __restrict__ tmp_lat, const float* __restrict__ cpu_tmp_lat,
                              NanoCpuMap cm, float* __restrict__ lat_out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nano::LATENT) return;
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < TOPK; ++k) {
        const int ci = cm.cpu_idx[k];
        s += (ci >= 0) ? cpu_tmp_lat[(size_t) ci * nano::LATENT + i]
                       : tmp_lat[(size_t) k * nano::LATENT + i];
    }
    lat_out[i] = s;
}

// FNX_ROUTE_COUNT's tallies, in the engine's layout ([decode | prompt][layer][expert])
__global__ void k_tally(unsigned* __restrict__ cnt, const int* __restrict__ ids, int T, int l, int prompt) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < T * TOPK) atomicAdd(&cnt[((size_t) prompt * NL + l) * NEXP + ids[i]], 1u);
}

// GPU-side HOSTRING FP32 all-reduce across NCARD=2 via mapped pinned host memory.
// Volatile stores/loads bypass Pascal L1/L2 for PCIe coherence, __threadfence_system()
// orders mailbox writes before the flag store. Handles 1 or 2 buffers (so MoE lat_part
// and shared-expert down fuse into one all-reduce).
// Phase 10: the mailbox copies run as float4, one thread per float4, 1024 threads. The
// original scalar loop (256 threads, lanes striding 256 floats) made every warp access
// hit 32 separate PCIe transactions; on the PCIe x1 riser card that priced one all-reduce
// at ~0.9 ms (measured). Vector lanes move 512 contiguous bytes per warp instruction
// instead. The arithmetic is unchanged — dst[i] = src[i] + peer[i], element by element —
// so results are bit-identical. Sizes not divisible by 4 keep the scalar path.
__global__ void __launch_bounds__(1024) k_nano_allreduce_f32(
    const float* __restrict__ src1, float* __restrict__ dst1, int n1,
    const float* __restrict__ src2, float* __restrict__ dst2, int n2,
    float* __restrict__ my_mbox, const float* __restrict__ peer_mbox,
    unsigned* __restrict__ my_flag, const unsigned* __restrict__ peer_flag,
    unsigned* __restrict__ err, unsigned tag) {
    const int tid = threadIdx.x;
    const int nt = blockDim.x;
    volatile float* vm = my_mbox;
    const bool vec = ((n1 | n2) & 3) == 0;
    if (vec) {
        // volatile float4 has no assignment operator in CUDA's vector types, so the wide
        // mailbox traffic goes through the cache-volatile intrinsics instead: __stwt
        // (write-through store) out, __ldcv (volatile-cache load) back in.
        float4* vm4 = (float4*) my_mbox;
        const float4* s41 = (const float4*) src1;
        const float4* s42 = (const float4*) src2;
        const int m1 = n1 >> 2, m2 = n2 >> 2;
        for (int j = tid; j < m1; j += nt) __stwt(&vm4[j], s41[j]);
        for (int j = tid; j < m2; j += nt) __stwt(&vm4[m1 + j], s42[j]);
    } else {
        for (int i = tid; i < n1; i += nt) vm[i] = src1[i];
        for (int i = tid; i < n2; i += nt) vm[n1 + i] = src2[i];
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        *(volatile unsigned*) my_flag = tag;
        const long long t0 = clock64();
        while (*(const volatile unsigned*) peer_flag != tag) {
            if (*(const volatile unsigned*) err) break;
            if (clock64() - t0 > 40000000000LL) {   // ~30s timeout guard
                *(volatile unsigned*) err = 1u;
                __threadfence_system();
                break;
            }
        }
    }
    __syncthreads();
    if (*(const volatile unsigned*) err) return;
    const volatile float* vp = peer_mbox;
    if (vec) {
        const float4* vp4 = (const float4*) peer_mbox;
        const float4* s41 = (const float4*) src1;
        const float4* s42 = (const float4*) src2;
        float4* d41 = (float4*) dst1;
        float4* d42 = (float4*) dst2;
        const int m1 = n1 >> 2, m2 = n2 >> 2;
        for (int j = tid; j < m1; j += nt) {
            const float4 a = s41[j];
            const float4 b = __ldcv(&vp4[j]);
            float4 r;
            r.x = a.x + b.x; r.y = a.y + b.y; r.z = a.z + b.z; r.w = a.w + b.w;
            d41[j] = r;
        }
        for (int j = tid; j < m2; j += nt) {
            const float4 a = s42[j];
            const float4 b = __ldcv(&vp4[m1 + j]);
            float4 r;
            r.x = a.x + b.x; r.y = a.y + b.y; r.z = a.z + b.z; r.w = a.w + b.w;
            d42[j] = r;
        }
    } else {
        for (int i = tid; i < n1; i += nt) dst1[i] = src1[i] + vp[i];
        for (int i = tid; i < n2; i += nt) dst2[i] = src2[i] + vp[n1 + i];
    }
}

// ------------------------------------------------------------ cross-card plumbing

// Fast abortable atomic spin-barrier (sub-microsecond latency vs 30us CV wakeup on Windows).
struct Barrier {
    std::atomic<int> arrived{0};
    std::atomic<int> gen{0};
    int need = 1;
    std::atomic<bool> abort{false};
    void init(int k) {
        need = k;
        arrived.store(0, std::memory_order_relaxed);
        gen.store(0, std::memory_order_relaxed);
        abort.store(false, std::memory_order_relaxed);
    }
    void wait() {
        if (abort.load(std::memory_order_acquire)) fail("another card failed");
        const int g = gen.load(std::memory_order_acquire);
        if (arrived.fetch_add(1, std::memory_order_acq_rel) + 1 == need) {
            arrived.store(0, std::memory_order_relaxed);
            gen.store(g + 1, std::memory_order_release);
        } else {
            int spins = 0;
            while (gen.load(std::memory_order_acquire) == g) {
                if (abort.load(std::memory_order_acquire)) fail("another card failed");
                if (++spins > 4000) std::this_thread::yield();
            }
        }
        if (abort.load(std::memory_order_acquire)) fail("another card failed");
    }
    void trip() { abort.store(true, std::memory_order_release); }
};

struct TierMiss {
    int e = 0;               // expert id in layer l
    int vslot = 0;           // destination Tier 1 VRAM slot
    int rslot = -1;          // source Tier 2 RAM slot (-1 if Tier 3 file)
    int promote_rslot = -1;  // Tier 2 RAM slot to populate on Tier 3 miss (-1 if none)
    int file_slot = -1;      // index in NanoShared::file_buf when rslot < 0 and promote_rslot < 0
};

// Shared per-chunk state across card threads
struct NanoShared {
    Barrier bar;
    int pick_slot[NANO_MAXROWS * TOPK];
    int pick_phase[NANO_MAXROWS * TOPK];   // per pick: 0 = already in a VRAM slot, 1 = staged by this layer's DMA
    TierMiss misses[NEXP];
    int n_misses = 0;
    std::vector<uint8_t> file_buf;   // scratch for non-promoted file misses: [n_file][NCARD][slot_bytes]
    int isel[QSA_TOP_K];
    unsigned final_ar_tag = 0;
};

// Single-threaded direct positioned reader for Tier 3 GGUF shard misses (avoids dual-thread
// MapViewOfFile 32 KiB page-fault amplification and back-and-forth up/down HDD seeks).
struct ShardReader {
    std::vector<std::string> paths;
#ifdef _WIN32
    std::vector<HANDLE> handles;
#else
    std::vector<int> fds;
#endif
    std::vector<uint8_t> raw;

    ~ShardReader() { close(); }

    void close() {
#ifdef _WIN32
        for (HANDLE h : handles)
            if (h && h != INVALID_HANDLE_VALUE) CloseHandle(h);
        handles.clear();
#else
        for (int fd : fds)
            if (fd >= 0) ::close(fd);
        fds.clear();
#endif
        paths.clear();
    }

    void ensure(const Gguf& g) {
        const int ns = g.shards();
        if ((int) paths.size() == ns) {
            bool same = true;
            for (int i = 0; i < ns; ++i)
                if (paths[(size_t) i] != g.shard_path(i)) { same = false; break; }
            if (same) return;
        }
        close();
        paths.resize((size_t) ns);
#ifdef _WIN32
        handles.assign((size_t) ns, INVALID_HANDLE_VALUE);
        for (int i = 0; i < ns; ++i) {
            paths[(size_t) i] = g.shard_path(i);
            handles[(size_t) i] = CreateFileA(paths[(size_t) i].c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                                              OPEN_EXISTING, FILE_FLAG_RANDOM_ACCESS, nullptr);
        }
#else
        fds.assign((size_t) ns, -1);
        for (int i = 0; i < ns; ++i) {
            paths[(size_t) i] = g.shard_path(i);
            fds[(size_t) i] = ::open(paths[(size_t) i].c_str(), O_RDONLY);
        }
#endif
    }

    bool read_at(int shard, uint64_t off, uint8_t* dst, size_t n) {
        if (shard < 0 || shard >= (int) paths.size()) return false;
#ifdef _WIN32
        HANDLE h = handles[(size_t) shard];
        if (!h || h == INVALID_HANDLE_VALUE) return false;
        size_t done = 0;
        while (done < n) {
            OVERLAPPED ov{};
            const uint64_t cur = off + done;
            ov.Offset = (DWORD) (cur & 0xffffffffu);
            ov.OffsetHigh = (DWORD) (cur >> 32);
            DWORD got = 0;
            const DWORD want = (DWORD) std::min<size_t>(n - done, 0x7fffffffu);
            if (!ReadFile(h, dst + done, want, &got, &ov) || got == 0) return false;
            done += got;
        }
        return true;
#else
        int fd = fds[(size_t) shard];
        if (fd < 0) return false;
        size_t done = 0;
        while (done < n) {
            const ssize_t got = ::pread(fd, dst + done, n - done, (off_t) (off + done));
            if (got <= 0) return false;
            done += (size_t) got;
        }
        return true;
#endif
    }
};

static ShardReader& tier_shard_reader() {
    static ShardReader r;
    return r;
}

static double g_prof_file_ms = 0.0;
static double g_prof_copy_ms = 0.0;
static double g_prof_dma_ms = 0.0;
static const NanoTierPool* g_used_pool = nullptr;
static std::vector<uint8_t> g_used_ever;

template <typename F>
void on_cards_trunk(const std::vector<CardBuf*>& cb, NanoShared& sh, NanoAllReduce* ar, F&& f) {
    const int nc = (int) cb.size();
    sh.bar.init(nc);
    std::vector<std::exception_ptr> errs(nc);
    auto run = [&](int c) {
        try {
            cudaSetDevice(cb[c]->dev);
            f(c);
        } catch (...) {
            errs[c] = std::current_exception();
            sh.bar.trip();
            if (ar && ar->err) *(volatile unsigned*) ar->err = 1u;
        }
    };
    std::vector<std::thread> th;
    for (int c = 1; c < nc; ++c) th.emplace_back(run, c);
    run(0);
    for (auto& t : th) t.join();
    for (auto& e : errs)
        if (e) std::rethrow_exception(e);
}

// Cross-card exact fp32 sum for 1 or 2 vectors (n2 == 0 for single vector).
// Default (FNX_NANO_GPU_SUM=1, NCARD==2): GPU-side mapped-host all-reduce (zero CPU syncs).
// Fallback (FNX_NANO_GPU_SUM=0 or NCARD!=2): pinned host sum through fast spin barrier.
void sum_cards_pair(const std::vector<CardBuf*>& cb, NanoShared& sh, int c,
                    float* src1, float* dst1, size_t n1,
                    float* src2, float* dst2, size_t n2,
                    int& turn, unsigned& ar_tag) {
    CardBuf& b = *cb[c];
    NanoTrunk& nt = *b.nano;
    const cudaStream_t st = (cudaStream_t) b.st;
    if (cb.size() == 1) {
        // One card: there is nothing to sum. The pinned-host fallback below would
        // still download both vectors, synchronise the stream and re-upload them
        // unchanged -- 68 PCIe round trips per token that move no information.
        // A device-side copy is exactly what the fallback computes (dst := src),
        // so this is bit-identical and keeps stream ordering.
        if (dst1 != src1 && n1) ck2(cudaMemcpyAsync(dst1, src1, n1 * sizeof(float), cudaMemcpyDeviceToDevice, st), "sum 1-card copy 1");
        if (dst2 != src2 && n2) ck2(cudaMemcpyAsync(dst2, src2, n2 * sizeof(float), cudaMemcpyDeviceToDevice, st), "sum 1-card copy 2");
        ++turn;
        return;
    }
    if (nano_flags().gpu_sum && nt.ar) {
        NanoAllReduce& ar = *nt.ar;
        const unsigned tag = ++ar_tag;
        const int slot = (int) (tag & 1u);
        const int peer = 1 - c;
        k_nano_allreduce_f32<<<1, 1024, 0, st>>>(
            src1, dst1, (int) n1, src2, dst2, (int) n2,
            ar.mbox[slot][c], ar.mbox[slot][peer],
            ar.flag_ptr(slot, c), ar.flag_ptr(slot, peer),
            ar.err, tag);
        ++turn;
        return;
    }
    const size_t tot = n1 + n2;
    float* pin = nt.pin[turn & 1];
    ck2(cudaMemcpyAsync(pin, src1, n1 * sizeof(float), cudaMemcpyDeviceToHost, st), "sum download 1");
    if (n2) ck2(cudaMemcpyAsync(pin + n1, src2, n2 * sizeof(float), cudaMemcpyDeviceToHost, st), "sum download 2");
    ck2(cudaStreamSynchronize(st), "sum download sync");
    sh.bar.wait();
    if (c == 0) {
        for (int c2 = 1; c2 < (int) cb.size(); ++c2) {
            const float* o = cb[c2]->nano->pin[turn & 1];
            for (size_t i = 0; i < tot; ++i) pin[i] += o[i];
        }
    }
    sh.bar.wait();
    const float* total_pin = cb[0]->nano->pin[turn & 1];
    ck2(cudaMemcpyAsync(dst1, total_pin, n1 * sizeof(float), cudaMemcpyHostToDevice, st), "sum upload 1");
    if (n2) ck2(cudaMemcpyAsync(dst2, total_pin + n1, n2 * sizeof(float), cudaMemcpyHostToDevice, st), "sum upload 2");
    ++turn;
}

void matvec_q(CardBuf& b, NanoTrunk& nt, const DW& w, float* out, int T, const char* what) {
    if (!w.s.q) fail(std::string(what) + " is not in the Q8_0 split layout");
    q8s_gemv(w.s, w.n_out, w.n_in, nt.xq, out, w.n_out, T, b.st);
}

void matvec(CardBuf& b, NanoTrunk& nt, const DW& w, const float* in, float* out, int T, const char* what) {
    if (!w.s.q) fail(std::string(what) + " is not in the Q8_0 split layout");
    quantize_q8_1(in, nt.xq, w.n_in, T, b.st);
    q8s_gemv(w.s, w.n_out, w.n_in, nt.xq, out, w.n_out, T, b.st);
}

void dbg_r0(CardBuf& b, NanoTrunk& nt, const char* what, int l) {
    if (!nano_flags().dbg) return;
    float hv[4];
    ck2(cudaMemcpyAsync(hv, nt.R, 4 * sizeof(float), cudaMemcpyDeviceToHost, (cudaStream_t) b.st), "dbg R0");
    ck2(cudaStreamSynchronize((cudaStream_t) b.st), "dbg R0 sync");
    std::fprintf(stderr, "dbg: layer %d %s R0: %.4g %.4g %.4g %.4g\n", l, what, hv[0], hv[1], hv[2], hv[3]);
}

void dbg_at(CardBuf& b, const char* what, int l) {
    if (!nano_flags().dbg) return;
    std::fprintf(stderr, "dbg: layer %d %s\n", l, what);
    ck2(cudaStreamSynchronize((cudaStream_t) b.st), what);
}

void chk_dw(const DW& w, const char* what) {
    if (!w.s.q) fail(std::string(what) + " is not in the Q8_0 split layout");
}

}  // namespace

// ------------------------------------------------------------ ensure / zero / pieces

void nano_trunk_ensure(const Model& m, CardBuf& b, const CardW& w, int max_ctx, bool is_card0) {
    if (b.nano) return;
    if (max_ctx > NANO_MAX_CTX) fail("the plain trunk's caches are sized to NANO_MAX_CTX");
    NanoTrunk nt{};
    nt.max_ctx = max_ctx;
    nt.rows = (int) env_int("FNX_NANO_PF_ROWS", MAXT);
    if (nt.rows < MAXT) nt.rows = MAXT;
    if (nt.rows > NANO_SCORES_ROWS) nt.rows = NANO_SCORES_ROWS;   // the DSA scores cover a whole chunk
    const int rows = nt.rows, nk = w.nk, nv = (int) w.vheads.size();
    nt.conv_local = nk * HS + nano::GDP_HH * nk * HS + nano::GDP_HH * nv * nano::GDP_VHS;
    for (int l = 0; l < NL; ++l) {
        const LayerW& L = w.L[l];
        const std::string at = "blk." + std::to_string(l) + " ";
        chk_dw(L.wq, (at + "attn_q").c_str()), chk_dw(L.wk, (at + "attn_k").c_str()), chk_dw(L.wv, (at + "attn_v").c_str()),
            chk_dw(L.wo, (at + "attn_output").c_str());
        if (nano::is_dsa_block(l)) {
            chk_dw(L.idx_qb, (at + "indexer attn_q_b").c_str()), chk_dw(L.idx_k, (at + "indexer attn_k").c_str()),
                chk_dw(L.idx_proj, (at + "indexer proj").c_str());
        } else {
            chk_dw(L.attn_gate, (at + "attn_gate").c_str()), chk_dw(L.ssm_alpha, (at + "ssm_alpha").c_str()),
                chk_dw(L.ssm_beta, (at + "ssm_beta").c_str());
        }
        if (nano::is_attn_only_block(l)) continue;
        if (nano::is_dense_block(l)) {
            chk_dw(L.ffn_up, (at + "ffn_up").c_str()), chk_dw(L.ffn_down, (at + "ffn_down").c_str());
        } else {
            if (!L.gate_inp && !L.gate_inp_f16) fail(at + "ffn_gate_inp missing");
            if (L.gu_e.ep || L.down_e.ep)
                fail(at + "experts are not all in VRAM: run the plain trunk with FNX_ARENA=0 and FNX_EXPERT_RAM_GIB=off");
            if (!L.gu_e.p || !L.down_e.p) fail(at + "expert weights missing");
            chk_dw(L.latent_down, (at + "ffn_latent_down").c_str()), chk_dw(L.latent_up, (at + "ffn_latent_up").c_str()),
                chk_dw(L.sh_gu, (at + "ffn_up_shexp").c_str()), chk_dw(L.sh_down, (at + "ffn_down_shexp").c_str());
        }
    }
    chk_dw(w.out, "output");
    if (m.nano_tier) {
        if (!m.nano_pool || m.nano_pool->n_slots < MAXT * TOPK)
            fail("nano tier: Model::nano_pool missing or under-sized");
        nt.tier = true;
        const size_t sb = m.nano_pool->slot_bytes;
        for (int i = 0; i < 2; ++i) {
            nt.stage_pin[i] = halloc2<uint8_t>((size_t) NANO_STAGE_PIN_SLOTS * sb);
            ck2(cudaEventCreateWithFlags(&nt.stage_ev[i], cudaEventDisableTiming), "stage event");
            own([ev = nt.stage_ev[i]] { cudaEventDestroy(ev); });
            nt.pin_pick_slots[i] = halloc2<int>((size_t) rows * TOPK);
            nt.pin_pick_phase[i] = halloc2<int>((size_t) rows * TOPK);
            ck2(cudaEventCreateWithFlags(&nt.pick_ev[i], cudaEventDisableTiming), "pick event");
            own([ev = nt.pick_ev[i]] { cudaEventDestroy(ev); });
        }
        nt.pick_slots = dalloc2<int>((size_t) rows * TOPK);
        nt.pick_phase = dalloc2<int>((size_t) rows * TOPK);
        if (is_card0) {
            const unsigned map_flags = cudaHostAllocPortable | cudaHostAllocMapped;
            nt.pin_ids = halloc2<int>((size_t) rows * TOPK, map_flags);
            ck2(cudaEventCreateWithFlags(&nt.route_ev, cudaEventDisableTiming), "route event");
            own([ev = nt.route_ev] { cudaEventDestroy(ev); });
            if (NCARD == 1) {
                nt.pin_wts = halloc2<float>(TOPK, map_flags);
                nt.pin_lat = halloc2<float>(nano::LATENT, map_flags);
                nt.cpu_tmp_lat = dalloc2<float>((size_t) TOPK * nano::LATENT);
                nt.pick_cpu = dalloc2<int>(TOPK);
                nt.hit_slots = dalloc2<int>((size_t) 2 * TOPK);
                nt.hit_picks = nt.hit_slots + TOPK;
                for (int i = 0; i < 2; ++i) {
                    nt.pin_cpu_tmp_lat[i] = halloc2<float>((size_t) TOPK * nano::LATENT, map_flags);
                    nt.pin_pick_cpu[i] = halloc2<int>(TOPK);
                    nt.pin_hit_slots[i] = halloc2<int>((size_t) 2 * TOPK);
                    nt.pin_hit_picks[i] = nt.pin_hit_slots[i] + TOPK;
                    ck2(cudaEventCreateWithFlags(&nt.cpu_lat_ev[i], cudaEventDisableTiming), "cpu lat event");
                    own([ev = nt.cpu_lat_ev[i]] { cudaEventDestroy(ev); });
                }
                ck2(cudaEventCreateWithFlags(&nt.promo_ev, cudaEventDisableTiming), "promo event");
                own([ev = nt.promo_ev] { cudaEventDestroy(ev); });
                nt.in_promo_q.assign((size_t) NL * NEXP, 0u);
                if (nano_flags().cpu_miss > 0) {
                    nano_cpu::pool().ensure(nano_flags().cpu_threads);
                    std::fprintf(stderr, "fnx: Nano CPU miss exec: mode=%d (%s, avx2=%d), threads=%d, promo=%d (min_freq=%d, max_miss=%d, batch=%d, ratio=%.2f), steal=%d\n",
                                 nano_flags().cpu_miss, nano_flags().cpu_miss == 2 ? "Q8_0" : "FP32",
                                 nano_cpu::tables().avx2_ok ? 1 : 0, nano_cpu::pool().nt,
                                 nano_flags().cpu_promo, nano_flags().cpu_promo_min, nano_flags().cpu_promo_max_miss,
                                 nano_flags().cpu_promo_batch, nano_flags().cpu_promo_ratio, nano_flags().cpu_steal);
                }
            }
        }
    }
    nt.pin_isel = halloc2<int>(QSA_TOP_K);
    nt.pin_bv = halloc2<float>(MAXT);
    nt.pin_bi = halloc2<int>(MAXT);
    nt.R = dalloc2<float>((size_t) rows * D);
    nt.x = dalloc2<float>((size_t) rows * N);
    nt.y = dalloc2<float>((size_t) rows * N);
    nt.xs = dalloc2<float>((size_t) rows * N);
    nt.emb = dalloc2<float>((size_t) rows * N);
    const size_t xq_bytes = (size_t) rows * q8_1_bytes(FFD);
    nt.xq = dalloc2<uint8_t>(xq_bytes);
    nt.xq_tq = dalloc2<int8_t>((size_t) rows * FFD);
    nt.xq_td = dalloc2<float>((size_t) rows * (FFD / 32));
    q8_twin(nt.xq, xq_bytes, nt.xq_tq, nt.xq_td);
    own([p = (const void*) nt.xq] { q8_untwin(p); });
    const size_t xq_xs_bytes = q8_1_bytes(N);
    nt.xq_xs = dalloc2<uint8_t>(xq_xs_bytes);
    nt.xq_xs_tq = dalloc2<int8_t>(N);
    nt.xq_xs_td = dalloc2<float>(N / 32);
    q8_twin(nt.xq_xs, xq_xs_bytes, nt.xq_xs_tq, nt.xq_xs_td);
    own([p = (const void*) nt.xq_xs] { q8_untwin(p); });
    nt.part = dalloc2<float>((size_t) rows * N);
    nt.qbuf = dalloc2<float>((size_t) rows * nk * HS);
    nt.kbuf = dalloc2<float>((size_t) rows * nano::GDP_HH * nk * HS);
    nt.vbuf = dalloc2<float>((size_t) rows * nano::GDP_HH * nv * nano::GDP_VHS);
    nt.gbuf = dalloc2<float>((size_t) rows * nano::GDP_HH * nk);
    nt.bsig = dalloc2<float>((size_t) rows * nano::GDP_HH * nk);
    nt.abuf = dalloc2<float>((size_t) rows * nk);
    nt.bbuf = dalloc2<float>((size_t) rows * nano::GDP_HH * nk);
    nt.gatebuf = dalloc2<float>((size_t) rows * nk * nano::GDP_VHS);
    nt.rawbuf = dalloc2<float>((size_t) rows * NQH * HD);
    nt.inner = dalloc2<float>((size_t) rows * nk * nano::GDP_VHS);
    nt.dq = nt.rawbuf;   // the DSA path reuses the raw output's buffer for q (disjoint in time)
    nt.dkvc = dalloc2<float>((size_t) rows * 2 * HD);
    nt.kidx = dalloc2<float>((size_t) rows * QSA_KEY);
    nt.kidx2 = dalloc2<float>((size_t) rows * N);
    nt.qidx = dalloc2<float>((size_t) rows * QSA_HEADS * QSA_KEY);
    nt.widx = dalloc2<float>((size_t) rows * QSA_HEADS);
    nt.iscores = dalloc2<float>((size_t) max_ctx);
    nt.isel = dalloc2<int>((size_t) QSA_TOP_K);
    nt.scores = dalloc2<float>((size_t) rows * NQH * max_ctx);
    nt.lat = dalloc2<float>((size_t) rows * nano::LATENT);
    nt.lat_part = dalloc2<float>((size_t) rows * nano::LATENT);
    nt.tmp_lat = dalloc2<float>((size_t) rows * TOPK * nano::LATENT);
    nt.logits = dalloc2<float>((size_t) rows * NEXP);
    nt.ids = dalloc2<int>((size_t) rows * TOPK);
    nt.wts = dalloc2<float>((size_t) rows * TOPK);
    nt.act = dalloc2<float>((size_t) rows * TOPK * FF_CARD_MAX);
    nt.sh_act = dalloc2<float>((size_t) rows * FF_CARD_MAX);
    nt.ffnbuf = dalloc2<float>((size_t) rows * FFD);
    nt.gdp_state = dalloc2<float>((size_t) nano::NGDP * nk * nano::GDP_VHS * HS);
    nt.conv_state = dalloc2<float>((size_t) NL * nt.conv_local * (nano::CONV_K - 1));
    nt.dsa_kc = dalloc2<float>((size_t) NANO_DSA_LAYERS * max_ctx * HD);
    nt.dsa_vc = dalloc2<float>((size_t) NANO_DSA_LAYERS * max_ctx * HD);
    nt.dsa_ik = dalloc2<float>((size_t) NANO_DSA_LAYERS * max_ctx * QSA_KEY);
    for (int i = 0; i < 2; ++i)
        nt.pin[i] = halloc2<float>(NANO_PIN_FLOATS);
    if (is_card0 && NCARD == 2) {
        NanoAllReduce* ar = new NanoAllReduce();
        own([ar] { delete ar; });
        const unsigned flags = cudaHostAllocPortable | cudaHostAllocMapped;
        for (int s = 0; s < 2; ++s)
            for (int c2 = 0; c2 < NCARD; ++c2) {
                ar->mbox[s][c2] = halloc2<float>(NANO_PIN_FLOATS, flags);
                std::memset(ar->mbox[s][c2], 0, (size_t) NANO_PIN_FLOATS * sizeof(float));
            }
        ar->flag_buf = halloc2<unsigned>(2 * NCARD * 16, flags);
        std::memset(ar->flag_buf, 0, (size_t) 2 * NCARD * 16 * sizeof(unsigned));
        ar->err = halloc2<unsigned>(1, flags);
        *ar->err = 0u;
        nt.ar = ar;
    }
    // the conv channel map: local channel -> the global channel whose conv row it uses
    {
        std::vector<int> map(nt.conv_local);
        int o = 0;
        for (int i = 0; i < nk * HS; ++i) map[o++] = w.k0 * HS + i;
        for (int s = 0; s < nano::GDP_HH; ++s)
            for (int hk = 0; hk < nk; ++hk)
                for (int d = 0; d < HS; ++d) map[o++] = N + (s * NKH + w.k0 + hk) * HS + d;
        for (int s = 0; s < nano::GDP_HH; ++s)
            for (int vi = 0; vi < nv; ++vi)
                for (int d = 0; d < nano::GDP_VHS; ++d) map[o++] = N + NKH * HS * nano::GDP_HH + (s * NVH + w.vheads[vi]) * nano::GDP_VHS + d;
        int* dm = dalloc2<int>(nt.conv_local);
        ck2(cudaMemcpy(dm, map.data(), map.size() * sizeof(int), cudaMemcpyHostToDevice), "conv map upload");
        nt.conv_map = dm;
    }
    b.nano = new NanoTrunk(nt);
    own([p = b.nano] { delete p; });
    nano_trunk_zero(b, w);
    if (is_card0) {
        size_t fr = 0, tot = 0;
        if (cudaMemGetInfo(&fr, &tot) == cudaSuccess)
            std::fprintf(stderr, "fnx: nano trunk: card 0: %zu MiB free after trunk init (rows=%d)\n", fr >> 20, rows);
    }
}

void nano_trunk_zero(CardBuf& b, const CardW& w) {
    NanoTrunk& nt = *b.nano;
    const cudaStream_t st = (cudaStream_t) b.st;
    const int nk = w.nk;
    ck2(cudaMemsetAsync(nt.gdp_state, 0, (size_t) nano::NGDP * nk * nano::GDP_VHS * HS * sizeof(float), st), "zero gdp state");
    ck2(cudaMemsetAsync(nt.conv_state, 0, (size_t) NL * nt.conv_local * (nano::CONV_K - 1) * sizeof(float), st), "zero conv state");
    ck2(cudaMemsetAsync(nt.dsa_kc, 0, (size_t) NANO_DSA_LAYERS * nt.max_ctx * HD * sizeof(float), st), "zero dsa k");
    ck2(cudaMemsetAsync(nt.dsa_vc, 0, (size_t) NANO_DSA_LAYERS * nt.max_ctx * HD * sizeof(float), st), "zero dsa v");
    ck2(cudaMemsetAsync(nt.dsa_ik, 0, (size_t) NANO_DSA_LAYERS * nt.max_ctx * QSA_KEY * sizeof(float), st), "zero dsa ik");
    ck2(cudaStreamSynchronize(st), "zero sync");
}

std::vector<std::pair<char*, size_t>> nano_trunk_pieces(CardBuf& b, const CardW& w, bool kv) {
    NanoTrunk& nt = *b.nano;
    const int nk = w.nk;
    std::vector<std::pair<char*, size_t>> out;
    out.push_back({(char*) nt.gdp_state, (size_t) nano::NGDP * nk * nano::GDP_VHS * HS * sizeof(float)});
    out.push_back({(char*) nt.conv_state, (size_t) NL * nt.conv_local * (nano::CONV_K - 1) * sizeof(float)});
    if (kv) {
        out.push_back({(char*) nt.dsa_kc, (size_t) NANO_DSA_LAYERS * nt.max_ctx * HD * sizeof(float)});
        out.push_back({(char*) nt.dsa_vc, (size_t) NANO_DSA_LAYERS * nt.max_ctx * HD * sizeof(float)});
        out.push_back({(char*) nt.dsa_ik, (size_t) NANO_DSA_LAYERS * nt.max_ctx * QSA_KEY * sizeof(float)});
    }
    return out;
}

namespace {

// ------------------------------------------------------------ the layers, a card at a time

struct NanoCtx {
    const Model& m;
    std::vector<CardBuf*>& cb;
    NanoShared& sh;
    int pos0;
    bool prompt;
    int turn = 0;
    unsigned ar_tag = 0;
};

static double ms_now(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

// Phase 15 non-blocking CUDA event micro-profiler (FNX_NANO_PROF=2):
// Zero cudaStreamSynchronize inside the layer loop so CPU-GPU overlap is completely preserved!
enum Prof2Cat {
    P2_HC_MOE = 0, P2_ROUTE_GEMV, P2_ROUTE_TOPK, P2_LAT_DOWN, P2_ROUTE_D2H,
    P2_HC_ATTN_R, P2_GDP_QUANT, P2_GDP_QKV, P2_GDP_AB, P2_GDP_GATE, P2_GDP_PRE,
    P2_GDP_DELTA, P2_GDP_POST, P2_GDP_WO,
    P2_DSA_QKV, P2_DSA_CORE, P2_DSA_WO,
    P2_SUM_A, P2_HC_ATTN_W, P2_HC_FFN_R,
    P2_DENSE_UP, P2_DENSE_DN,
    P2_SH_UP, P2_SH_DN,
    P2_EXP_UP, P2_EXP_DN, P2_CPU_H2D_SUM, P2_MOE_POST,
    P2_HC_FFN_W, P2_HEAD, P2_NCAT
};
static const char* kP2Names[P2_NCAT] = {
    "hc_moe_r", "route_gemv", "route_topk", "lat_down", "route_d2h",
    "hc_attn_r", "gdp_quant", "gdp_qkv", "gdp_ab", "gdp_gate", "gdp_pre",
    "gdp_delta", "gdp_post", "gdp_wo",
    "dsa_qkv", "dsa_core", "dsa_wo",
    "sum_a", "hc_attn_w", "hc_ffn_r",
    "dense_up", "dense_dn",
    "sh_up", "sh_dn",
    "exp_up", "exp_dn", "cpu_h2d_sum", "moe_post",
    "hc_ffn_w", "head"
};
struct NanoProf2 {
    static constexpr int MAX_EV = 1536;
    cudaEvent_t ev[MAX_EV] = {};
    bool init = false;
    int ne = 0;
    struct Span { int cat; int a; int b; };
    Span spans[MAX_EV];
    int ns = 0;
    int tok_start_ev = -1, tok_end_ev = -1;
    // Per-layer CPU-GPU overlap tracking
    int cur_route_ev = -1;
    struct Ovl { int ev_r; int ev_f; double cpu_ms; int n_cpu; };
    Ovl ovls[NL];
    int novl = 0;
    // Cumulative stats (also snapshot at 64 tok for warm2 delta)
    double cat_ms[P2_NCAT] = {};
    double cat_ms64[P2_NCAT] = {};
    double gpu_tot_ms = 0, gpu_tot_ms64 = 0;
    double wall_ms = 0, wall_ms64 = 0;
    double wait_route_ms = 0, wait_route_ms64 = 0;
    double cpu_run_ms = 0, cpu_run_ms64 = 0;
    double shadow_ms = 0, shadow_ms64 = 0;
    double exposed_ms = 0, exposed_ms64 = 0;
    double gap_h2d_ms = 0, gap_h2d_ms64 = 0;
    long n_layers_exposed = 0, n_layers_exposed64 = 0;
    long long sp_elems = 0, sp_zero_elems = 0;
    long long sp_blk32 = 0, sp_zero_blk32 = 0;
    long long sp_blk16 = 0, sp_zero_blk16 = 0;
    long long sp_blk8 = 0, sp_zero_blk8 = 0;
    long toks = 0;

    void ensure() {
        if (init) return;
        for (int i = 0; i < MAX_EV; ++i) ck2(cudaEventCreate(&ev[i]), "p2 ev");
        init = true;
    }
    void begin_tok(cudaStream_t st) {
        ensure();
        ne = 0; ns = 0; novl = 0; cur_route_ev = -1;
        tok_start_ev = rec(st);
    }
    int rec(cudaStream_t st) {
        if (ne >= MAX_EV) return ne - 1;
        const int id = ne++;
        ck2(cudaEventRecord(ev[id], st), "p2 rec");
        return id;
    }
    void span(int cat, int a, int b) {
        if (ns < MAX_EV && a >= 0 && b >= 0) spans[ns++] = {cat, a, b};
    }
    void end_tok(cudaStream_t st, double tok_wall_ms) {
        tok_end_ev = rec(st);
        ck2(cudaStreamSynchronize(st), "p2 sync");
        float dt = 0.f;
        for (int i = 0; i < ns; ++i) {
            cudaEventElapsedTime(&dt, ev[spans[i].a], ev[spans[i].b]);
            cat_ms[spans[i].cat] += (double) dt;
        }
        cudaEventElapsedTime(&dt, ev[tok_start_ev], ev[tok_end_ev]);
        gpu_tot_ms += (double) dt;
        wall_ms += tok_wall_ms;
        for (int i = 0; i < novl; ++i) {
            float sh = 0.f;
            if (ovls[i].ev_r >= 0 && ovls[i].ev_f >= 0) {
                cudaEventElapsedTime(&sh, ev[ovls[i].ev_r], ev[ovls[i].ev_f]);
            }
            shadow_ms += (double) sh;
            if (ovls[i].cpu_ms > (double) sh) {
                exposed_ms += (ovls[i].cpu_ms - (double) sh);
                ++n_layers_exposed;
            }
        }
        ++toks;
        if (toks == 64) {
            std::memcpy(cat_ms64, cat_ms, sizeof(cat_ms));
            gpu_tot_ms64 = gpu_tot_ms; wall_ms64 = wall_ms;
            wait_route_ms64 = wait_route_ms; cpu_run_ms64 = cpu_run_ms;
            shadow_ms64 = shadow_ms; exposed_ms64 = exposed_ms;
            n_layers_exposed64 = n_layers_exposed;
        }
        if (toks == 64 || toks == 128) {
            const bool w2 = (toks == 128);
            const double inv = 1.0 / 64.0;
            double sum_cats = 0.0;
            std::fprintf(stderr, "nano prof2 (%s 64 tok, ms/tok): wall=%.2f gpu_span=%.2f | wait_route=%.2f cpu_run=%.2f gpu_shadow=%.2f cpu_exposed=%.2f (exp_layers=%.1f/tok)\n",
                         w2 ? "warm2" : "cold",
                         (w2 ? (wall_ms - wall_ms64) : wall_ms) * inv,
                         (w2 ? (gpu_tot_ms - gpu_tot_ms64) : gpu_tot_ms) * inv,
                         (w2 ? (wait_route_ms - wait_route_ms64) : wait_route_ms) * inv,
                         (w2 ? (cpu_run_ms - cpu_run_ms64) : cpu_run_ms) * inv,
                         (w2 ? (shadow_ms - shadow_ms64) : shadow_ms) * inv,
                         (w2 ? (exposed_ms - exposed_ms64) : exposed_ms) * inv,
                         (double) (w2 ? (n_layers_exposed - n_layers_exposed64) : n_layers_exposed) * inv);
            std::fprintf(stderr, "nano prof2 cats (%s):", w2 ? "warm2" : "cold");
            for (int c = 0; c < P2_NCAT; ++c) {
                const double v = (w2 ? (cat_ms[c] - cat_ms64[c]) : cat_ms[c]) * inv;
                sum_cats += v;
                std::fprintf(stderr, " %s=%.2f", kP2Names[c], v);
            }
            std::fprintf(stderr, " | sum_cats=%.2f\n", sum_cats);
            if (sp_elems > 0) {
                std::fprintf(stderr, "nano prof2 sparsity (cpu acts): zero_elem=%.2f%% zero_blk8=%.2f%% zero_blk16=%.2f%% zero_blk32=%.2f%%\n",
                             100.0 * (double) sp_zero_elems / (double) sp_elems,
                             100.0 * (double) sp_zero_blk8 / (double) sp_blk8,
                             100.0 * (double) sp_zero_blk16 / (double) sp_blk16,
                             100.0 * (double) sp_zero_blk32 / (double) sp_blk32);
            }
        }
    }
};
static NanoProf2& prof2_state() { static NanoProf2 p; return p; }

// Phase 17 opt-in non-blocking prefill profiler (FNX_NANO_PF_PROF=1):
// Zero cudaStreamSynchronize inside layers; measures GPU stage/layer times, st2 DMA time,
// exposed DMA wait on st, host planning/file/DSA-indexer times, and expert locality stats.
enum PfProfCat {
    PFP_EMB = 0, PFP_HC, PFP_ROUTE,
    PFP_GDP_QKV, PFP_GDP_CORE, PFP_GDP_WO,
    PFP_DSA_QKV, PFP_DSA_ATTN, PFP_DSA_IDX, PFP_DSA_WO,
    PFP_DENSE, PFP_SH_EXP,
    PFP_EXP_HIT, PFP_DMA_WAIT, PFP_EXP_STG, PFP_MOE_POST,
    PFP_DMA_ST2, PFP_NCAT
};
static const char* kPfpNames[PFP_NCAT] = {
    "emb", "hc", "route",
    "gdp_qkv", "gdp_core", "gdp_wo",
    "dsa_qkv", "dsa_attn", "dsa_idx", "dsa_wo",
    "dense", "sh_exp",
    "exp_hit", "dma_wait", "exp_stg", "moe_post",
    "dma_st2"
};
struct NanoPfProf {
    static constexpr int MAX_EV = 2048;
    cudaEvent_t ev[MAX_EV] = {};
    bool init = false;
    int ne = 0;
    struct Span { int cat; int a; int b; };
    Span spans[MAX_EV];
    int ns = 0;
    int l_ev0[NL], l_ev1[NL];
    int chk_ev0 = -1, chk_ev1 = -1;

    // Accumulators across one nano_prefill() call
    double cat_ms[PFP_NCAT] = {};
    double layer_ms[NL] = {};
    double gpu_tot_ms = 0.0, wall_tot_ms = 0.0;
    double host_emb_ms = 0.0, host_route_wait_ms = 0.0, host_plan_ms = 0.0;
    double host_file_ms = 0.0, host_copy_ms = 0.0, host_dsa_idx_ms = 0.0;
    double cpu_exp_ms = 0.0;
    long chunks = 0, tokens = 0;
    long long exp_picks = 0, exp_uniq = 0, exp_hit_picks = 0, exp_hit_uniq = 0;
    long long exp_staged = 0, exp_ram_hits = 0, exp_file_misses = 0, exp_staged_bytes = 0;
    long long exp_moe_calls = 0;
    long long mult_hist[5] = {};   // [0]:1, [1]:2-3, [2]:4-7, [3]:8-15, [4]:16+
    std::chrono::steady_clock::time_point pf_t0;

    void ensure() {
        if (init) return;
        for (int i = 0; i < MAX_EV; ++i) ck2(cudaEventCreate(&ev[i]), "pfp ev");
        init = true;
    }
    void begin_prefill() {
        ensure();
        std::memset(cat_ms, 0, sizeof(cat_ms));
        std::memset(layer_ms, 0, sizeof(layer_ms));
        gpu_tot_ms = wall_tot_ms = 0.0;
        host_emb_ms = host_route_wait_ms = host_plan_ms = 0.0;
        host_file_ms = host_copy_ms = host_dsa_idx_ms = cpu_exp_ms = 0.0;
        chunks = tokens = 0;
        exp_picks = exp_uniq = exp_hit_picks = exp_hit_uniq = 0;
        exp_staged = exp_ram_hits = exp_file_misses = exp_staged_bytes = exp_moe_calls = 0;
        std::memset(mult_hist, 0, sizeof(mult_hist));
        pf_t0 = std::chrono::steady_clock::now();
    }
    void begin_chunk(cudaStream_t st) {
        ensure();
        ne = 0; ns = 0;
        for (int l = 0; l < NL; ++l) l_ev0[l] = l_ev1[l] = -1;
        chk_ev0 = rec(st);
    }
    int rec(cudaStream_t st) {
        if (ne >= MAX_EV) return -1;
        const int id = ne++;
        ck2(cudaEventRecord(ev[id], st), "pfp rec");
        return id;
    }
    void span(int cat, int a, int b) {
        if (ns < MAX_EV && a >= 0 && b >= 0) spans[ns++] = {cat, a, b};
    }
    void end_chunk(cudaStream_t st, cudaStream_t st2, double chunk_wall_ms, int T) {
        chk_ev1 = rec(st);
        ck2(cudaStreamSynchronize(st), "pfp sync st");
        ck2(cudaStreamSynchronize(st2), "pfp sync st2");
        float dt = 0.f;
        for (int i = 0; i < ns; ++i) {
            cudaEventElapsedTime(&dt, ev[spans[i].a], ev[spans[i].b]);
            cat_ms[spans[i].cat] += (double) dt;
        }
        for (int l = 0; l < NL; ++l) {
            if (l_ev0[l] >= 0 && l_ev1[l] >= 0) {
                cudaEventElapsedTime(&dt, ev[l_ev0[l]], ev[l_ev1[l]]);
                layer_ms[l] += (double) dt;
            }
        }
        if (chk_ev0 >= 0 && chk_ev1 >= 0) {
            cudaEventElapsedTime(&dt, ev[chk_ev0], ev[chk_ev1]);
            gpu_tot_ms += (double) dt;
        }
        wall_tot_ms += chunk_wall_ms;
        ++chunks;
        tokens += T;
    }
    void end_prefill(int total_n) {
        const double tot_ms = ms_now(pf_t0);
        const double tps = tot_ms > 0.0 ? (double) total_n / (tot_ms * 1e-3) : 0.0;
        double sum_st = 0.0;
        for (int c = 0; c < PFP_DMA_ST2; ++c) sum_st += cat_ms[c];
        std::fprintf(stderr, "nano pf_prof summary: tokens=%d chunks=%ld wall=%.1f ms (%.2f tok/s) gpu_span=%.1f ms sum_st=%.1f ms\n",
                     total_n, chunks, tot_ms, tps, gpu_tot_ms, sum_st);
        std::fprintf(stderr, "nano pf_prof stages (ms):");
        for (int c = 0; c < PFP_NCAT; ++c)
            std::fprintf(stderr, " %s=%.1f", kPfpNames[c], cat_ms[c]);
        std::fprintf(stderr, " | cpu_exp=%.1f host_emb=%.1f host_rwait=%.1f host_plan=%.1f host_file=%.1f host_copy=%.1f host_dsa_idx=%.1f\n",
                     cpu_exp_ms, host_emb_ms, host_route_wait_ms, host_plan_ms, host_file_ms, host_copy_ms, host_dsa_idx_ms);
        double lt_dense = 0, lt_aonly = 0, lt_gdp_moe = 0, lt_dsa_moe = 0;
        for (int l = 0; l < NL; ++l) {
            if (nano::is_dense_block(l)) lt_dense += layer_ms[l];
            else if (nano::is_attn_only_block(l)) lt_aonly += layer_ms[l];
            else if (nano::is_dsa_block(l)) lt_dsa_moe += layer_ms[l];
            else lt_gdp_moe += layer_ms[l];
        }
        std::fprintf(stderr, "nano pf_prof layer_types (ms): dense4=%.1f (%.2f/L) aonly8=%.1f (%.2f/L) gdp_moe20=%.1f (%.2f/L) dsa_moe8=%.1f (%.2f/L)\n",
                     lt_dense, lt_dense / 4.0, lt_aonly, lt_aonly / 8.0, lt_gdp_moe, lt_gdp_moe / 20.0, lt_dsa_moe, lt_dsa_moe / 8.0);
        std::fprintf(stderr, "nano pf_prof layers (ms):");
        for (int l = 0; l < NL; ++l) std::fprintf(stderr, " L%d=%.1f", l, layer_ms[l]);
        std::fprintf(stderr, "\n");
        if (exp_moe_calls > 0) {
            const double avg_u = (double) exp_uniq / (double) exp_moe_calls;
            const double reuse = exp_uniq > 0 ? (double) exp_picks / (double) exp_uniq : 0.0;
            const double hit_p = exp_picks > 0 ? 100.0 * (double) exp_hit_picks / (double) exp_picks : 0.0;
            const double hit_u = exp_uniq > 0 ? 100.0 * (double) exp_hit_uniq / (double) exp_uniq : 0.0;
            const double stg_mib = (double) exp_staged_bytes / 1048576.0;
            const double stg_mb_tok = total_n > 0 ? stg_mib / (double) total_n : 0.0;
            std::fprintf(stderr, "nano pf_prof experts: picks=%lld uniq=%lld (avg=%.1f/L/chk, reuse=%.2fx) vram_hit_picks=%.1f%% vram_hit_uniq=%.1f%% staged=%lld (ram=%lld file=%lld, %.1f MiB, %.1f MiB/tok) mult[1:%lld 2-3:%lld 4-7:%lld 8-15:%lld 16+:%lld]\n",
                         exp_picks, exp_uniq, avg_u, reuse, hit_p, hit_u,
                         exp_staged, exp_ram_hits, exp_file_misses, stg_mib, stg_mb_tok,
                         mult_hist[0], mult_hist[1], mult_hist[2], mult_hist[3], mult_hist[4]);
        }
    }
};
static NanoPfProf& pf_prof_state() { static NanoPfProf p; return p; }

void gdp_layer(NanoCtx& X, const LayerW& L, const CardW& w, int c, int l, int gdp_ord, int T) {
    CardBuf& b = *X.cb[c];
    NanoTrunk& nt = *b.nano;
    const cudaStream_t st = (cudaStream_t) b.st;
    const int nk = w.nk, nv = (int) w.vheads.size();
    const bool p2 = nano_flags().prof2 && !X.prompt && c == 0;
    const bool pfp = nano_flags().pf_prof && X.prompt && c == 0;
    auto& P2 = prof2_state();
    auto& PFP = pf_prof_state();
    // T == 1 decode: nt.xq was already quantized by fused k_hc_moe_attn_read_q8 / k_hc_read_q8!
    int e0 = p2 ? P2.rec(st) : -1;
    int pf0 = pfp ? PFP.rec(st) : -1;
    if (T > 1) quantize_q8_1(nt.x, nt.xq, N, T, b.st);
    int e1 = p2 ? P2.rec(st) : -1;
    if (p2 && T > 1) P2.span(P2_GDP_QUANT, e0, e1);
    int e4 = -1;
    if (T == 1) {
        // Phase 15 Wave 4A: fuse ALL 6 GDP projections (q+k+v+gate+alpha+beta = 18,528 rows) into ONE launch!
        NanoQ8Segs6 g{};
        g.q[0] = L.wq.s.q;        g.d[0] = L.wq.s.d;        g.out[0] = nt.qbuf;    g.end[0] = L.wq.n_out;
        g.q[1] = L.wk.s.q;        g.d[1] = L.wk.s.d;        g.out[1] = nt.kbuf;    g.end[1] = g.end[0] + L.wk.n_out;
        g.q[2] = L.wv.s.q;        g.d[2] = L.wv.s.d;        g.out[2] = nt.vbuf;    g.end[2] = g.end[1] + L.wv.n_out;
        g.q[3] = L.attn_gate.s.q; g.d[3] = L.attn_gate.s.d; g.out[3] = nt.gatebuf; g.end[3] = g.end[2] + L.attn_gate.n_out;
        g.q[4] = L.ssm_alpha.s.q; g.d[4] = L.ssm_alpha.s.d; g.out[4] = nt.abuf;    g.end[4] = g.end[3] + L.ssm_alpha.n_out;
        g.q[5] = L.ssm_beta.s.q;  g.d[5] = L.ssm_beta.s.d;  g.out[5] = nt.bbuf;    g.end[5] = g.end[4] + L.ssm_beta.n_out;
        const int tot_r = g.end[5];
        k_q8s_segs6_t1<4, 128><<<(tot_r + 15) / 16, 128, 0, st>>>(g, tot_r, N, nt.xq_tq, nt.xq_td);
        e4 = p2 ? P2.rec(st) : -1;
        if (p2) P2.span(P2_GDP_QKV, e1, e4);
    } else {
        const int qkv_rows = L.wq.n_out + L.wk.n_out + L.wv.n_out;
        if (qkv_rows >= 8192) {
            const Q8S ws[3] = {L.wq.s, L.wk.s, L.wv.s};
            const int rs[3] = {L.wq.n_out, L.wk.n_out, L.wv.n_out};
            float* const outs[3] = {nt.qbuf, nt.kbuf, nt.vbuf};
            q8s_gemv_segs(ws, rs, outs, rs, 3, N, nt.xq, T, b.st);
        } else {
            matvec_q(b, nt, L.wq, nt.qbuf, T, "attn_q");
            matvec_q(b, nt, L.wk, nt.kbuf, T, "attn_k");
            matvec_q(b, nt, L.wv, nt.vbuf, T, "attn_v");
        }
        int e2 = p2 ? P2.rec(st) : -1;
        if (p2) P2.span(P2_GDP_QKV, e1, e2);
        matvec_q(b, nt, L.ssm_alpha, nt.abuf, T, "ssm_alpha");
        matvec_q(b, nt, L.ssm_beta, nt.bbuf, T, "ssm_beta");
        int e3 = p2 ? P2.rec(st) : -1;
        if (p2) P2.span(P2_GDP_AB, e2, e3);
        matvec_q(b, nt, L.attn_gate, nt.gatebuf, T, "attn_gate");
        e4 = p2 ? P2.rec(st) : -1;
        if (p2) P2.span(P2_GDP_GATE, e3, e4);
    }
    int pf1 = pfp ? PFP.rec(st) : -1;
    if (pfp) PFP.span(PFP_GDP_QKV, pf0, pf1);
    const int nloc = nt.conv_local;
    if (T == 1) {
        k_gdp_pre_fused<<<(nloc + 127) / 128, 128, 0, st>>>(
            nt.abuf, nt.bbuf, L.ssm_a, L.dt_bias, nt.gbuf, nt.bsig,
            nt.qbuf, nt.kbuf, nt.vbuf,
            nt.conv_state + (size_t) l * nloc * (nano::CONV_K - 1), L.conv, nt.conv_map,
            w.k0, nk, nv);
    } else {
        k_gdp_gb<<<(T * nano::GDP_HH * nk + 255) / 256, 256, 0, st>>>(nt.abuf, nt.bbuf, L.ssm_a, L.dt_bias, nt.gbuf, nt.bsig, T, w.k0, nk);
        k_conv<<<(nloc + 255) / 256, 256, 0, st>>>(nt.qbuf, nt.kbuf, nt.vbuf,
                                                   nt.conv_state + (size_t) l * nloc * (nano::CONV_K - 1), L.conv, nt.conv_map, nk * HS,
                                                   nano::GDP_HH * nk * HS, nano::GDP_HH * nv * nano::GDP_VHS, T);
        k_l2norm128<<<T * nk, HS, 0, st>>>(nt.qbuf, T * nk, 1e-6f);
        k_l2norm128<<<T * nano::GDP_HH * nk, HS, 0, st>>>(nt.kbuf, T * nano::GDP_HH * nk, 1e-6f);
    }
    int e5 = p2 ? P2.rec(st) : -1;
    if (p2) P2.span(P2_GDP_PRE, e4, e5);
    float* const S_layer = nt.gdp_state + (size_t) gdp_ord * nk * nano::GDP_VHS * HS;
    k_delta<<<dim3(nk, 4), 128, 0, st>>>(nt.qbuf, nt.kbuf, nt.vbuf, nt.gbuf, nt.bsig, S_layer, nt.rawbuf, T, nk, nv);
    int e6 = p2 ? P2.rec(st) : -1;
    if (p2) P2.span(P2_GDP_DELTA, e5, e6);
    if (const char* dp = nano_flags().dump_raw) {
        if (c == 0) {
            static std::FILE* df = std::fopen(dp, "ab");
            if (df) {
                std::vector<float> row((size_t) nk * HS);
                ck2(cudaMemcpyAsync(row.data(), nt.rawbuf + (size_t) (T - 1) * nk * HS,
                                    (size_t) nk * HS * sizeof(float), cudaMemcpyDeviceToHost, st), "dumpraw d2h");
                ck2(cudaStreamSynchronize(st), "dumpraw sync");
                std::fwrite(row.data(), sizeof(float), row.size(), df);
                std::fflush(df);
            }
        }
    }
    if (T == 1) {
        k_gdp_gate_q8<<<nk, 64, 0, st>>>(nt.rawbuf, nt.gatebuf, L.ssm_norm, nt.xq_tq, nt.xq_td, w.k0, nk, X.m.eps);
    } else {
        k_gdp_gate<<<T * nk, 64, 0, st>>>(nt.rawbuf, nt.gatebuf, L.ssm_norm, nt.inner, T, w.k0, nk, X.m.eps);
    }
    if (const char* dp = nano_flags().dump_state) {
        if (l == nano_flags().dump_state_l) {
            char path[1024];
            std::snprintf(path, sizeof path, "%s%d", dp, c);
            std::FILE* df = std::fopen(path, "ab");
            if (df) {
                const size_t n = (size_t) nk * nano::GDP_VHS * HS;
                std::vector<float> buf(n);
                ck2(cudaMemcpyAsync(buf.data(), S_layer,
                                    n * sizeof(float), cudaMemcpyDeviceToHost, st), "dumpstate d2h");
                ck2(cudaStreamSynchronize(st), "dumpstate sync");
                std::fwrite(buf.data(), sizeof(float), n, df);
                std::fclose(df);
            }
        }
    }
    if (T > 1) quantize_q8_1(nt.inner, nt.xq, L.wo.n_in, T, b.st);
    int e7 = p2 ? P2.rec(st) : -1;
    if (p2) P2.span(P2_GDP_POST, e6, e7);
    int pf2 = pfp ? PFP.rec(st) : -1;
    if (pfp) PFP.span(PFP_GDP_CORE, pf1, pf2);
    if (T == 1)
        k_q8s_single_t1<2, false, 128><<<(L.wo.n_out + 7) / 8, 128, 0, st>>>(
            L.wo.s.q, L.wo.s.d, L.wo.n_out, L.wo.n_in, nt.xq_tq, nt.xq_td, (NCARD == 1) ? nt.y : nt.part, nullptr);
    else
        matvec_q(b, nt, L.wo, (NCARD == 1) ? nt.y : nt.part, T, "attn_output");
    int e8 = p2 ? P2.rec(st) : -1;
    if (p2) P2.span(P2_GDP_WO, e7, e8);
    int pf3 = pfp ? PFP.rec(st) : -1;
    if (pfp) PFP.span(PFP_GDP_WO, pf2, pf3);
}

void dsa_layer(NanoCtx& X, const LayerW& L, const CardW& w, int c, int l, int ord, int T) {
    CardBuf& b = *X.cb[c];
    NanoTrunk& nt = *b.nano;
    const cudaStream_t st = (cudaStream_t) b.st;
    const bool p2 = nano_flags().prof2 && !X.prompt && c == 0;
    const bool pfp = nano_flags().pf_prof && X.prompt && c == 0;
    auto& P2 = prof2_state();
    auto& PFP = pf_prof_state();
    float* KC = nt.dsa_kc + (size_t) ord * nt.max_ctx * HD;
    float* VC = nt.dsa_vc + (size_t) ord * nt.max_ctx * HD;
    float* IK = nt.dsa_ik + (size_t) ord * nt.max_ctx * QSA_KEY;
    // T == 1 decode: nt.xq was already quantized by fused HC read! Fuse wq+wk+wv+idx_k (+idx_proj) into 1 launch!
    const int nkv = X.pos0 + T, nq = w.nq;
    int de0 = p2 ? P2.rec(st) : -1;
    int pfd0 = pfp ? PFP.rec(st) : -1;
    if (T == 1) {
        NanoQ8Segs6 g{};
        g.q[0] = L.wq.s.q;    g.d[0] = L.wq.s.d;    g.out[0] = nt.dq;          g.end[0] = L.wq.n_out;
        g.q[1] = L.wk.s.q;    g.d[1] = L.wk.s.d;    g.out[1] = nt.dkvc;        g.end[1] = g.end[0] + L.wk.n_out;
        g.q[2] = L.wv.s.q;    g.d[2] = L.wv.s.d;    g.out[2] = nt.dkvc + HD;   g.end[2] = g.end[1] + L.wv.n_out;
        g.q[3] = L.idx_k.s.q; g.d[3] = L.idx_k.s.d; g.out[3] = nt.kidx;        g.end[3] = g.end[2] + L.idx_k.n_out;
        if (nkv > QSA_TOP_K) {
            g.q[4] = L.idx_proj.s.q; g.d[4] = L.idx_proj.s.d; g.out[4] = nt.widx; g.end[4] = g.end[3] + L.idx_proj.n_out;
        } else {
            g.q[4] = g.q[3]; g.d[4] = g.d[3]; g.out[4] = g.out[3]; g.end[4] = g.end[3];
        }
        g.q[5] = g.q[4]; g.d[5] = g.d[4]; g.out[5] = g.out[4]; g.end[5] = g.end[4];
        const int tot_r = g.end[5];
        k_q8s_segs6_t1<2, 128><<<(tot_r + 7) / 8, 128, 0, st>>>(g, tot_r, N, nt.xq_tq, nt.xq_td);
    } else {
        quantize_q8_1(nt.x, nt.xq, N, T, b.st);
        matvec_q(b, nt, L.wq, nt.dq, T, "attn_q");
        matvec_q(b, nt, L.wk, nt.dkvc, T, "attn_k");
        matvec_q(b, nt, L.wv, nt.dkvc + (size_t) T * HD, T, "attn_v");
        matvec_q(b, nt, L.idx_k, nt.kidx, T, "indexer attn_k");
        if (nkv > QSA_TOP_K) matvec_q(b, nt, L.idx_proj, nt.widx, T, "indexer proj");
    }
    int de1 = p2 ? P2.rec(st) : -1;
    if (p2) P2.span(P2_DSA_QKV, de0, de1);
    int pfd1 = pfp ? PFP.rec(st) : -1;
    if (pfp) PFP.span(PFP_DSA_QKV, pfd0, pfd1);
    const bool fast_dsa_t1 = (T == 1 && nkv <= QSA_TOP_K);
    if (fast_dsa_t1) {
        k_dsa_store_ln_t1<<<1, HD, 0, st>>>(nt.dkvc, nt.kidx, L.idx_kn, L.idx_kn_b, KC, VC, IK, X.pos0, X.m.eps_ln);
        k_dsa_flash_q8_t1<<<nq, HD, 0, st>>>(nt.dq, KC, VC, nt.xq_tq, nt.xq_td, X.pos0);
    } else {
        k_layernorm<<<T, 256, 0, st>>>(nt.kidx, L.idx_kn, L.idx_kn_b, QSA_KEY, X.m.eps_ln, T);
        k_dsa_store<<<(T * HD + 255) / 256, 256, 0, st>>>(nt.dkvc, nt.kidx, KC, VC, IK, T, X.pos0, nt.max_ctx);
        k_dsa_scores<<<T * nq, 256, 0, st>>>(nt.dq, KC, nt.scores, T, nkv, nt.max_ctx, nq);
        if (nkv <= QSA_TOP_K) {
            k_dsa_attn<<<T * nq, HD, 0, st>>>(nt.scores, VC, nullptr, nt.rawbuf, T, X.pos0, nt.max_ctx, 0, false, nq);
            int pfd2 = pfp ? PFP.rec(st) : -1;
            if (pfp) PFP.span(PFP_DSA_ATTN, pfd1, pfd2);
        } else {
            int pfd_sc = pfp ? PFP.rec(st) : -1;
            if (pfp) PFP.span(PFP_DSA_ATTN, pfd1, pfd_sc);
            ck2(cudaMemcpyAsync(nt.kidx2, nt.x, (size_t) T * N * sizeof(float), cudaMemcpyDeviceToDevice, st), "indexer q input");
            k_layernorm<<<T, 256, 0, st>>>(nt.kidx2, L.idx_qn, L.idx_qn_b, N, X.m.eps_ln, T);
            matvec(b, nt, L.idx_qb, nt.kidx2, nt.qidx, T, "indexer attn_q_b");
            k_scale<<<(size_t) (T * QSA_HEADS + 255) / 256, 256, 0, st>>>(nt.widx, (size_t) T * QSA_HEADS,
                                                                           1.f / sqrtf((float) (QSA_KEY * QSA_HEADS)));
            const auto tidx0 = pfp ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            for (int t = 0; t < T; ++t) {
                const int pos = X.pos0 + t;
                k_idx_scores<<<64, 256, 0, st>>>(nt.qidx + (size_t) t * QSA_HEADS * QSA_KEY, nt.widx + (size_t) t * QSA_HEADS, IK,
                                                 nt.iscores, pos + 1);
                if (c == 0) {
                    std::vector<float> hs(pos + 1);
                    ck2(cudaMemcpyAsync(hs.data(), nt.iscores, (pos + 1) * sizeof(float), cudaMemcpyDeviceToHost, st), "indexer scores");
                    ck2(cudaStreamSynchronize(st), "indexer scores sync");
                    std::vector<int> idx(pos + 1);
                    for (int j = 0; j <= pos; ++j) idx[j] = j;
                    std::nth_element(idx.begin(), idx.begin() + QSA_TOP_K, idx.end(),
                                     [&](int a2, int b2) { return hs[a2] > hs[b2]; });
                    idx.resize(QSA_TOP_K);
                    std::sort(idx.begin(), idx.end(), [&](int a2, int b2) { return hs[a2] > hs[b2]; });
                    std::memcpy(X.sh.isel, idx.data(), QSA_TOP_K * sizeof(int));
                }
                X.sh.bar.wait();
                std::memcpy(nt.pin_isel, X.sh.isel, QSA_TOP_K * sizeof(int));
                ck2(cudaMemcpyAsync(nt.isel, nt.pin_isel, QSA_TOP_K * sizeof(int), cudaMemcpyHostToDevice, st), "indexer picks upload");
                k_dsa_attn<<<nq, HD, 0, st>>>(nt.scores + (size_t) t * NQH * nt.max_ctx, VC, nt.isel, nt.rawbuf + (size_t) t * nq * HD,
                                              1, 0, nt.max_ctx, QSA_TOP_K, true, nq);
            }
            if (pfp) PFP.host_dsa_idx_ms += ms_now(tidx0);
            int pfd_id = pfp ? PFP.rec(st) : -1;
            if (pfp) PFP.span(PFP_DSA_IDX, pfd_sc, pfd_id);
        }
    }
    int de2 = p2 ? P2.rec(st) : -1;
    if (p2) P2.span(P2_DSA_CORE, de1, de2);
    int pfd_wo0 = pfp ? PFP.rec(st) : -1;
    if (T == 1) {
        if (!fast_dsa_t1) quantize_q8_1(nt.rawbuf, nt.xq, L.wo.n_in, 1, b.st);
        k_q8s_single_t1<2, false, 128><<<(L.wo.n_out + 7) / 8, 128, 0, st>>>(
            L.wo.s.q, L.wo.s.d, L.wo.n_out, L.wo.n_in, nt.xq_tq, nt.xq_td, (NCARD == 1) ? nt.y : nt.part, nullptr);
    } else {
        matvec(b, nt, L.wo, nt.rawbuf, (NCARD == 1) ? nt.y : nt.part, T, "attn_output");
    }
    int de3 = p2 ? P2.rec(st) : -1;
    if (p2) P2.span(P2_DSA_WO, de2, de3);
    int pfd_wo1 = pfp ? PFP.rec(st) : -1;
    if (pfp) PFP.span(PFP_DSA_WO, pfd_wo0, pfd_wo1);
}

static inline bool use_cpu_miss_layer(const NanoTrunk& nt, const LayerW& L, bool prompt, int c, int T) {
    return NCARD == 1 && c == 0 && nt.tier && !prompt && T == 1 &&
           nano_flags().cpu_miss > 0 && nano_cpu::tables().avx2_ok &&
           L.gu_e.type == T_MXFP4 && L.down_e.type == T_MXFP4;
}

static void demote_slru_prot(NanoTierPool& tp, uint32_t cur_s) {
    while (tp.lru_cnt[2] > tp.prot_cap) {
        int best = -1;
        uint16_t best_f = 65535;
        int checked = 0;
        for (int s = tp.lru_tail[2]; s >= 0 && checked < 8; s = tp.lru_prev[(size_t) s]) {
            if (tp.pin_stamp[(size_t) s] == cur_s) continue;
            const int o = tp.owner[(size_t) s];
            const uint16_t f = o >= 0 ? tp.g_freq[(size_t) o] : 0;
            if (best < 0 || f < best_f) {
                best = s;
                best_f = f;
                if (f == 0) break;
            }
            ++checked;
        }
        if (best < 0) break;
        tp.lru_remove(best);
        tp.lru_push_mru(1, best);
    }
}

static void finalize_promo(NanoTrunk& nt, NanoTierPool& tp, uint32_t cur_s) {
    if (!nt.promo_in_flight) return;
    const auto pol = tp.evict_policy;
    for (int i = 0; i < nt.promo_cnt; ++i) {
        const int s = nt.promo_vslots[i];
        const int gid = nt.promo_gids[i];
        tp.owner[(size_t) s] = gid;
        tp.slot_of[(size_t) gid] = s;
        if (pol == NanoTierPool::EvictPolicy::CLOCK || pol == NanoTierPool::EvictPolicy::CLOCK0) {
            tp.ref[(size_t) s] = 1;
        } else if (pol == NanoTierPool::EvictPolicy::PIN_LRU) {
            tp.lru_push_mru(1, s);
        } else if (pol == NanoTierPool::EvictPolicy::TINYLFU_SLRU) {
            if (tp.g_freq[(size_t) gid] >= 2 && tp.prot_cap > 0) {
                tp.lru_push_mru(2, s);
                demote_slru_prot(tp, cur_s);
            } else {
                tp.lru_push_mru(1, s);
            }
        }
        nt.promo_vslots[i] = -1;
        nt.promo_gids[i] = -1;
    }
    nt.promo_cnt = 0;
    nt.promo_in_flight = false;
}

// Dynamic 3-tier cache planner (card 0) + parallel pinned async H2D stager (all cards):
// - Card 0 waits on route_ev (ids D2H finished while GPU runs latent_down + shared expert),
//   runs 2-bit CLOCK over Model::nano_pool's global VRAM slots, and plans Tier 2 RAM hits /
//   Tier 3 file promotions.
// - All cards then stage any misses in parallel via double-buffered pinned host memory on b.st2
//   (waiting on b.fork from previous MoE layer's k_exp_down, joining b.st via b.join).
void resolve_picks_dynamic(NanoCtx& X, const LayerW& L, const CardW& w, int c, int l, int T) {
    CardBuf& b = *X.cb[c];
    NanoTrunk& nt = *b.nano;
    const cudaStream_t st = (cudaStream_t) b.st;
    const cudaStream_t st2 = (cudaStream_t) b.st2;
    NanoTierPool& tp = *X.m.nano_pool;
    const int npicks = T * TOPK;
    const bool pfp = nano_flags().pf_prof && X.prompt && c == 0;
    auto& PFP = pf_prof_state();

    if (c == 0) {
        if (nt.promo_in_flight) {
            ck2(cudaEventSynchronize(nt.promo_ev), "promo drain sync");
            finalize_promo(nt, tp, tp.cur_stamp);
        }
        const auto trw0 = pfp ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        ck2(cudaEventSynchronize(nt.route_ev), "route ids sync");
        if (pfp) PFP.host_route_wait_ms += ms_now(trw0);
        const auto tpl0 = pfp ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        const int* ids = nt.pin_ids;
        int e_cnt[NEXP] = {};
        int uniq[NEXP];
        int nu = 0;
        for (int p = 0; p < npicks; ++p) {
            const int e = ids[p];
            if (e_cnt[e]++ == 0) uniq[nu++] = e;
        }
        // Pin all hits in this layer first so misses cannot evict them
        const uint32_t stamp = ++tp.cur_stamp;
        if (stamp == 0) {
            std::fill(tp.pin_stamp.begin(), tp.pin_stamp.end(), 0u);
            std::fill(tp.ram_pin_stamp.begin(), tp.ram_pin_stamp.end(), 0u);
            tp.cur_stamp = 1;
        }
        const uint32_t cur_s = tp.cur_stamp;
        long hits = 0;
        for (int p = 0; p < npicks; ++p)
            if (tp.slot_of[(size_t) l * NEXP + ids[p]] >= 0) ++hits;

        if (g_used_pool != &tp) {
            g_used_pool = &tp;
            g_used_ever.assign((size_t) NL * NEXP, 0u);
        }
        const auto pol = tp.evict_policy;
        auto is_hdd_protected = [&](int o) -> bool {
            return tp.ram_slots > 0 && o >= 0 && g_used_ever[(size_t) o] && tp.ram_slot_of[(size_t) o] < 0;
        };
        auto demote_prot_if_needed = [&]() {
            while (tp.lru_cnt[2] > tp.prot_cap) {
                int best = -1;
                uint16_t best_f = 65535;
                int checked = 0;
                for (int s = tp.lru_tail[2]; s >= 0 && checked < 8; s = tp.lru_prev[(size_t) s]) {
                    if (tp.pin_stamp[(size_t) s] == cur_s) continue;
                    const int o = tp.owner[(size_t) s];
                    const uint16_t f = o >= 0 ? tp.g_freq[(size_t) o] : 0;
                    if (best < 0 || f < best_f) {
                        best = s;
                        best_f = f;
                        if (f == 0) break;
                    }
                    ++checked;
                }
                if (best < 0) break;
                tp.lru_remove(best);
                tp.lru_push_mru(1, best);
            }
        };

        float lrfu_w_add = 1.0f;
        if (!X.prompt && l == 3) {
            ++tp.evict_tok_cnt;
            if (pol == NanoTierPool::EvictPolicy::TINYLFU_SLRU && tp.freq_decay_toks > 0 &&
                tp.evict_tok_cnt % tp.freq_decay_toks == 0) {
                for (uint16_t& f : tp.g_freq) f >>= 1;
            }
            if (pol == NanoTierPool::EvictPolicy::LRFU) {
                ++tp.lrfu_tok_rel;
                if (tp.lrfu_tok_rel >= 128) {
                    const float sd = (float) std::pow(tp.lrfu_lam, (double) tp.lrfu_tok_rel);
                    for (float& v : tp.lrfu_crf) v *= sd;
                    tp.lrfu_tok_rel = 0;
                }
            }
        }
        if (pol == NanoTierPool::EvictPolicy::LRFU) {
            lrfu_w_add = (float) std::pow(1.0 / tp.lrfu_lam, (double) tp.lrfu_tok_rel);
            ++tp.lrfu_step;
        }

        for (int u = 0; u < nu; ++u) {
            const int gid = l * NEXP + uniq[u];
            g_used_ever[(size_t) gid] = 1u;
            if (tp.g_freq[(size_t) gid] < 65535)
                ++tp.g_freq[(size_t) gid];
            if (pol == NanoTierPool::EvictPolicy::LRFU) {
                tp.lrfu_crf[(size_t) gid] += lrfu_w_add;
                tp.lrfu_last[(size_t) gid] = tp.lrfu_step;
            }
            const int s = tp.slot_of[(size_t) gid];
            if (s >= 0) {
                tp.pin_stamp[(size_t) s] = cur_s;
                if (pol == NanoTierPool::EvictPolicy::CLOCK || pol == NanoTierPool::EvictPolicy::CLOCK0) {
                    if (tp.ref[(size_t) s] < 3) ++tp.ref[(size_t) s];
                } else if (pol == NanoTierPool::EvictPolicy::PIN_LRU) {
                    if (tp.q_id[(size_t) s] == 1) {
                        tp.lru_remove(s);
                        tp.lru_push_mru(1, s);
                    }
                } else if (pol == NanoTierPool::EvictPolicy::TINYLFU_SLRU) {
                    if (tp.q_id[(size_t) s] == 2) {
                        tp.lru_remove(s);
                        tp.lru_push_mru(2, s);
                    } else if (tp.q_id[(size_t) s] == 1) {
                        tp.lru_remove(s);
                        tp.lru_push_mru(2, s);
                        demote_prot_if_needed();
                    }
                }
            } else if (tp.ram_slots > 0) {
                const int rs = tp.ram_slot_of[(size_t) gid];
                if (rs >= 0) tp.ram_pin_stamp[(size_t) rs] = cur_s;
            }
        }
        int nm = 0;
        long ram_hits = 0, file_misses = 0;
        const int nslots = tp.n_slots;
        int hand = tp.clock_hand;
        for (int u = 0; u < nu; ++u) {
            const int e = uniq[u];
            const int gid = l * NEXP + e;
            if (tp.slot_of[(size_t) gid] >= 0) continue;
            int victim = -1;
            if (pol == NanoTierPool::EvictPolicy::CLOCK || pol == NanoTierPool::EvictPolicy::CLOCK0) {
                // Tier-cost-aware 2-bit CLOCK (CLOCK: miss_init=1, CLOCK0: miss_init=0)
                if (tp.ram_slots > 0) {
                    const int max_p = 3 * nslots;
                    for (int pr = 0; pr < max_p && victim < 0; ++pr) {
                        if (tp.pin_stamp[(size_t) hand] != cur_s) {
                            const int o = tp.owner[(size_t) hand];
                            if (!is_hdd_protected(o)) {
                                if (tp.ref[(size_t) hand] == 0) {
                                    victim = hand;
                                } else {
                                    --tp.ref[(size_t) hand];
                                }
                            }
                        }
                        if (++hand >= nslots) hand = 0;
                    }
                }
                while (victim < 0) {
                    if (tp.pin_stamp[(size_t) hand] != cur_s) {
                        if (tp.ref[(size_t) hand] == 0) {
                            victim = hand;
                        } else {
                            --tp.ref[(size_t) hand];
                        }
                    }
                    if (++hand >= nslots) hand = 0;
                }
                const int old = tp.owner[(size_t) victim];
                if (old >= 0) tp.slot_of[(size_t) old] = -1;
                tp.owner[(size_t) victim] = gid;
                tp.slot_of[(size_t) gid] = victim;
                tp.pin_stamp[(size_t) victim] = cur_s;
                tp.ref[(size_t) victim] = (pol == NanoTierPool::EvictPolicy::CLOCK0) ? 0 : 1;
            } else if (pol == NanoTierPool::EvictPolicy::PIN_LRU) {
                auto pick_lru = [&](bool respect_hdd) -> int {
                    for (int s = tp.lru_tail[1]; s >= 0; s = tp.lru_prev[(size_t) s]) {
                        if (tp.pin_stamp[(size_t) s] == cur_s) continue;
                        if (respect_hdd && is_hdd_protected(tp.owner[(size_t) s])) continue;
                        return s;
                    }
                    return -1;
                };
                victim = pick_lru(true);
                if (victim < 0) victim = pick_lru(false);
                if (victim < 0) {
                    for (int s = 0; s < nslots; ++s)
                        if (tp.pin_stamp[(size_t) s] != cur_s) { victim = s; break; }
                }
                const int old = tp.owner[(size_t) victim];
                if (old >= 0) tp.slot_of[(size_t) old] = -1;
                const bool was_dyn = (tp.q_id[(size_t) victim] == 1);
                if (was_dyn) tp.lru_remove(victim);
                tp.owner[(size_t) victim] = gid;
                tp.slot_of[(size_t) gid] = victim;
                tp.pin_stamp[(size_t) victim] = cur_s;
                if (was_dyn) tp.lru_push_mru(1, victim);
            } else if (pol == NanoTierPool::EvictPolicy::TINYLFU_SLRU) {
                auto pick_q = [&](uint8_t q, int W, bool respect_hdd) -> int {
                    int best = -1;
                    uint16_t best_f = 65535;
                    int checked = 0;
                    for (int s = tp.lru_tail[q]; s >= 0 && checked < W; s = tp.lru_prev[(size_t) s]) {
                        if (tp.pin_stamp[(size_t) s] == cur_s) continue;
                        const int o = tp.owner[(size_t) s];
                        if (respect_hdd && is_hdd_protected(o)) continue;
                        const uint16_t f = o >= 0 ? tp.g_freq[(size_t) o] : 0;
                        if (best < 0 || f < best_f) {
                            best = s;
                            best_f = f;
                            if (f == 0) break;
                        }
                        ++checked;
                    }
                    return best;
                };
                victim = pick_q(1, 16, true);
                if (victim < 0) victim = pick_q(2, 16, true);
                if (victim < 0) victim = pick_q(1, 16, false);
                if (victim < 0) victim = pick_q(2, 16, false);
                if (victim < 0) {
                    for (int s = 0; s < nslots; ++s)
                        if (tp.pin_stamp[(size_t) s] != cur_s) { victim = s; break; }
                }
                const int old = tp.owner[(size_t) victim];
                if (old >= 0) tp.slot_of[(size_t) old] = -1;
                tp.lru_remove(victim);
                tp.owner[(size_t) victim] = gid;
                tp.slot_of[(size_t) gid] = victim;
                tp.pin_stamp[(size_t) victim] = cur_s;
                if (tp.g_freq[(size_t) gid] >= 2 && tp.prot_cap > 0) {
                    tp.lru_push_mru(2, victim);
                    demote_prot_if_needed();
                } else {
                    tp.lru_push_mru(1, victim);
                }
            } else {   // LRFU
                auto pick_lrfu = [&](bool respect_hdd) -> int {
                    int best = -1;
                    float best_v = 1e38f;
                    uint32_t best_ls = 0xffffffffu;
                    for (int s = 0; s < nslots; ++s) {
                        if (tp.pin_stamp[(size_t) s] == cur_s) continue;
                        const int o = tp.owner[(size_t) s];
                        if (respect_hdd && is_hdd_protected(o)) continue;
                        const float v = o >= 0 ? tp.lrfu_crf[(size_t) o] : -1.0f;
                        const uint32_t ls = o >= 0 ? tp.lrfu_last[(size_t) o] : 0u;
                        if (best < 0 || v < best_v || (v == best_v && ls < best_ls)) {
                            best = s;
                            best_v = v;
                            best_ls = ls;
                        }
                    }
                    return best;
                };
                victim = pick_lrfu(true);
                if (victim < 0) victim = pick_lrfu(false);
                const int old = tp.owner[(size_t) victim];
                if (old >= 0) tp.slot_of[(size_t) old] = -1;
                tp.owner[(size_t) victim] = gid;
                tp.slot_of[(size_t) gid] = victim;
                tp.pin_stamp[(size_t) victim] = cur_s;
            }

            TierMiss tm;
            tm.e = e;
            tm.vslot = victim;
            const int rs = tp.ram_slots > 0 ? tp.ram_slot_of[(size_t) gid] : -1;
            tm.rslot = rs;
            if (rs >= 0) {
                tp.ram_ref[(size_t) rs] = 1;
                ++ram_hits;
            } else {
                ++file_misses;
                if (tp.ram_slots > 0) {
                    // Promote Tier 3 disk miss into Tier 2 RAM via CLOCK (skipping pinned RAM slots)
                    int rv = -1;
                    int rhand = tp.ram_hand;
                    const int max_probe = 2 * tp.ram_slots;
                    for (int pr = 0; pr < max_probe && rv < 0; ++pr) {
                        if (tp.ram_pin_stamp[(size_t) rhand] != cur_s) {
                            if (tp.ram_ref[(size_t) rhand] == 0) rv = rhand;
                            else tp.ram_ref[(size_t) rhand] = 0;
                        }
                        if (++rhand >= tp.ram_slots) rhand = 0;
                    }
                    tp.ram_hand = rhand;
                    if (rv >= 0) {
                        const int rold = tp.ram_owner[(size_t) rv];
                        if (rold >= 0) tp.ram_slot_of[(size_t) rold] = -1;
                        tp.ram_owner[(size_t) rv] = gid;
                        tp.ram_slot_of[(size_t) gid] = rv;
                        tp.ram_ref[(size_t) rv] = 1;
                        tp.ram_pin_stamp[(size_t) rv] = cur_s;
                        tm.promote_rslot = rv;
                    }
                }
            }
            X.sh.misses[nm++] = tm;
        }
        tp.clock_hand = hand;
        X.sh.n_misses = nm;
        for (int p = 0; p < npicks; ++p)
            X.sh.pick_slot[p] = tp.slot_of[(size_t) l * NEXP + ids[p]];
        {   // phase 10: mark picks whose expert this layer's DMA stages, so moe_layer can
            // compute the VRAM-hit picks before the join instead of idling behind all DMAs
            bool staged_e[NEXP] = {};
            for (int i = 0; i < nm; ++i) staged_e[(size_t) X.sh.misses[i].e] = true;
            for (int p = 0; p < npicks; ++p)
                X.sh.pick_phase[p] = staged_e[(size_t) ids[p]] ? 1 : 0;
        }

        nt.tier_picks += npicks;
        nt.tier_hits += hits;
        nt.tier_staged += nm;
        nt.tier_ram_hits += ram_hits;
        nt.tier_file_misses += file_misses;
        nt.tier_bytes += (long long) nm * (long long) tp.slot_bytes;
        if (pfp) {
            PFP.host_plan_ms += ms_now(tpl0);
            ++PFP.exp_moe_calls;
            PFP.exp_picks += npicks;
            PFP.exp_uniq += nu;
            PFP.exp_hit_picks += hits;
            PFP.exp_hit_uniq += (nu - nm);
            PFP.exp_staged += nm;
            PFP.exp_ram_hits += ram_hits;
            PFP.exp_file_misses += file_misses;
            PFP.exp_staged_bytes += (long long) nm * (long long) tp.slot_bytes;
            for (int u = 0; u < nu; ++u) {
                const int cnt = e_cnt[uniq[u]];
                const int bkt = (cnt <= 1) ? 0 : (cnt <= 3) ? 1 : (cnt <= 7) ? 2 : (cnt <= 15) ? 3 : 4;
                ++PFP.mult_hist[bkt];
            }
        }
        if (!X.prompt) {
            nt.dec_tier_picks += npicks;
            nt.dec_tier_hits += hits;
            nt.dec_tier_staged += nm;
            nt.dec_tier_ram_hits += ram_hits;
            nt.dec_tier_file_misses += file_misses;
            ++nt.dec_miss_hist[nm <= TOPK ? nm : TOPK];
        }

        // Card 0 alone reads any Tier 3 file misses in two monotonic elevator sweeps
        // (all sorted ffn_up_exps, then all sorted ffn_down_exps) using full-expert contiguous
        // ReadFile/pread calls, slicing both cards cleanly into Tier 2 RAM (or X.sh.file_buf).
        if (file_misses > 0) {
            // Phase 12: the previous layer's direct-from-RAM DMAs may still be reading
            // Tier 2 slots this sweep overwrites (promotion targets are only guaranteed
            // disjoint from THIS layer's picks, not from the previous layer's DMA
            // sources). Join them before writing any Tier 2 slot.
            if (nt.tier_direct_pending) {
                ck2(cudaEventSynchronize(b.join), "tier direct join sync");
                nt.tier_direct_pending = false;
            }
            const bool prof_st = nano_flags().prof && !X.prompt;
            const auto tf0 = (prof_st || pfp) ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            int fidx[NEXP];
            int nf = 0, n_nopromote = 0;
            for (int i = 0; i < nm; ++i) {
                if (X.sh.misses[i].rslot < 0) {
                    if (X.sh.misses[i].promote_rslot < 0) X.sh.misses[i].file_slot = n_nopromote++;
                    fidx[nf++] = i;
                }
            }
            const size_t sb = tp.slot_bytes, up_s = tp.up_stride;
            if (n_nopromote > 0) {
                const size_t need = (size_t) n_nopromote * NCARD * sb;
                if (X.sh.file_buf.size() < need) X.sh.file_buf.resize(need);
            }
            std::sort(fidx, fidx + nf, [&](int a, int b2) { return X.sh.misses[a].e < X.sh.misses[b2].e; });

            const Tensor& tu = X.m.g.t("blk." + std::to_string(l) + ".ffn_up_exps.weight");
            const Tensor& td = X.m.g.t("blk." + std::to_string(l) + ".ffn_down_exps.weight");
            const size_t up_rb = tu.row_bytes();
            const size_t up_src_mat = (size_t) tu.ne[1] * up_rb;
            const size_t dn_src_row = td.row_bytes();
            const size_t dn_src_mat = (size_t) td.ne[1] * dn_src_row;
            const TypeInfo dn_ti = type_info(td.type);

            ShardReader& reader = tier_shard_reader();
            reader.ensure(X.m.g);
            const size_t raw_need = std::max(up_src_mat, dn_src_mat);
            if (reader.raw.size() < raw_need) reader.raw.resize(raw_need);
            uint8_t* raw = reader.raw.data();

            auto dst_ptr = [&](const TierMiss& tm, int cc) -> uint8_t* {
                if (tm.promote_rslot >= 0) return tp.ram_ptr(tm.promote_rslot, cc);
                return X.sh.file_buf.data() + ((size_t) tm.file_slot * NCARD + (size_t) cc) * sb;
            };

            // Sweep 1: ffn_up_exps in ascending expert/file-offset order
            for (int fi = 0; fi < nf; ++fi) {
                const TierMiss& tm = X.sh.misses[fidx[fi]];
                const uint8_t* src = raw;
                if (!reader.read_at(tu.shard, tu.offset + (uint64_t) tm.e * up_src_mat, raw, up_src_mat))
                    src = tu.data + (size_t) tm.e * up_src_mat;
                for (int cc = 0; cc < NCARD; ++cc)
                    std::memcpy(dst_ptr(tm, cc), src + (size_t) X.m.cards[cc].ff0 * up_rb, up_s);
            }

            // Sweep 2: ffn_down_exps in ascending expert/file-offset order
            int db0_c[NCARD];
            size_t drb_c[NCARD];
            for (int cc = 0; cc < NCARD; ++cc) {
                db0_c[cc] = (X.m.cards[cc].ff0 / 32) / (dn_ti.block / 32);
                drb_c[cc] = (size_t) ((X.m.cards[cc].ff1 - X.m.cards[cc].ff0) / dn_ti.block) * (size_t) dn_ti.bytes;
            }
            for (int fi = 0; fi < nf; ++fi) {
                TierMiss& tm = X.sh.misses[fidx[fi]];
                const uint8_t* src = raw;
                if (!reader.read_at(td.shard, td.offset + (uint64_t) tm.e * dn_src_mat, raw, dn_src_mat))
                    src = td.data + (size_t) tm.e * dn_src_mat;
                for (int cc = 0; cc < NCARD; ++cc) {
                    uint8_t* ddst = dst_ptr(tm, cc) + up_s;
                    const uint8_t* dsrc = src + (size_t) db0_c[cc] * dn_ti.bytes;
                    const size_t drb = drb_c[cc];
                    for (int64_t r = 0; r < td.ne[1]; ++r)
                        std::memcpy(ddst + (size_t) r * drb, dsrc + (size_t) r * dn_src_row, drb);
                }
                if (tm.promote_rslot >= 0) tm.rslot = tm.promote_rslot;
            }
            if (prof_st) g_prof_file_ms += ms_now(tf0);
            if (pfp) PFP.host_file_ms += ms_now(tf0);
        }
    }

    X.sh.bar.wait();

    if (X.sh.n_misses > 0) {
        // Ensure previous MoE layer's k_exp_down finished before overwriting any evicted slot
        ck2(cudaStreamWaitEvent(st2, b.fork, 0), "tier wait fork");
        int pfdma0 = pfp ? PFP.rec(st2) : -1;
        const size_t sb = tp.slot_bytes;
        // Phase 12: misses backed by a pinned Tier 2 chunk are DMA'd straight from
        // host RAM (same bytes; each DMA targets a distinct VRAM slot and moe_layer
        // waits on b.join before reading any staged expert, so issuing them first
        // changes nothing observable). The rest keep the bounce-buffer path below.
        int copy_list[NEXP];
        int ncopy = 0;
        for (int i = 0; i < X.sh.n_misses; ++i) {
            const TierMiss& tm = X.sh.misses[i];
            if (tm.rslot >= 0 && tp.ram_direct(tm.rslot)) {
                ck2(cudaMemcpyAsync(tp.vram[c] + (size_t) tm.vslot * sb, tp.ram_ptr(tm.rslot, c), sb,
                                    cudaMemcpyHostToDevice, st2), "tier vram dma direct");
                nt.tier_direct_pending = true;
            } else {
                copy_list[ncopy++] = i;
            }
        }
        int m0 = 0;
        const bool prof_st = nano_flags().prof && !X.prompt && c == 0;
        while (m0 < ncopy) {
            const int batch = std::min(NANO_STAGE_PIN_SLOTS, ncopy - m0);
            const int bi = nt.stage_buf_turn & 1;
            const auto td0 = prof_st ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            ck2(cudaEventSynchronize(nt.stage_ev[bi]), "stage pin sync");
            if (prof_st) g_prof_dma_ms += ms_now(td0);
            uint8_t* pin_base = nt.stage_pin[bi];
            for (int k = 0; k < batch; ++k) {
                const TierMiss& tm = X.sh.misses[copy_list[m0 + k]];
                uint8_t* dst = pin_base + (size_t) k * sb;
                const uint8_t* src = tm.rslot >= 0
                                         ? tp.ram_ptr(tm.rslot, c)
                                         : (X.sh.file_buf.data() + ((size_t) tm.file_slot * NCARD + (size_t) c) * sb);
                const auto tc0 = (prof_st || pfp) ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                std::memcpy(dst, src, sb);
                if (prof_st) g_prof_copy_ms += ms_now(tc0);
                if (pfp) PFP.host_copy_ms += ms_now(tc0);
                ck2(cudaMemcpyAsync(tp.vram[c] + (size_t) tm.vslot * sb, dst, sb, cudaMemcpyHostToDevice, st2), "tier vram dma");
            }
            ck2(cudaEventRecord(nt.stage_ev[bi], st2), "stage pin ev");
            ++nt.stage_buf_turn;
            m0 += batch;
        }
        int pfdma1 = pfp ? PFP.rec(st2) : -1;
        if (pfp) PFP.span(PFP_DMA_ST2, pfdma0, pfdma1);
        ck2(cudaEventRecord(b.join, st2), "tier join ev");
        if (prof_st) {
            const auto td1 = std::chrono::steady_clock::now();
            ck2(cudaEventSynchronize(b.join), "stage join prof");
            g_prof_dma_ms += ms_now(td1);
        }
        // phase 10: the st wait on b.join moves to moe_layer, between the hit-phase and
        // staged-phase expert launches; nt.tier_join_pending (set below) carries the state
    }
    nt.tier_join_pending = X.sh.n_misses > 0;

    const int pbi = nt.pick_buf_turn & 1;
    ck2(cudaEventSynchronize(nt.pick_ev[pbi]), "pick slots sync");
    std::memcpy(nt.pin_pick_slots[pbi], X.sh.pick_slot, (size_t) npicks * sizeof(int));
    ck2(cudaMemcpyAsync(nt.pick_slots, nt.pin_pick_slots[pbi], (size_t) npicks * sizeof(int), cudaMemcpyHostToDevice, st),
        "tier pick slots upload");
    std::memcpy(nt.pin_pick_phase[pbi], X.sh.pick_phase, (size_t) npicks * sizeof(int));
    ck2(cudaMemcpyAsync(nt.pick_phase, nt.pin_pick_phase[pbi], (size_t) npicks * sizeof(int), cudaMemcpyHostToDevice, st),
        "tier pick phase upload");
    ck2(cudaEventRecord(nt.pick_ev[pbi], st), "pick slots ev");
    ++nt.pick_buf_turn;
}

// Phase 11 (U4): the router and latent_down depend only on nt.xs, which the
// layer loop produces (hc_moe_read) BEFORE attention -- this model's routing
// is fully determined before attention runs. Issuing them there lets the ids
// D2H and the host-side tier planning overlap the attention block instead of
// starting after it. Same kernels, same inputs, and the attention path never
// touches nt.logits / nt.ids / nt.wts / nt.lat: bit-identical.
void moe_route_early(NanoCtx& X, const LayerW& L, const CardW& w, int c, int T) {
    CardBuf& b = *X.cb[c];
    NanoTrunk& nt = *b.nano;
    const cudaStream_t st = (cudaStream_t) b.st;
    const bool p2 = nano_flags().prof2 && !X.prompt && c == 0;
    const bool pfp = nano_flags().pf_prof && X.prompt && c == 0;
    auto& P2 = prof2_state();
    auto& PFP = pf_prof_state();
    const bool cpu_m = use_cpu_miss_layer(nt, L, X.prompt, c, T);
    int r0 = p2 ? P2.rec(st) : -1;
    int pfr0 = pfp ? PFP.rec(st) : -1;
    if (T == 1 && NCARD == 1 && L.gate_inp_f16) {
        // Phase 15 Wave 6B: fuse router FP16 GEMV + top-10 + latent_down Q8S into ONE 448-block launch!
        const bool direct_map = (cpu_m && c == 0);
        k_nano_route_and_lat_t1<<<448, 128, 0, st>>>(
            L.gate_inp_f16, nt.xs, L.exp_probs_b,
            nt.logits, nt.ids, nt.wts,
            direct_map ? nt.pin_ids : nullptr,
            direct_map ? nt.pin_wts : nullptr,
            L.latent_down.s.q, L.latent_down.s.d,
            nt.xq_xs_tq, nt.xq_xs_td,
            nt.lat, direct_map ? nt.pin_lat : nullptr);
        int r1 = p2 ? P2.rec(st) : -1;
        if (p2) P2.span(P2_ROUTE_GEMV, r0, r1);
        if (cpu_m && c == 0) {
            ck2(cudaEventRecord(nt.route_ev, st), "route ev");
            if (p2) P2.cur_route_ev = r1;
        } else if (nt.tier && c == 0) {
            ck2(cudaMemcpyAsync(nt.pin_ids, nt.ids, (size_t) TOPK * sizeof(int), cudaMemcpyDeviceToHost, st), "route ids d2h");
            ck2(cudaEventRecord(nt.route_ev, st), "route ev");
        }
        return;
    }
    if (L.gate_inp_f16) {
        if (T == 1) k_gemv_f16_router_t1<<<NEXP, 64, 0, st>>>(L.gate_inp_f16, nt.xs, nt.logits);
        else k_gemv_f16_router_multi<<<dim3((NEXP + 7) / 8, T), 256, 0, st>>>(L.gate_inp_f16, nt.xs, nt.logits, T);
    } else {
        gemv_f32(L.gate_inp, nt.xs, nt.logits, NEXP, N, T, b.st);
    }
    int r1 = p2 ? P2.rec(st) : -1;
    if (p2) P2.span(P2_ROUTE_GEMV, r0, r1);
    if (T == 1) {
        const bool direct_map = (cpu_m && c == 0);
        k_nano_route_t1<<<1, 256, 0, st>>>(nt.logits, L.exp_probs_b, nt.ids, nt.wts,
                                           direct_map ? nt.pin_ids : nullptr,
                                           direct_map ? nt.pin_wts : nullptr);
    } else {
        k_nano_route<<<T, 256, 0, st>>>(nt.logits, L.exp_probs_b, nt.ids, nt.wts, T);
    }
    int r2 = p2 ? P2.rec(st) : -1;
    if (p2) P2.span(P2_ROUTE_TOPK, r1, r2);
    if (cpu_m) {
        // T == 1: R=2 wave-balanced GEMV writing nt.lat + coalesced float2 mirror directly to mapped nt.pin_lat (0 route_d2h!)
        k_q8s_single_t1<2, false, 64><<<(L.latent_down.n_out + 3) / 4, 64, 0, st>>>(
            L.latent_down.s.q, L.latent_down.s.d, L.latent_down.n_out, L.latent_down.n_in,
            nt.xq_xs_tq, nt.xq_xs_td, nt.lat, (c == 0) ? nt.pin_lat : nullptr);
        int r3 = p2 ? P2.rec(st) : -1;
        if (p2) P2.span(P2_LAT_DOWN, r2, r3);
        if (c == 0) {
            ck2(cudaEventRecord(nt.route_ev, st), "route ev");
            if (p2) P2.cur_route_ev = r3;
        }
    } else {
        if (nt.tier && c == 0) {
            ck2(cudaMemcpyAsync(nt.pin_ids, nt.ids, (size_t) T * TOPK * sizeof(int), cudaMemcpyDeviceToHost, st), "route ids d2h");
            ck2(cudaEventRecord(nt.route_ev, st), "route ev");
        }
        if (T == 1)
            k_q8s_single_t1<1, false, 64><<<(L.latent_down.n_out + 1) / 2, 64, 0, st>>>(
                L.latent_down.s.q, L.latent_down.s.d, L.latent_down.n_out, L.latent_down.n_in,
                nt.xq_xs_tq, nt.xq_xs_td, nt.lat, nullptr);
        else
            matvec(b, nt, L.latent_down, nt.xs, nt.lat, T, "ffn_latent_down");
    }
    int pfr1 = pfp ? PFP.rec(st) : -1;
    if (pfp) PFP.span(PFP_ROUTE, pfr0, pfr1);
}

// Phase 13 Stage 2 (NCARD==1): CPU miss execution path (T==1 decode, MXFP4).
// - Syncs route_ev and builds compact GPU-hit / CPU-miss maps.
// - Immediately launches compact GPU-hit expert kernels via by-value NanoHitMap (zero H2D).
// - Computes all missed experts directly out of Tier 2 RAM on 7 CPU cores with AVX2 PSHUFB,
//   uploads tiny 3 KiB/miss activations, and reduces k=0..TOPK-1 deterministically into nt.lat.
void moe_layer_cpu_miss(NanoCtx& X, const LayerW& L, const CardW& w, int c, int l) {
    CardBuf& b = *X.cb[c];
    NanoTrunk& nt = *b.nano;
    NanoTierPool& tp = *X.m.nano_pool;
    const cudaStream_t st = (cudaStream_t) b.st;
    const cudaStream_t st2 = (cudaStream_t) b.st2;
    const int ffl = w.ff1 - w.ff0;
    const bool prof = nano_flags().prof;
    const bool p2 = nano_flags().prof2 && !X.prompt && c == 0;
    auto& P2 = prof2_state();
    std::chrono::steady_clock::time_point tp0;
    if (prof) tp0 = std::chrono::steady_clock::now();

    const auto twr0 = p2 ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    ck2(cudaEventSynchronize(nt.route_ev), "cpu route sync");
    if (p2) P2.wait_route_ms += ms_now(twr0);
    if (nt.promo_in_flight && cudaEventQuery(nt.promo_ev) == cudaSuccess) {
        finalize_promo(nt, tp, tp.cur_stamp);
    }

    const int* ids = nt.pin_ids;
    const float* wts = nt.pin_wts;
    const uint32_t stamp = ++tp.cur_stamp;
    if (stamp == 0) {
        std::fill(tp.pin_stamp.begin(), tp.pin_stamp.end(), 0u);
        std::fill(tp.ram_pin_stamp.begin(), tp.ram_pin_stamp.end(), 0u);
        tp.cur_stamp = 1;
    }
    const uint32_t cur_s = tp.cur_stamp;

    if (g_used_pool != &tp) {
        g_used_pool = &tp;
        g_used_ever.assign((size_t) NL * NEXP, 0u);
    }
    const auto pol = tp.evict_policy;
    if (l == 3) {
        ++tp.evict_tok_cnt;
        if (tp.freq_decay_toks > 0 && tp.evict_tok_cnt % tp.freq_decay_toks == 0) {
            for (uint16_t& f : tp.g_freq) f >>= 1;
        }
        if (pol == NanoTierPool::EvictPolicy::LRFU) {
            ++tp.lrfu_tok_rel;
            if (tp.lrfu_tok_rel >= 128) {
                const float sd = (float) std::pow(tp.lrfu_lam, (double) tp.lrfu_tok_rel);
                for (float& v : tp.lrfu_crf) v *= sd;
                tp.lrfu_tok_rel = 0;
            }
        }
    }
    float lrfu_w_add = 1.0f;
    if (pol == NanoTierPool::EvictPolicy::LRFU) {
        lrfu_w_add = (float) std::pow(1.0 / tp.lrfu_lam, (double) tp.lrfu_tok_rel);
        ++tp.lrfu_step;
    }

    int hit_slots[TOPK], hit_picks[TOPK], pick_cpu[TOPK];
    int miss_e[TOPK], miss_rslot[TOPK], miss_promote_rslot[TOPK], miss_file_slot[TOPK];
    float cpu_wts[TOPK];
    int n_hit = 0, n_cpu = 0;
    long ram_hits = 0, file_misses = 0;
    for (int p = 0; p < TOPK; ++p) {
        const int e = ids[p];
        const int gid = l * NEXP + e;
        g_used_ever[(size_t) gid] = 1u;
        if (tp.g_freq[(size_t) gid] < 65535) ++tp.g_freq[(size_t) gid];
        if (pol == NanoTierPool::EvictPolicy::LRFU) {
            tp.lrfu_crf[(size_t) gid] += lrfu_w_add;
            tp.lrfu_last[(size_t) gid] = tp.lrfu_step;
        }
        const int s = tp.slot_of[(size_t) gid];
        if (s >= 0) {
            tp.pin_stamp[(size_t) s] = cur_s;
            if (pol == NanoTierPool::EvictPolicy::CLOCK || pol == NanoTierPool::EvictPolicy::CLOCK0) {
                if (tp.ref[(size_t) s] < 3) ++tp.ref[(size_t) s];
            } else if (pol == NanoTierPool::EvictPolicy::PIN_LRU) {
                if (tp.q_id[(size_t) s] == 1) {
                    tp.lru_remove(s);
                    tp.lru_push_mru(1, s);
                }
            } else if (pol == NanoTierPool::EvictPolicy::TINYLFU_SLRU) {
                if (tp.q_id[(size_t) s] == 2) {
                    tp.lru_remove(s);
                    tp.lru_push_mru(2, s);
                } else if (tp.q_id[(size_t) s] == 1) {
                    tp.lru_remove(s);
                    tp.lru_push_mru(2, s);
                    demote_slru_prot(tp, cur_s);
                }
            }
            hit_slots[n_hit] = s;
            hit_picks[n_hit] = p;
            pick_cpu[p] = -1;
            ++n_hit;
        } else {
            const int m = n_cpu++;
            pick_cpu[p] = m;
            miss_e[m] = e;
            cpu_wts[m] = wts[p];
            const int rs = tp.ram_slots > 0 ? tp.ram_slot_of[(size_t) gid] : -1;
            miss_rslot[m] = rs;
            miss_promote_rslot[m] = -1;
            miss_file_slot[m] = -1;
            if (rs >= 0) {
                tp.ram_pin_stamp[(size_t) rs] = cur_s;
                tp.ram_ref[(size_t) rs] = 1;
                ++ram_hits;
            } else {
                ++file_misses;
            }
        }
    }

    // Cooperative CPU-GPU work stealing (FNX_NANO_CPU_STEAL):
    const int n_real_misses = n_cpu;
    const int n_real_hits = n_hit;
    if (nano_flags().cpu_steal > n_cpu && tp.ram_slots > 0 && n_hit > 0) {
        const int target = nano_flags().cpu_steal;
        int w_idx = 0;
        for (int h = 0; h < n_hit; ++h) {
            const int p = hit_picks[h];
            const int e = ids[p];
            const int gid = l * NEXP + e;
            const int rs = tp.ram_slot_of[(size_t) gid];
            if (n_cpu < target && rs >= 0) {
                const int m = n_cpu++;
                pick_cpu[p] = m;
                miss_e[m] = e;
                cpu_wts[m] = wts[p];
                miss_rslot[m] = rs;
                miss_promote_rslot[m] = -1;
                miss_file_slot[m] = -1;
                tp.ram_pin_stamp[(size_t) rs] = cur_s;
                tp.ram_ref[(size_t) rs] = 1;
            } else {
                hit_slots[w_idx] = hit_slots[h];
                hit_picks[w_idx] = p;
                ++w_idx;
            }
        }
        n_hit = w_idx;
    }

    NanoHitMap hm{};
    for (int h = 0; h < n_hit; ++h) {
        hm.slots[h] = hit_slots[h];
        hm.picks[h] = hit_picks[h];
    }
    NanoCpuMap cm{};
    for (int k = 0; k < TOPK; ++k) cm.cpu_idx[k] = pick_cpu[k];

    // Queue compact GPU hit experts IMMEDIATELY using by-value NanoHitMap (zero H2D memcpy / event sync!)
    const size_t up_rb = L.gu_e_stride / (size_t) ffl;
    const size_t dn_rb = L.down_e_stride / (size_t) nano::LATENT;
    const char* up_base = tp.vram[c];
    const char* dn_base = tp.vram[c] + tp.up_stride;
    const size_t sb = tp.slot_bytes;
    int ev_hits_end = -1;
    if (n_hit > 0) {
        const dim3 g_up((ffl + 127) / 128, n_hit);
        const dim3 g_dn((nano::LATENT + 31) / 32, n_hit);
        __half* act_h = reinterpret_cast<__half*>(nt.act);
        int eh0 = p2 ? P2.rec(st) : -1;
        k_exp_up_mxfp4_hits<<<g_up, 256, 0, st>>>(up_base, sb, up_rb, hm, nt.lat, act_h, ffl);
        int eh1 = p2 ? P2.rec(st) : -1;
        if (p2) P2.span(P2_EXP_UP, eh0, eh1);
        k_exp_down_mxfp4_hits<<<g_dn, 256, 0, st>>>(dn_base, sb, dn_rb, hm, nt.wts, act_h, nt.tmp_lat, ffl);
        ev_hits_end = p2 ? P2.rec(st) : -1;
        if (p2) P2.span(P2_EXP_DN, eh1, ev_hits_end);
    } else if (p2) {
        ev_hits_end = P2.rec(st);
    }
    ck2(cudaEventRecord(b.fork, st), "cpu tier fork");

    // Read any Tier 3 cold file misses into Tier 2 RAM (or X.sh.file_buf)
    if (file_misses > 0) {
        if (nt.promo_in_flight) {
            ck2(cudaEventSynchronize(nt.promo_ev), "promo file sync");
            finalize_promo(nt, tp, cur_s);
        }
        if (nt.tier_direct_pending) {
            ck2(cudaEventSynchronize(b.join), "tier direct file sync");
            nt.tier_direct_pending = false;
        }
        const auto tf0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        int fidx[TOPK];
        int nf = 0, n_nopromote = 0;
        for (int m = 0; m < n_cpu; ++m) {
            if (miss_rslot[m] >= 0) continue;
            const int gid = l * NEXP + miss_e[m];
            if (tp.ram_slots > 0) {
                int rv = -1;
                int rhand = tp.ram_hand;
                const int max_probe = 2 * tp.ram_slots;
                for (int pr = 0; pr < max_probe && rv < 0; ++pr) {
                    if (tp.ram_pin_stamp[(size_t) rhand] != cur_s) {
                        if (tp.ram_ref[(size_t) rhand] == 0) rv = rhand;
                        else tp.ram_ref[(size_t) rhand] = 0;
                    }
                    if (++rhand >= tp.ram_slots) rhand = 0;
                }
                tp.ram_hand = rhand;
                if (rv >= 0) {
                    const int rold = tp.ram_owner[(size_t) rv];
                    if (rold >= 0) tp.ram_slot_of[(size_t) rold] = -1;
                    tp.ram_owner[(size_t) rv] = gid;
                    tp.ram_slot_of[(size_t) gid] = rv;
                    tp.ram_ref[(size_t) rv] = 1;
                    tp.ram_pin_stamp[(size_t) rv] = cur_s;
                    miss_promote_rslot[m] = rv;
                }
            }
            if (miss_promote_rslot[m] < 0) miss_file_slot[m] = n_nopromote++;
            fidx[nf++] = m;
        }
        if (n_nopromote > 0) {
            const size_t need = (size_t) n_nopromote * sb;
            if (X.sh.file_buf.size() < need) X.sh.file_buf.resize(need);
        }
        std::sort(fidx, fidx + nf, [&](int a, int b2) { return miss_e[a] < miss_e[b2]; });
        const Tensor& tu = X.m.g.t("blk." + std::to_string(l) + ".ffn_up_exps.weight");
        const Tensor& td = X.m.g.t("blk." + std::to_string(l) + ".ffn_down_exps.weight");
        const size_t up_src_rb = tu.row_bytes();
        const size_t up_src_mat = (size_t) tu.ne[1] * up_src_rb;
        const size_t dn_src_row = td.row_bytes();
        const size_t dn_src_mat = (size_t) td.ne[1] * dn_src_row;
        ShardReader& reader = tier_shard_reader();
        reader.ensure(X.m.g);
        const size_t raw_need = std::max(up_src_mat, dn_src_mat);
        if (reader.raw.size() < raw_need) reader.raw.resize(raw_need);
        uint8_t* raw = reader.raw.data();
        auto dst_ptr = [&](int m) -> uint8_t* {
            if (miss_promote_rslot[m] >= 0) return tp.ram_ptr(miss_promote_rslot[m], 0);
            return X.sh.file_buf.data() + (size_t) miss_file_slot[m] * sb;
        };
        for (int fi = 0; fi < nf; ++fi) {
            const int m = fidx[fi];
            const uint8_t* src = raw;
            if (!reader.read_at(tu.shard, tu.offset + (uint64_t) miss_e[m] * up_src_mat, raw, up_src_mat))
                src = tu.data + (size_t) miss_e[m] * up_src_mat;
            std::memcpy(dst_ptr(m), src, tp.up_stride);
        }
        for (int fi = 0; fi < nf; ++fi) {
            const int m = fidx[fi];
            const uint8_t* src = raw;
            if (!reader.read_at(td.shard, td.offset + (uint64_t) miss_e[m] * dn_src_mat, raw, dn_src_mat))
                src = td.data + (size_t) miss_e[m] * dn_src_mat;
            std::memcpy(dst_ptr(m) + tp.up_stride, src, tp.dn_stride);
            if (miss_promote_rslot[m] >= 0) miss_rslot[m] = miss_promote_rslot[m];
        }
        if (prof) g_prof_file_ms += ms_now(tf0);
    }

    // Update tier statistics (reflect true VRAM hits/misses; dec_cpu_experts tracks total CPU-executed experts)
    nt.tier_picks += TOPK;
    nt.tier_hits += n_real_hits;
    nt.tier_staged += n_real_misses;
    nt.tier_ram_hits += ram_hits;
    nt.tier_file_misses += file_misses;
    nt.dec_tier_picks += TOPK;
    nt.dec_tier_hits += n_real_hits;
    nt.dec_tier_staged += n_real_misses;
    nt.dec_tier_ram_hits += ram_hits;
    nt.dec_tier_file_misses += file_misses;
    nt.dec_cpu_experts += n_cpu;
    ++nt.dec_miss_hist[n_real_misses <= TOPK ? n_real_misses : TOPK];

    // Execute all n_cpu missed experts on host CPU (AVX2 PSHUFB) in parallel with GPU Attention + Shared + Hit-Exp!
    // Writes directly to nt.lat (skips sum_cards_pair on 1-card).
    if (n_cpu > 0) {
        const uint8_t* cpu_ptrs[TOPK];
        for (int m = 0; m < n_cpu; ++m) {
            cpu_ptrs[m] = miss_rslot[m] >= 0
                              ? tp.ram_ptr(miss_rslot[m], 0)
                              : (X.sh.file_buf.data() + (size_t) miss_file_slot[m] * sb);
        }
        const int cbi = nt.cpu_buf_turn & 1;
        ck2(cudaEventSynchronize(nt.cpu_lat_ev[cbi]), "cpu tmp_lat sync");
        const auto tc0 = (prof || p2) ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        nano_cpu::pool().run_layer(nano_flags().cpu_miss, n_cpu, ffl, tp.up_stride, dn_rb,
                                   cpu_ptrs, nt.pin_lat, cpu_wts, nt.pin_cpu_tmp_lat[cbi]);
        if (prof) nt.prof_cpu_moe_ms += ms_now(tc0);
        if (p2) {
            const double cms = ms_now(tc0);
            P2.cpu_run_ms += cms;
            if (P2.novl < NL) P2.ovls[P2.novl++] = {P2.cur_route_ev, ev_hits_end, cms, n_cpu};
            if (P2.toks >= 64 && P2.toks < 128) {
                for (int m = 0; m < n_cpu; ++m) {
                    const float* a = nano_cpu::pool().acts[m];
                    for (int b32 = 0; b32 < ffl; b32 += 32) {
                        bool nz32 = false;
                        for (int h16 = 0; h16 < 32; h16 += 16) {
                            bool nz16 = false;
                            for (int q8 = 0; q8 < 16; q8 += 8) {
                                bool nz8 = false;
                                for (int j = 0; j < 8; ++j) {
                                    const bool z = (a[b32 + h16 + q8 + j] == 0.0f);
                                    ++P2.sp_elems;
                                    if (z) ++P2.sp_zero_elems; else nz8 = true;
                                }
                                ++P2.sp_blk8;
                                if (!nz8) ++P2.sp_zero_blk8; else nz16 = true;
                            }
                            ++P2.sp_blk16;
                            if (!nz16) ++P2.sp_zero_blk16; else nz32 = true;
                        }
                        ++P2.sp_blk32;
                        if (!nz32) ++P2.sp_zero_blk32;
                    }
                }
            }
        }
        int ec0 = p2 ? P2.rec(st) : -1;
        if (!nano_flags().dump_lat) {
            // Phase 15 Wave 6B: fused zero-copy mapped sum + RMSNorm + Q8_1 quantize in ONE <<<1, 768>>> launch!
            k_sum_rmsnorm_lat_q8<<<1, nano::LATENT, 0, st>>>(
                nt.tmp_lat, nt.pin_cpu_tmp_lat[cbi], cm, L.routed_norm, X.m.eps, nt.xq_tq, nt.xq_td);
        } else {
            k_sum_lat_cpu<<<(nano::LATENT + 255) / 256, 256, 0, st>>>(nt.tmp_lat, nt.pin_cpu_tmp_lat[cbi], cm, nt.lat);
        }
        ck2(cudaEventRecord(nt.cpu_lat_ev[cbi], st), "cpu lat ev");
        ++nt.cpu_buf_turn;
        int ec1 = p2 ? P2.rec(st) : -1;
        if (p2) P2.span(P2_CPU_H2D_SUM, ec0, ec1);
    } else {
        if (p2 && P2.novl < NL) P2.ovls[P2.novl++] = {P2.cur_route_ev, ev_hits_end, 0.0, 0};
        int ec0 = p2 ? P2.rec(st) : -1;
        if (!nano_flags().dump_lat) {
            k_sum_rmsnorm_lat_q8<<<1, nano::LATENT, 0, st>>>(
                nt.tmp_lat, nullptr, cm, L.routed_norm, X.m.eps, nt.xq_tq, nt.xq_td);
        } else {
            k_sum_lat<<<(nano::LATENT + 255) / 256, 256, 0, st>>>(nt.tmp_lat, nt.lat, 1);
        }
        int ec1 = p2 ? P2.rec(st) : -1;
        if (p2) P2.span(P2_CPU_H2D_SUM, ec0, ec1);
    }

    // Enqueue recurring RAM-backed REAL misses for async background VRAM promotion (NCARD==1 only)
    if (nano_flags().cpu_promo > 0 && tp.ram_slots > 0) {
        const int min_f = nano_flags().cpu_promo_min;
        for (int m = 0; m < n_real_misses; ++m) {
            const int gid = l * NEXP + miss_e[m];
            const int rs = miss_rslot[m];
            if (rs >= 0 && tp.ram_direct(rs) && (int) tp.g_freq[(size_t) gid] >= min_f && !nt.in_promo_q[(size_t) gid]) {
                nt.in_promo_q[(size_t) gid] = 1u;
                nt.promo_q.push_back(gid);
            }
        }
        if (nt.promo_q_head > 1024 && nt.promo_q_head * 2 >= nt.promo_q.size()) {
            nt.promo_q.erase(nt.promo_q.begin(), nt.promo_q.begin() + (ptrdiff_t) nt.promo_q_head);
            nt.promo_q_head = 0;
        }
        if (!nt.promo_in_flight && n_cpu <= nano_flags().cpu_promo_max_miss) {
            const int max_b = (n_cpu == 0) ? nano_flags().cpu_promo_batch : 1;
            int issued = 0;
            while (issued < max_b && nt.promo_q_head < nt.promo_q.size()) {
                int cand_gid = -1, cand_rs = -1;
                while (nt.promo_q_head < nt.promo_q.size()) {
                    const int g = nt.promo_q[nt.promo_q_head++];
                    nt.in_promo_q[(size_t) g] = 0u;
                    if (tp.slot_of[(size_t) g] >= 0) continue;
                    const int rs = tp.ram_slot_of[(size_t) g];
                    if (rs < 0 || !tp.ram_direct(rs)) continue;
                    cand_gid = g;
                    cand_rs = rs;
                    break;
                }
                if (cand_gid < 0) break;
                auto is_hdd_prot = [&](int o) -> bool {
                    return o >= 0 && g_used_ever[(size_t) o] && tp.ram_slot_of[(size_t) o] < 0;
                };
                int victim = -1;
                const int nslots = tp.n_slots;
                if (pol == NanoTierPool::EvictPolicy::CLOCK || pol == NanoTierPool::EvictPolicy::CLOCK0) {
                    int hand = tp.clock_hand;
                    const int max_p = 3 * nslots;
                    for (int pr = 0; pr < max_p && victim < 0; ++pr) {
                        if (tp.pin_stamp[(size_t) hand] != cur_s && !is_hdd_prot(tp.owner[(size_t) hand])) {
                            if (tp.ref[(size_t) hand] == 0) victim = hand;
                            else --tp.ref[(size_t) hand];
                        }
                        if (++hand >= nslots) hand = 0;
                    }
                    tp.clock_hand = hand;
                } else if (pol == NanoTierPool::EvictPolicy::PIN_LRU) {
                    for (int s = tp.lru_tail[1]; s >= 0; s = tp.lru_prev[(size_t) s]) {
                        if (tp.pin_stamp[(size_t) s] == cur_s || is_hdd_prot(tp.owner[(size_t) s])) continue;
                        victim = s;
                        break;
                    }
                    if (victim >= 0) tp.lru_remove(victim);
                } else if (pol == NanoTierPool::EvictPolicy::TINYLFU_SLRU) {
                    auto pick_q = [&](uint8_t q, int W) -> int {
                        int best = -1;
                        uint16_t best_f = 65535;
                        int chk = 0;
                        for (int s = tp.lru_tail[q]; s >= 0 && chk < W; s = tp.lru_prev[(size_t) s]) {
                            if (tp.pin_stamp[(size_t) s] == cur_s) continue;
                            const int o = tp.owner[(size_t) s];
                            if (is_hdd_prot(o)) continue;
                            const uint16_t f = o >= 0 ? tp.g_freq[(size_t) o] : 0;
                            if (best < 0 || f < best_f) { best = s; best_f = f; if (f == 0) break; }
                            ++chk;
                        }
                        return best;
                    };
                    victim = pick_q(1, 16);
                    if (victim < 0) victim = pick_q(2, 16);
                    if (victim >= 0) {
                        const int o = tp.owner[(size_t) victim];
                        if (o >= 0 && (float) tp.g_freq[(size_t) cand_gid] <= nano_flags().cpu_promo_ratio * (float) tp.g_freq[(size_t) o])
                            victim = -1;
                    }
                    if (victim >= 0) tp.lru_remove(victim);
                } else {   // LRFU
                    float best_v = 1e38f;
                    uint32_t best_ls = 0xffffffffu;
                    for (int s = 0; s < nslots; ++s) {
                        if (tp.pin_stamp[(size_t) s] == cur_s) continue;
                        const int o = tp.owner[(size_t) s];
                        if (is_hdd_prot(o)) continue;
                        const float v = o >= 0 ? tp.lrfu_crf[(size_t) o] : -1.0f;
                        const uint32_t ls = o >= 0 ? tp.lrfu_last[(size_t) o] : 0u;
                        if (victim < 0 || v < best_v || (v == best_v && ls < best_ls)) {
                            victim = s; best_v = v; best_ls = ls;
                        }
                    }
                    if (victim >= 0) {
                        const int o = tp.owner[(size_t) victim];
                        if (o >= 0 && tp.lrfu_crf[(size_t) cand_gid] <= nano_flags().cpu_promo_ratio * tp.lrfu_crf[(size_t) o])
                            victim = -1;
                    }
                }
                if (victim < 0) continue;
                const int old = tp.owner[(size_t) victim];
                if (old >= 0) tp.slot_of[(size_t) old] = -1;
                tp.owner[(size_t) victim] = -1;
                tp.pin_stamp[(size_t) victim] = cur_s;   // prevent second promo in same batch picking same slot
                if (issued == 0) ck2(cudaStreamWaitEvent(st2, b.fork, 0), "promo wait fork");
                ck2(cudaMemcpyAsync(tp.vram[0] + (size_t) victim * sb, tp.ram_ptr(cand_rs, 0), sb,
                                    cudaMemcpyHostToDevice, st2), "promo dma");
                nt.promo_vslots[issued] = victim;
                nt.promo_gids[issued] = cand_gid;
                ++issued;
                ++nt.dec_cpu_promos;
                nt.tier_bytes += (long long) sb;
            }
            if (issued > 0) {
                ck2(cudaEventRecord(nt.promo_ev, st2), "promo ev");
                nt.promo_cnt = issued;
                nt.promo_in_flight = true;
            }
        }
    }

    if (prof) {
        ck2(cudaStreamSynchronize(st), "p");
        nt.prof_moe_exp_ms += ms_now(tp0);
    }
}

void moe_layer(NanoCtx& X, const LayerW& L, const CardW& w, int c, int l, int T) {
    CardBuf& b = *X.cb[c];
    NanoTrunk& nt = *b.nano;
    const cudaStream_t st = (cudaStream_t) b.st;
    const int ffl = w.ff1 - w.ff0;
    const bool prof = nano_flags().prof && !X.prompt;

    if (nano_flags().dbg && c == 0)
        std::fprintf(stderr, "moe l=%d gu p=%p stride=%zu type=%u | down p=%p stride=%zu type=%u ep=%p\n", l,
                     L.gu_e.p, L.gu_e_stride, L.gu_e.type, L.down_e.p, L.down_e_stride, L.down_e.type, (const void*) L.down_e.ep);

    // 1. Router + latent_down already ran before attention (moe_route_early,
    // phase 11 U4): nt.logits / nt.ids / nt.wts / nt.lat are ready here and
    // the ids D2H has had the whole attention block to complete.
    std::chrono::steady_clock::time_point tp0;
    if (prof) { ck2(cudaStreamSynchronize(st), "p"); tp0 = std::chrono::steady_clock::now(); }

    if (const char* dp = nano_flags().dump_logits) {
        if (c == 0) {
            static std::FILE* df = std::fopen(dp, "ab");
            if (df) {
                std::vector<float> row(NEXP);
                ck2(cudaMemcpyAsync(row.data(), nt.logits + (size_t) (T - 1) * NEXP,
                                    (size_t) NEXP * sizeof(float), cudaMemcpyDeviceToHost, st), "dumplog d2h");
                ck2(cudaStreamSynchronize(st), "dumplog sync");
                std::fwrite(row.data(), sizeof(float), NEXP, df);
                std::fflush(df);
            }
        }
    }
    if (const char* dp = nano_flags().dump_ids) {
        if (c == 0) {
            static std::FILE* df = std::fopen(dp, "ab");
            if (df) {
                std::vector<int> hi(TOPK);
                std::vector<float> hw(TOPK);
                ck2(cudaMemcpyAsync(hi.data(), nt.ids + (size_t) (T - 1) * TOPK, TOPK * sizeof(int), cudaMemcpyDeviceToHost, st), "dumpids");
                ck2(cudaMemcpyAsync(hw.data(), nt.wts + (size_t) (T - 1) * TOPK, TOPK * sizeof(float), cudaMemcpyDeviceToHost, st), "dumpwts");
                ck2(cudaStreamSynchronize(st), "dumpids sync");
                std::fwrite(hi.data(), sizeof(int), TOPK, df);
                std::fwrite(hw.data(), sizeof(float), TOPK, df);
                std::fflush(df);
            }
        }
    }

    // 2. Queue the ENTIRE shared expert right away so GPU runs it in the shadow of tier staging!
    // (latent_down already ran in moe_route_early; for T==1, nt.xq was already quantized by k_hc_write_read_q8.)
    const bool p2 = nano_flags().prof2 && !X.prompt && c == 0;
    const bool pfp = nano_flags().pf_prof && X.prompt && c == 0;
    auto& P2 = prof2_state();
    auto& PFP = pf_prof_state();
    int ms0 = p2 ? P2.rec(st) : -1;
    int pfsh0 = pfp ? PFP.rec(st) : -1;
    if (T == 1) {
        int8_t* const sh_tq = nt.xq_tq + FFD;
        float* const sh_td = nt.xq_td + (FFD >> 5);
        k_q8s_up_relu_q8_t1<4><<<L.sh_gu.n_out / 32, 256, 0, st>>>(
            L.sh_gu.s.q, L.sh_gu.s.d, L.sh_gu.n_out, L.sh_gu.n_in, nt.xq_tq, nt.xq_td, sh_tq, sh_td);
        int ms1 = p2 ? P2.rec(st) : -1;
        if (p2) P2.span(P2_SH_UP, ms0, ms1);
        k_q8s_single_t1<2, true, 128><<<(L.sh_down.n_out + 7) / 8, 128, 0, st>>>(
            L.sh_down.s.q, L.sh_down.s.d, L.sh_down.n_out, L.sh_down.n_in, sh_tq, sh_td, nt.part, nullptr);
        int ms2 = p2 ? P2.rec(st) : -1;
        if (p2) P2.span(P2_SH_DN, ms1, ms2);
    } else {
        matvec(b, nt, L.sh_gu, nt.x, nt.sh_act, T, "ffn_up_shexp");
        k_relu_clamp_sqr<<<(size_t) (T * ffl + 255) / 256, 256, 0, st>>>(nt.sh_act, (size_t) T * ffl);
        int ms1 = p2 ? P2.rec(st) : -1;
        if (p2) P2.span(P2_SH_UP, ms0, ms1);
        matvec(b, nt, L.sh_down, nt.sh_act, nt.part, T, "ffn_down_shexp");
        int ms2 = p2 ? P2.rec(st) : -1;
        if (p2) P2.span(P2_SH_DN, ms1, ms2);
    }
    int pfsh1 = pfp ? PFP.rec(st) : -1;
    if (pfp) PFP.span(PFP_SH_EXP, pfsh0, pfsh1);
    if (c == 0 && b.route_cnt)
        k_tally<<<(T * TOPK + 255) / 256, 256, 0, st>>>(b.route_cnt, nt.ids, T, l, X.prompt ? 1 : 0);
    if (prof) { ck2(cudaStreamSynchronize(st), "p"); nt.prof_moe_rest_ms += ms_now(tp0); tp0 = std::chrono::steady_clock::now(); }

    // 3. Tier dynamic cache lookup + async DMA on b.st2 (or Stage 2 CPU miss execution!)
    const bool did_cpu_miss = use_cpu_miss_layer(nt, L, X.prompt, c, T);
    if (did_cpu_miss) {
        moe_layer_cpu_miss(X, L, w, c, l);
        if (prof) tp0 = std::chrono::steady_clock::now();
    } else {
        if (nt.tier) resolve_picks_dynamic(X, L, w, c, l, T);
        if (prof) { ck2(cudaStreamSynchronize(st), "p"); nt.prof_stage_ms += ms_now(tp0); tp0 = std::chrono::steady_clock::now(); }

        // 4. Batched 56-SM parallel routed expert kernels (all T * TOPK picks in 2 launches + deterministic reduce)
        const size_t up_rb = L.gu_e_stride / (size_t) ffl;
        const size_t dn_rb = L.down_e_stride / (size_t) nano::LATENT;
        const char* up_base = nt.tier ? X.m.nano_pool->vram[c] : (const char*) L.gu_e.p;
        const char* dn_base = nt.tier ? (X.m.nano_pool->vram[c] + X.m.nano_pool->up_stride) : (const char*) L.down_e.p;
        const size_t up_stride = nt.tier ? X.m.nano_pool->slot_bytes : L.gu_e_stride;
        const size_t dn_stride = nt.tier ? X.m.nano_pool->slot_bytes : L.down_e_stride;
        const int* slot_ids = nt.tier ? nt.pick_slots : nt.ids;
        const int npicks = T * TOPK;
        const dim3 g_up((ffl + 31) / 32, npicks);
        const dim3 g_dn((nano::LATENT + 31) / 32, npicks);

        // phase 10: in tier mode with staging in flight, run the VRAM-hit picks first (their
        // slots are final and pinned by this layer's plan), wait for the staging join, then
        // run the staged picks. Non-tier and no-miss layers take the single launch as before.
        const int* phase_arr = nt.tier ? nt.pick_phase : nullptr;
        auto launch_exp = [&](int phase) {
            if (L.gu_e.type == T_MXFP4)
                k_exp_up_mxfp4<<<g_up, 256, 0, st>>>(up_base, up_stride, up_rb, slot_ids, nt.lat, nt.act, ffl, phase_arr, phase);
            else
                k_exp_up_iq2<<<g_up, 256, 0, st>>>(up_base, up_stride, up_rb, slot_ids, nt.lat, nt.act, ffl, phase_arr, phase);
            if (L.down_e.type == T_MXFP4)
                k_exp_down_mxfp4<<<g_dn, 256, 0, st>>>(dn_base, dn_stride, dn_rb, slot_ids, nt.wts, nt.act, nt.tmp_lat, ffl, phase_arr, phase);
            else if (L.down_e.type == T_Q2_K)
                k_exp_down_q2k<<<g_dn, 256, 0, st>>>(dn_base, dn_stride, dn_rb, slot_ids, nt.wts, nt.act, nt.tmp_lat, ffl, phase_arr, phase);
            else
                k_exp_down_iq2<<<g_dn, 256, 0, st>>>(dn_base, dn_stride, dn_rb, slot_ids, nt.wts, nt.act, nt.tmp_lat, ffl, phase_arr, phase);
        };
        int pfeh0 = pfp ? PFP.rec(st) : -1;
        launch_exp(0);
        int pfeh1 = pfp ? PFP.rec(st) : -1;
        if (pfp) PFP.span(PFP_EXP_HIT, pfeh0, pfeh1);
        if (nt.tier && nt.tier_join_pending) {
            ck2(cudaStreamWaitEvent(st, b.join, 0), "tier wait join");
            int pfdw1 = pfp ? PFP.rec(st) : -1;
            if (pfp) PFP.span(PFP_DMA_WAIT, pfeh1, pfdw1);
            launch_exp(1);
            nt.tier_join_pending = false;
            int pfes1 = pfp ? PFP.rec(st) : -1;
            if (pfp) PFP.span(PFP_EXP_STG, pfdw1, pfes1);
        }

        // Mark routed expert VRAM reads complete so the next MoE layer's b.st2 can safely overwrite victims
        if (nt.tier) ck2(cudaEventRecord(b.fork, st), "tier record fork");
        int pfsum0 = pfp ? PFP.rec(st) : -1;
        k_sum_lat<<<(T * nano::LATENT + 255) / 256, 256, 0, st>>>(nt.tmp_lat, nt.lat_part, T);
        int pfsum1 = pfp ? PFP.rec(st) : -1;
        if (pfp) PFP.span(PFP_EXP_STG, pfsum0, pfsum1);
        if (prof) { ck2(cudaStreamSynchronize(st), "p"); nt.prof_moe_exp_ms += ms_now(tp0); tp0 = std::chrono::steady_clock::now(); }
    }

    // 5. Fused cross-card all-reduce of BOTH lat_part (768*T) AND shared-expert part (3072*T) in ONE call!
    // (When did_cpu_miss is true and NCARD==1, k_sum_lat_cpu already wrote directly to nt.lat.)
    if (!did_cpu_miss) {
        sum_cards_pair(X.cb, X.sh, c, nt.lat_part, nt.lat, (size_t) T * nano::LATENT,
                       nt.part, nt.part, (size_t) T * N, X.turn, X.ar_tag);
        if (prof) { ck2(cudaStreamSynchronize(st), "p"); nt.prof_sum_moe_ms += ms_now(tp0); tp0 = std::chrono::steady_clock::now(); }
    }

    if (const char* dp = nano_flags().dump_lat) {
        if (c == 0) {
            static std::FILE* df = std::fopen(dp, "ab");
            if (df) {
                std::vector<float> row(nano::LATENT);
                ck2(cudaMemcpyAsync(row.data(), nt.lat + (size_t) (T - 1) * nano::LATENT,
                                    (size_t) nano::LATENT * sizeof(float), cudaMemcpyDeviceToHost, st), "dumplat d2h");
                ck2(cudaStreamSynchronize(st), "dumplat sync");
                std::fwrite(row.data(), sizeof(float), row.size(), df);
                std::fflush(df);
            }
        }
    }
    int mp0 = p2 ? P2.rec(st) : -1;
    int pfmp0 = pfp ? PFP.rec(st) : -1;
    if (T == 1) {
        if (!(did_cpu_miss && !nano_flags().dump_lat))
            k_rmsnorm_lat_q8<<<1, nano::LATENT, 0, st>>>(nt.lat, L.routed_norm, X.m.eps, nt.xq_tq, nt.xq_td);
        k_q8s_cols768_t1<1, 128><<<(L.latent_up.n_out + 7) / 8, 128, 0, st>>>(
            L.latent_up.s.q, L.latent_up.s.d, L.latent_up.n_out, nt.xq_tq, nt.xq_td, nt.y);
        // k_add(nt.y, nt.part) is fused into k_hc_write_f4 in nano_chunk unless dump_v/dump_allv is active
        if (nano_flags().dump_allv || nano_flags().dump_v)
            k_add<<<(size_t) (N + 255) / 256, 256, 0, st>>>(nt.y, nt.part, nt.y, (size_t) N);
    } else {
        k_rmsnorm_w<<<T, 256, 0, st>>>(nt.lat, L.routed_norm, nano::LATENT, X.m.eps, T);
        matvec(b, nt, L.latent_up, nt.lat, nt.y, T, "ffn_latent_up");
        k_add<<<(size_t) (T * N + 255) / 256, 256, 0, st>>>(nt.y, nt.part, nt.y, (size_t) T * N);
    }
    int mp1 = p2 ? P2.rec(st) : -1;
    if (p2) P2.span(P2_MOE_POST, mp0, mp1);
    int pfmp1 = pfp ? PFP.rec(st) : -1;
    if (pfp) PFP.span(PFP_MOE_POST, pfmp0, pfmp1);
    if (prof) { ck2(cudaStreamSynchronize(st), "p"); nt.prof_moe_rest_ms += ms_now(tp0); }
}

void dense_layer(NanoCtx& X, const LayerW& L, int c, int T) {
    CardBuf& b = *X.cb[c];
    NanoTrunk& nt = *b.nano;
    const cudaStream_t st = (cudaStream_t) b.st;
    const bool p2 = nano_flags().prof2 && !X.prompt && c == 0;
    const bool pfp = nano_flags().pf_prof && X.prompt && c == 0;
    auto& P2 = prof2_state();
    auto& PFP = pf_prof_state();
    int d0 = p2 ? P2.rec(st) : -1;
    int pfd0 = pfp ? PFP.rec(st) : -1;
    if (T == 1) {
        int8_t* const dn_tq = nt.xq_tq + FFD;
        float* const dn_td = nt.xq_td + (FFD >> 5);
        k_q8s_up_relu_q8_t1<4><<<L.ffn_up.n_out / 32, 256, 0, st>>>(
            L.ffn_up.s.q, L.ffn_up.s.d, L.ffn_up.n_out, L.ffn_up.n_in, nt.xq_tq, nt.xq_td, dn_tq, dn_td);
        int d1 = p2 ? P2.rec(st) : -1;
        if (p2) P2.span(P2_DENSE_UP, d0, d1);
        k_q8s_single_t1<2, true, 128><<<(L.ffn_down.n_out + 7) / 8, 128, 0, st>>>(
            L.ffn_down.s.q, L.ffn_down.s.d, L.ffn_down.n_out, L.ffn_down.n_in, dn_tq, dn_td, nt.y, nullptr);
        int d2 = p2 ? P2.rec(st) : -1;
        if (p2) P2.span(P2_DENSE_DN, d1, d2);
    } else {
        matvec(b, nt, L.ffn_up, nt.x, nt.ffnbuf, T, "ffn_up");
        k_relu_clamp_sqr<<<(size_t) (T * FFD + 255) / 256, 256, 0, st>>>(nt.ffnbuf, (size_t) T * FFD);
        int d1 = p2 ? P2.rec(st) : -1;
        if (p2) P2.span(P2_DENSE_UP, d0, d1);
        matvec(b, nt, L.ffn_down, nt.ffnbuf, nt.y, T, "ffn_down");
        int d2 = p2 ? P2.rec(st) : -1;
        if (p2) P2.span(P2_DENSE_DN, d1, d2);
    }
    int pfd1 = pfp ? PFP.rec(st) : -1;
    if (pfp) PFP.span(PFP_DENSE, pfd0, pfd1);
}

}  // namespace

// ------------------------------------------------------------ the Engine's Nano entry points

void Engine::nano_chunk(const int* tokens, int T, int pos0, bool prompt, bool want_logits) {
    static int chunk_seq = 0;
    const int my_chunk = chunk_seq++;
    for (int c = 0; c < (int) cb_.size(); ++c) {
        ck2(cudaSetDevice(cb_[c]->dev), "set device");
        nano_trunk_ensure(m_, *cb_[c], m_.cards[c], max_ctx_, c == 0);
    }
    // Share card 0's mapped all-reduce buffers with all cards
    NanoAllReduce* ar = cb_[0]->nano->ar;
    for (int c = 1; c < (int) cb_.size(); ++c) cb_[c]->nano->ar = ar;
    if (ar) {
        if (ar->tag > 0x70000000u) {
            std::memset(ar->flag_buf, 0, (size_t) 2 * NCARD * 16 * sizeof(unsigned));
            ar->tag = 0u;
        }
        *ar->err = 0u;
    }
    const unsigned tag_base = ar ? ar->tag : 0u;

    const auto temb0 = (nano_flags().pf_prof && prompt) ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    std::vector<float> emb((size_t) T * N);
    for (int t = 0; t < T; ++t) embed_token(tokens[t], pos0 + t, emb.data() + (size_t) t * N);
    if (nano_flags().pf_prof && prompt) pf_prof_state().host_emb_ms += ms_now(temb0);
    NanoShared sh;
    sh.final_ar_tag = tag_base;
    const bool prof = nano_flags().prof;
    on_cards_trunk(cb_, sh, ar, [&](int c) {
        CardBuf& b = *cb_[c];
        NanoTrunk& nt = *b.nano;
        const CardW& w = m_.cards[c];
        const cudaStream_t st = (cudaStream_t) b.st;
        NanoCtx X{m_, cb_, sh, pos0, prompt, 0, tag_base};
        const bool pc0 = prof && !prompt && c == 0;
        const bool p2 = nano_flags().prof2 && !prompt && c == 0;
        const bool pfp = nano_flags().pf_prof && prompt && c == 0;
        auto& P2 = prof2_state();
        auto& PFP = pf_prof_state();
        const auto tw0 = (p2 || pfp) ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (p2) P2.begin_tok(st);
        if (pfp) PFP.begin_chunk(st);
        std::chrono::steady_clock::time_point tp0;

        if (nt.tier) ck2(cudaEventRecord(b.fork, st), "tier init fork");
        int pf_e0 = pfp ? PFP.rec(st) : -1;
        ck2(cudaMemcpyAsync(nt.emb, emb.data(), emb.size() * sizeof(float), cudaMemcpyHostToDevice, st), "embedding upload");
        k_expand_emb<<<(T * N + 255) / 256, 256, 0, st>>>(nt.emb, nt.R, T);
        int pf_e1 = pfp ? PFP.rec(st) : -1;
        if (pfp) PFP.span(PFP_EMB, pf_e0, pf_e1);
        int ord = 0, gdp_ord = 0;
        for (int l = 0; l < NL; ++l) {
            const LayerW& L = w.L[l];
            const bool dsa = nano::is_dsa_block(l), dense = nano::is_dense_block(l), aonly = nano::is_attn_only_block(l);
            if (pfp) PFP.l_ev0[l] = PFP.rec(st);
            if (pc0) { ck2(cudaStreamSynchronize(st), "p"); tp0 = std::chrono::steady_clock::now(); }
            if (T == 1) {
                if (!dense && !aonly) {
                    int hm0 = p2 ? P2.rec(st) : -1;
                    int pfh0 = pfp ? PFP.rec(st) : -1;
                    k_hc_moe_attn_read_q8<<<2, N / 4, 0, st>>>(
                        nt.R,
                        L.hc_moe_read, L.pre_exp_norm, nt.xs, nt.xq_xs_tq, nt.xq_xs_td,
                        L.hc_read[0], L.attn_norm, nt.x, nt.xq_tq, nt.xq_td, m_.eps);
                    int hm1 = p2 ? P2.rec(st) : -1;
                    if (p2) P2.span(P2_HC_MOE, hm0, hm1);
                    int pfh1 = pfp ? PFP.rec(st) : -1;
                    if (pfp) PFP.span(PFP_HC, pfh0, pfh1);
                } else {
                    int ha0 = p2 ? P2.rec(st) : -1;
                    int pfh0 = pfp ? PFP.rec(st) : -1;
                    k_hc_read_q8<<<1, N / 4, 0, st>>>(nt.R, L.hc_read[0], L.attn_norm, m_.eps, nt.x, nt.xq_tq, nt.xq_td);
                    int ha1 = p2 ? P2.rec(st) : -1;
                    if (p2) P2.span(P2_HC_ATTN_R, ha0, ha1);
                    int pfh1 = pfp ? PFP.rec(st) : -1;
                    if (pfp) PFP.span(PFP_HC, pfh0, pfh1);
                }
            } else {
                if (!dense && !aonly) {
                    int hm0 = p2 ? P2.rec(st) : -1;
                    int pfh0 = pfp ? PFP.rec(st) : -1;
                    nano_hc_read(nt.R, L.hc_moe_read, L.pre_exp_norm, m_.eps, nt.xs, T, b.st);
                    int hm1 = p2 ? P2.rec(st) : -1;
                    if (p2) P2.span(P2_HC_MOE, hm0, hm1);
                    int pfh1 = pfp ? PFP.rec(st) : -1;
                    if (pfp) PFP.span(PFP_HC, pfh0, pfh1);
                }
            }
            if (const char* dp = nano_flags().dump_xs) {
                if (c == 0 && !dense && !aonly) {
                    static std::FILE* df = std::fopen(dp, "ab");
                    if (df) {
                        std::vector<float> row(N);
                        ck2(cudaMemcpyAsync(row.data(), nt.xs + (size_t) (T - 1) * N,
                                            (size_t) N * sizeof(float), cudaMemcpyDeviceToHost, st), "dumpxs d2h");
                        ck2(cudaStreamSynchronize(st), "dumpxs sync");
                        std::fwrite(row.data(), sizeof(float), N, df);
                        std::fflush(df);
                    }
                }
            }
            if (!dense && !aonly) {
                if (pc0) { ck2(cudaStreamSynchronize(st), "p"); tp0 = std::chrono::steady_clock::now(); }
                moe_route_early(X, L, w, c, T);
                if (pc0) { ck2(cudaStreamSynchronize(st), "p"); nt.prof_route_ms += ms_now(tp0); tp0 = std::chrono::steady_clock::now(); }
            }
            if (T > 1) {
                int ha0 = p2 ? P2.rec(st) : -1;
                int pfh0 = pfp ? PFP.rec(st) : -1;
                nano_hc_read(nt.R, L.hc_read[0], L.attn_norm, m_.eps, nt.x, T, b.st);
                int ha1 = p2 ? P2.rec(st) : -1;
                if (p2) P2.span(P2_HC_ATTN_R, ha0, ha1);
                int pfh1 = pfp ? PFP.rec(st) : -1;
                if (pfp) PFP.span(PFP_HC, pfh0, pfh1);
            }
            dbg_at(b, "hc_read", l);
            if (dsa)
                dsa_layer(X, L, w, c, l, ord++, T);
            else
                gdp_layer(X, L, w, c, l, gdp_ord++, T);
            dbg_at(b, "attn", l);
            if (pc0) { ck2(cudaStreamSynchronize(st), "p"); nt.prof_attn_ms += ms_now(tp0); tp0 = std::chrono::steady_clock::now(); }

            if (NCARD > 1) {
                int sa0 = p2 ? P2.rec(st) : -1;
                sum_cards_pair(cb_, sh, c, nt.part, nt.y, (size_t) T * N, nullptr, nullptr, 0, X.turn, X.ar_tag);
                int sa1 = p2 ? P2.rec(st) : -1;
                if (p2) P2.span(P2_SUM_A, sa0, sa1);
                if (pc0) { ck2(cudaStreamSynchronize(st), "p"); nt.prof_sum_attn_ms += ms_now(tp0); }
            }

            if (const char* dp = nano_flags().dump_allu) {
                if (c == 0 && my_chunk == 0) {
                    static std::FILE* df = std::fopen(dp, "ab");
                    if (df) {
                        std::vector<float> all((size_t) T * N);
                        ck2(cudaMemcpyAsync(all.data(), nt.y, (size_t) T * N * sizeof(float), cudaMemcpyDeviceToHost, st), "dumpallu d2h");
                        ck2(cudaStreamSynchronize(st), "dumpallu sync");
                        std::fwrite(all.data(), sizeof(float), all.size(), df);
                        std::fflush(df);
                    }
                }
            }
            if (const char* dp = nano_flags().dump_u) {
                if (c == 0) {
                    static std::FILE* df = std::fopen(dp, "ab");
                    if (df) {
                        std::vector<float> row(N);
                        ck2(cudaMemcpyAsync(row.data(), nt.y + (size_t) (T - 1) * N,
                                            (size_t) N * sizeof(float), cudaMemcpyDeviceToHost, st), "dumpu d2h");
                        ck2(cudaStreamSynchronize(st), "dumpu sync");
                        std::fwrite(row.data(), sizeof(float), N, df);
                        std::fflush(df);
                    }
                }
            }
            if (T == 1) {
                if (aonly) {
                    int haw0 = p2 ? P2.rec(st) : -1;
                    int pfh0 = pfp ? PFP.rec(st) : -1;
                    k_hc_write_f4<<<24, 32, 0, st>>>(nt.R, L.hc_mix[0], L.hc_write[0], nt.y, nullptr);
                    int haw1 = p2 ? P2.rec(st) : -1;
                    if (p2) P2.span(P2_HC_ATTN_W, haw0, haw1);
                    int pfh1 = pfp ? PFP.rec(st) : -1;
                    if (pfp) { PFP.span(PFP_HC, pfh0, pfh1); PFP.l_ev1[l] = pfh1; }
                    dbg_at(b, "hc_write0", l);
                    if (c == 0) dbg_r0(b, nt, "after attn write", l);
                    continue;
                }
                int haw0 = p2 ? P2.rec(st) : -1;
                int pfh0 = pfp ? PFP.rec(st) : -1;
                k_hc_write_read_q8<<<1, N / 4, 0, st>>>(nt.R, L.hc_mix[0], L.hc_write[0], nt.y,
                                                        L.hc_read[1], L.ffn_norm, m_.eps, nt.x, nt.xq_tq, nt.xq_td);
                int haw1 = p2 ? P2.rec(st) : -1;
                if (p2) P2.span(P2_HC_ATTN_W, haw0, haw1);
                int pfh1 = pfp ? PFP.rec(st) : -1;
                if (pfp) PFP.span(PFP_HC, pfh0, pfh1);
                dbg_at(b, "hc_write0", l);
                if (c == 0) dbg_r0(b, nt, "after attn write", l);
            } else {
                int haw0 = p2 ? P2.rec(st) : -1;
                int pfh0 = pfp ? PFP.rec(st) : -1;
                nano_hc_write(nt.R, L.hc_mix[0], L.hc_write[0], nt.y, T, b.st);
                int haw1 = p2 ? P2.rec(st) : -1;
                if (p2) P2.span(P2_HC_ATTN_W, haw0, haw1);
                int pfh1 = pfp ? PFP.rec(st) : -1;
                if (pfp) PFP.span(PFP_HC, pfh0, pfh1);
                dbg_at(b, "hc_write0", l);
                if (c == 0) dbg_r0(b, nt, "after attn write", l);
                if (aonly) {
                    if (pfp) PFP.l_ev1[l] = pfh1;
                    continue;
                }
                int hfr0 = p2 ? P2.rec(st) : -1;
                int pfh2 = pfp ? PFP.rec(st) : -1;
                nano_hc_read(nt.R, L.hc_read[1], L.ffn_norm, m_.eps, nt.x, T, b.st);
                int hfr1 = p2 ? P2.rec(st) : -1;
                if (p2) P2.span(P2_HC_FFN_R, hfr0, hfr1);
                int pfh3 = pfp ? PFP.rec(st) : -1;
                if (pfp) PFP.span(PFP_HC, pfh2, pfh3);
            }
            if (dense) {
                if (pc0) { ck2(cudaStreamSynchronize(st), "p"); tp0 = std::chrono::steady_clock::now(); }
                dense_layer(X, L, c, T);
                if (pc0) { ck2(cudaStreamSynchronize(st), "p"); nt.prof_moe_rest_ms += ms_now(tp0); }
            } else {
                moe_layer(X, L, w, c, l, T);
            }
            if (const char* dp = nano_flags().dump_allv) {
                if (c == 0) {
                    static std::FILE* df = std::fopen(dp, "ab");
                    if (df) {
                        std::vector<float> all((size_t) T * N);
                        ck2(cudaMemcpyAsync(all.data(), nt.y, (size_t) T * N * sizeof(float), cudaMemcpyDeviceToHost, st), "dumpallv d2h");
                        ck2(cudaStreamSynchronize(st), "dumpallv sync");
                        std::fwrite(all.data(), sizeof(float), all.size(), df);
                        std::fflush(df);
                    }
                }
            }
            if (const char* dp = nano_flags().dump_v) {
                if (c == 0) {
                    static std::FILE* df = std::fopen(dp, "ab");
                    if (df) {
                        std::vector<float> row(N);
                        ck2(cudaMemcpyAsync(row.data(), nt.y + (size_t) (T - 1) * N,
                                            (size_t) N * sizeof(float), cudaMemcpyDeviceToHost, st), "dumpv d2h");
                        ck2(cudaStreamSynchronize(st), "dumpv sync");
                        std::fwrite(row.data(), sizeof(float), N, df);
                        std::fflush(df);
                    }
                }
            }
            int hfw0 = p2 ? P2.rec(st) : -1;
            int pfh4 = pfp ? PFP.rec(st) : -1;
            if (T == 1) {
                const bool fuse_add = !dense && !nano_flags().dump_allv && !nano_flags().dump_v;
                k_hc_write_f4<<<24, 32, 0, st>>>(nt.R, L.hc_mix[1], L.hc_write[1], nt.y, fuse_add ? nt.part : nullptr);
            } else {
                nano_hc_write(nt.R, L.hc_mix[1], L.hc_write[1], nt.y, T, b.st);
            }
            int hfw1 = p2 ? P2.rec(st) : -1;
            if (p2) P2.span(P2_HC_FFN_W, hfw0, hfw1);
            int pfh5 = pfp ? PFP.rec(st) : -1;
            if (pfp) { PFP.span(PFP_HC, pfh4, pfh5); PFP.l_ev1[l] = pfh5; }
            dbg_at(b, "ffn+hc_write1", l);
            if (c == 0) dbg_r0(b, nt, "after ffn write", l);
            if (const char* dp = nano_flags().dump_allr) {
                if (c == 0 && my_chunk == 0) {
                    static std::FILE* df = std::fopen(dp, "ab");
                    if (df) {
                        std::vector<float> all((size_t) T * D);
                        ck2(cudaMemcpyAsync(all.data(), nt.R, (size_t) T * D * sizeof(float), cudaMemcpyDeviceToHost, st), "dumpallr d2h");
                        ck2(cudaStreamSynchronize(st), "dumpallr sync");
                        std::fwrite(all.data(), sizeof(float), all.size(), df);
                        std::fflush(df);
                    }
                }
            }
            if (const char* dp = nano_flags().dump_r) {
                if (c == 0) {
                    static std::FILE* df = std::fopen(dp, "ab");
                    if (df) {
                        std::vector<float> row(D);
                        ck2(cudaMemcpyAsync(row.data(), nt.R + (size_t) (T - 1) * D,
                                            (size_t) D * sizeof(float), cudaMemcpyDeviceToHost, st), "dumpr d2h");
                        ck2(cudaStreamSynchronize(st), "dumpr sync");
                        std::fwrite(row.data(), sizeof(float), D, df);
                        std::fflush(df);
                    }
                }
            }
        }
        const char* dump_head = nano_flags().dump_head;
        if (want_logits) {
            if (pc0) { ck2(cudaStreamSynchronize(st), "p"); tp0 = std::chrono::steady_clock::now(); }
            int hd0 = p2 ? P2.rec(st) : -1;
            if (T == 1) {
                k_hc_read_q8<<<1, N / 4, 0, st>>>(nt.R, w.head_read, w.head_norm, m_.eps,
                                                  (dump_head && c == 0) ? nt.x : nullptr, nt.xq_tq, nt.xq_td);
                matvec_q(b, nt, w.out, b.head_logits, 1, "output");
            } else {
                nano_hc_read(nt.R, w.head_read, w.head_norm, m_.eps, nt.x, T, b.st);
                matvec(b, nt, w.out, nt.x, b.head_logits, T, "output");
            }
            int hd1 = p2 ? P2.rec(st) : -1;
            if (p2) P2.span(P2_HEAD, hd0, hd1);
            if (pc0) { ck2(cudaStreamSynchronize(st), "p"); nt.prof_head_ms += ms_now(tp0); }
        }
        if (dump_head && c == 0) {
            if (!want_logits) nano_hc_read(nt.R, w.head_read, w.head_norm, m_.eps, nt.x, T, b.st);
            static std::FILE* df = std::fopen(dump_head, "ab");
            if (df) {
                std::vector<float> rows((size_t) T * N);
                ck2(cudaMemcpyAsync(rows.data(), nt.x, (size_t) T * N * sizeof(float), cudaMemcpyDeviceToHost, st), "dumphead d2h");
                ck2(cudaStreamSynchronize(st), "dumphead sync");
                for (int t = 0; t < T; ++t) {
                    const int32_t hdr[2] = {pos0 + t, tokens[t]};
                    std::fwrite(hdr, sizeof(int32_t), 2, df);
                    std::fwrite(rows.data() + (size_t) t * N, sizeof(float), N, df);
                }
                std::fflush(df);
            }
        }
        if (p2) {
            P2.end_tok(st, ms_now(tw0));
        } else if (pfp) {
            PFP.end_chunk(st, (cudaStream_t) b.st2, ms_now(tw0), T);
        } else if (!(NCARD == 1 && want_logits && !prompt && !prof)) {
            ck2(cudaStreamSynchronize(st), "chunk sync");
        }
        if (c == 0) sh.final_ar_tag = X.ar_tag;
    });
    if (ar) {
        ar->tag = sh.final_ar_tag;
        if (*ar->err) fail("GPU all-reduce timed out or aborted");
    }
    if (prof && cb_[0]->nano && !prompt) {
        NanoTrunk& nt = *cb_[0]->nano;
        nt.prof_tokens += T;
        if (nt.prof_tokens % 16 == 0 || nt.prof_tokens == 1) {
            const double inv = 1.0 / (double) nt.prof_tokens;
            const double tot = (nt.prof_attn_ms + nt.prof_sum_attn_ms + nt.prof_route_ms + nt.prof_stage_ms +
                                nt.prof_moe_exp_ms + nt.prof_moe_rest_ms + nt.prof_sum_moe_ms + nt.prof_head_ms) * inv;
            std::fprintf(stderr,
                         "nano prof (%ld tok, ms/tok): tot=%.2f | attn=%.2f sum_a=%.2f route=%.2f stage=%.2f (file=%.2f copy=%.2f dma=%.2f cpu=%.2f) exp=%.2f moe_rest=%.2f sum_m=%.2f head=%.2f\n",
                         nt.prof_tokens, tot, nt.prof_attn_ms * inv, nt.prof_sum_attn_ms * inv, nt.prof_route_ms * inv,
                         nt.prof_stage_ms * inv, g_prof_file_ms * inv, g_prof_copy_ms * inv, g_prof_dma_ms * inv,
                         nt.prof_cpu_moe_ms * inv, nt.prof_moe_exp_ms * inv, nt.prof_moe_rest_ms * inv,
                         nt.prof_sum_moe_ms * inv, nt.prof_head_ms * inv);
        }
    }
    if (nano_flags().tier_stats && cb_[0]->nano && cb_[0]->nano->tier) {
        NanoTrunk& nt = *cb_[0]->nano;
        if (nt.tier_picks)
            std::fprintf(stderr, "nano tier: picks %ld, VRAM hits %ld (%.1f%%), staged %ld experts, %.1f MiB staged (cumulative; RAM hits %ld, file misses %ld)\n",
                         nt.tier_picks, nt.tier_hits,
                         100.0 * (double) nt.tier_hits / (double) nt.tier_picks, nt.tier_staged,
                         (double) nt.tier_bytes / 1048576.0, nt.tier_ram_hits, nt.tier_file_misses);
        if (!prompt) {
            nt.dec_tier_toks += T;
            if (nt.dec_tier_toks % 64 == 0 && nt.dec_tier_picks > 0) {
                std::fprintf(stderr, "nano tier-dec (%ld tok): picks %ld, hits %ld (%.2f%%), miss/tok %.2f (ram %ld file %ld cpu %ld promo %ld) | hist 0:%ld 1:%ld 2:%ld 3:%ld 4:%ld 5:%ld 6+:%ld\n",
                             nt.dec_tier_toks, nt.dec_tier_picks, nt.dec_tier_hits,
                             100.0 * (double) nt.dec_tier_hits / (double) nt.dec_tier_picks,
                             (double) nt.dec_tier_staged / (double) nt.dec_tier_toks,
                             nt.dec_tier_ram_hits, nt.dec_tier_file_misses, nt.dec_cpu_experts, nt.dec_cpu_promos,
                             nt.dec_miss_hist[0], nt.dec_miss_hist[1], nt.dec_miss_hist[2],
                             nt.dec_miss_hist[3], nt.dec_miss_hist[4], nt.dec_miss_hist[5],
                             nt.dec_miss_hist[6] + nt.dec_miss_hist[7] + nt.dec_miss_hist[8] +
                             nt.dec_miss_hist[9] + nt.dec_miss_hist[10]);
            }
        }
    }
}

std::vector<int> Engine::nano_verify(const std::vector<int>& tokens) {
    const int T = (int) tokens.size();
    nano_chunk(tokens.data(), T, pos_, false, true);
    // Stream-ordered argmax + async D2H into pinned host buffers (fixes the cudaStreamNonBlocking
    // default-stream race where card 1's argmax had not completed before default-stream cudaMemcpy).
    for (int c = 0; c < NCARD; ++c) {
        CardBuf& b = *cb_[c];
        NanoTrunk& nt = *b.nano;
        const CardW& w = m_.cards[c];
        ck2(cudaSetDevice(b.dev), "set device");
        argmax(b.head_logits, w.v1 - w.v0, T, w.v0, b.best_v, b.best_i, b.am_keys, b.ring.err, b.st);
        ck2(cudaMemcpyAsync(nt.pin_bv, b.best_v, (size_t) T * sizeof(float), cudaMemcpyDeviceToHost, b.st), "best values");
        ck2(cudaMemcpyAsync(nt.pin_bi, b.best_i, (size_t) T * sizeof(int), cudaMemcpyDeviceToHost, b.st), "best tokens");
    }
    for (int c = 0; c < NCARD; ++c) {
        CardBuf& b = *cb_[c];
        ck2(cudaSetDevice(b.dev), "set device");
        ck2(cudaStreamSynchronize(b.st), "argmax sync");
    }
    std::vector<int> out(T);
    for (int t = 0; t < T; ++t) {
        int best = 0;
        for (int c = 1; c < NCARD; ++c)
            if (cb_[c]->nano->pin_bv[t] > cb_[best]->nano->pin_bv[t]) best = c;
        out[t] = cb_[best]->nano->pin_bi[t];
    }
    return out;
}

void Engine::nano_prefill(const std::vector<int>& tokens) {
    const int n = (int) tokens.size();
    const bool pfp = nano_flags().pf_prof;
    if (pfp) {
        ck2(cudaSetDevice(cb_[0]->dev), "pfp set device");
        pf_prof_state().begin_prefill();
    }
    int done = 0;
    while (done < n) {
        int rows = 64;
        for (int c = 0; c < (int) cb_.size(); ++c) {
            ck2(cudaSetDevice(cb_[c]->dev), "set device");
            nano_trunk_ensure(m_, *cb_[c], m_.cards[c], max_ctx_, c == 0);
            rows = std::min(rows, cb_[c]->nano->rows);
        }
        const int T = std::min(std::min(rows, MAXT), n - done);   // the shared GEMV/HC kernels are instantiated for T <= MAXT rows
        nano_chunk(tokens.data() + done, T, pos_, true, false);
        for (int i = 0; i < T; ++i) history_.push_back(tokens[done + i]);
        pos_ += T;
        done += T;
    }
    if (pfp) pf_prof_state().end_prefill(n);
}

void Engine::nano_reset() {
    for (int c = 0; c < (int) cb_.size(); ++c)
        if (cb_[c]->nano) {
            cudaSetDevice(cb_[c]->dev);
            nano_trunk_zero(*cb_[c], m_.cards[c]);
        }
    release_pages();
    history_.clear();
    pos_ = 0;
    set_images({});
}

}  // namespace fnx
