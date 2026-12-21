// Mistral 5 Nano's hyper-connections (phase 6). Nano's streams are not the low-rank down/up of
// hc.cuh: a read is a plain weighted sum of the HC streams followed by one RMSNorm, and a write
// is a full [HC][HC] mix plus a rank-1 update. The formulas are llama.cpp's nemochonk trunk
// (src/models/nemochonk.cpp, read 2026-12-18):
//   read:  x[t][i]    = rmsnorm_i( sum_c read[c] * R[t][c][i] ) * norm[i]
//   write: R[t][c][i] = sum_j mix[j + HC * c] * R[t][j][i] + write[c] * u[t][i]
// The mix tensor is stored [in][out]: ggml_mul_mat(mix, streams) sums over the tensor's first
// index, so the stored element at j + HC * c scales stream j into stream c (the transpose of
// the mathematical [out][in] reading). rmsnorm is ggml's: the mean of squares over the summed
// vector, eps inside the root, then the norm weights. R is the engine's stream block, [T][D]
// with stream c at R[t * D + c * N + i], the layout hc_read takes; `mixed` is [T][N].
//
// The interface is the trunk's: where the Flash trunk calls hc_read for a sublayer's read and
// folds the sublayer's output back with the next read's bo / inj terms, a Nano layer calls
// nano_hc_read (with the sublayer's read weights and norm) and nano_hc_write (with its mix and
// write weights) as two separate steps, because Nano has no inject rows and no bo term. The
// MoE shortcut read is a second nano_hc_read on the same streams, taken before the attention
// write (llama reads it at the sublayer's start). Included by kernels.cu under FNX_NANO and by
// tools/nano_hc_test.cu, which checks both kernels against CPU references.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#if FNX_NANO

namespace {

// one block a token: the summed vector is N floats of shared memory, its square sum a block
// reduction; the accumulation over the streams is in stream order, the square sum's order is
// the reduction's, so the read's bits are the reduction's, not a sequential sum's
__global__ void k_nano_hc_read(const float* __restrict__ R, const float* __restrict__ read, const float* __restrict__ norm,
                               float eps, float* __restrict__ mixed) {
    __shared__ float xs[N];
    __shared__ float red[32];
    const int t = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const float* Rt = R + (size_t) t * D;
    float ss = 0.f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        float v = 0.f;
#pragma unroll
        for (int c = 0; c < HC; ++c) v = fmaf(read[c], Rt[(size_t) c * N + i], v);
        xs[i] = v;
        ss += v * v;
    }
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        ss = lane < (int) (blockDim.x / 32) ? red[lane] : 0.f;
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        if (lane == 0) red[0] = rsqrtf(ss / (float) N + eps);
    }
    __syncthreads();
    const float rs = red[0];
    float* mt = mixed + (size_t) t * N;
    for (int i = threadIdx.x; i < N; i += blockDim.x) mt[i] = xs[i] * rs * norm[i];
}

// one thread an element: it reads the element's HC values, makes every stream's new value and
// writes them back, so the in-place update never reads a value it has already replaced
__global__ void k_nano_hc_write(float* __restrict__ R, const uint16_t* __restrict__ mix, const float* __restrict__ write,
                                const float* __restrict__ u) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (i >= N) return;
    float* Rt = R + (size_t) t * D;
    float r[HC];
#pragma unroll
    for (int c = 0; c < HC; ++c) r[c] = Rt[(size_t) c * N + i];
    const float ut = u[(size_t) t * N + i];
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        float v = write[c] * ut;
#pragma unroll
        for (int j = 0; j < HC; ++j) v = fmaf(__half2float(__ushort_as_half(mix[j + HC * c])), r[j], v);
        Rt[(size_t) c * N + i] = v;
    }
}

}  // namespace

// the sublayer's read: R's streams -> mixed (see the header). T rows at once (a window of up to
// MAXT in decode, a chunk in the prompt path)
inline void nano_hc_read(float* R, const float* read, const float* norm, float eps, float* mixed, int T, cudaStream_t st) {
    if (T <= 0) return;
    k_nano_hc_read<<<T, 256, 0, st>>>(R, read, norm, eps, mixed);
}

// the sublayer's write: R's streams take the mix and the rank-1 update of the sublayer's output
// u ([T][N])
inline void nano_hc_write(float* R, const uint16_t* mix, const float* write, const float* update, int T, cudaStream_t st) {
    if (T <= 0) return;
    const dim3 g((N + 255) / 256, T);
    k_nano_hc_write<<<g, 256, 0, st>>>(R, mix, write, update);
}

#endif   // FNX_NANO
