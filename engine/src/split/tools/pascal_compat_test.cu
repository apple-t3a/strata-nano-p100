// The Pascal (sm_60) fallbacks of src/pascal_compat.cuh against CPU references: the DP4A forms
// (exact integers), the ballot form of __match_any_sync (exact masks), and the three WMMA-tile
// element dots as f32 FMA loops (the same sequential order on both sides, so these compare to
// the last bit or a rounding whisker). Not a ctest on HIP; skips (77) without a GPU, in the
// split_qdot_golden style. On an sm_70+ build the header is empty and this test has nothing to
// check: it says so and passes (the fallbacks are not in that build).
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "pascal_compat.cuh"

namespace {

uint64_t rng_state = 0x9E3779B97F4A7C15ull;
uint64_t rnd() {   // splitmix64
    uint64_t z = (rng_state += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}
float frand(float lo, float hi) { return lo + (hi - lo) * (float) ((rnd() >> 40) * (1.0 / 16777216.0)); }

int failures = 0;
void check(bool ok, const char* what, int i, double got, double want) {
    if (!ok) {
        if (failures < 10) std::printf("FAIL %s [%d]: got %.17g want %.17g\n", what, i, got, want);
        ++failures;
    }
}

#if !FNX_HIP && FNX_ARCH < 70
__global__ void k_dp4a(const int* a, const int* b, const int* c, int* out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __dp4a(a[i], b[i], c[i]);   // the shadowed name itself: the software form
}
__global__ void k_dp4au(const unsigned* a, const unsigned* b, const unsigned* c, unsigned* out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __dp4a(a[i], b[i], c[i]);
}
__global__ void k_match(const unsigned* v, unsigned* out, unsigned mask) {
    out[threadIdx.x] = __match_any_sync(mask, v[threadIdx.x]);
}
__global__ void k_qk32(const __half* q, const __half* k, float* out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = fnx_qk32_s60(q + (size_t) i * 32, k + (size_t) i * 32);
}
__global__ void k_pv(const __half* p, const __half* v, float* out, int n, int ldv, int npos) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = fnx_pv_s60(p + (size_t) i * npos, v + (size_t) i * npos * ldv + i, ldv, npos);
}
__global__ void k_qsa(const __half* qh, const __half* ql, const __half* k, float* out, int n, int dim) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = fnx_qsa_dot_s60(qh + (size_t) i * dim, ql + (size_t) i * dim, k + (size_t) i * dim, dim);
}

template <typename T> T* dev(const std::vector<T>& h) {
    T* p = nullptr;
    if (cudaMalloc(&p, h.size() * sizeof(T)) != cudaSuccess) return nullptr;
    cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return p;
}

int dp4a_ref(int a, int b, int c) {
    int8_t a8[4], b8[4];
    std::memcpy(a8, &a, 4);
    std::memcpy(b8, &b, 4);
    return c + a8[0] * b8[0] + a8[1] * b8[1] + a8[2] * b8[2] + a8[3] * b8[3];
}
unsigned dp4au_ref(unsigned a, unsigned b, unsigned c) {
    uint8_t a8[4], b8[4];
    std::memcpy(a8, &a, 4);
    std::memcpy(b8, &b, 4);
    return c + (unsigned) (a8[0] * b8[0] + a8[1] * b8[1] + a8[2] * b8[2] + a8[3] * b8[3]);
}
#endif

}  // namespace

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("pascal_compat_test: no GPU, skipping\n");
        return 77;
    }
    cudaSetDevice(0);
#if FNX_HIP || FNX_ARCH >= 70
    std::printf("pascal_compat_test: FNX_ARCH %d has the instructions; the fallbacks are not in this build\n", FNX_ARCH);
    return 0;
#else
    // ---- dp4a, signed and unsigned: random words plus the byte patterns that stress the signs
    {
        const int n = 1 << 16;
        std::vector<int> a(n), b(n), c(n), out(n);
        std::vector<unsigned> au(n), bu(n), cu(n), outu(n);
        const unsigned edge[] = {0u, 0xFFFFFFFFu, 0x80808080u, 0x7F7F7F7Fu, 0x01010101u, 0x0F0F0F0Fu, 0x8001FF7Fu};
        for (int i = 0; i < n; ++i) {
            a[i] = (int) (uint32_t) rnd();
            b[i] = (int) (uint32_t) rnd();
            c[i] = (int) (uint32_t) rnd();
            if (i < (int) (sizeof(edge) / sizeof(edge[0]))) {
                a[i] = (int) edge[i];
                b[i] = (int) edge[(i + 3) % 7];
            }
            au[i] = (unsigned) a[i];
            bu[i] = (unsigned) b[i];
            cu[i] = (unsigned) c[i];
        }
        int *da = dev(a), *db = dev(b), *dc = dev(c), *dout = dev(out);
        unsigned *dau = dev(au), *dbu = dev(bu), *dcu = dev(cu), *doutu = dev(outu);
        if (!da || !db || !dc || !dout || !dau || !dbu || !dcu || !doutu) {
            std::printf("pascal_compat_test: allocation failed\n");
            return 77;
        }
        k_dp4a<<<(n + 255) / 256, 256>>>(da, db, dc, dout, n);
        k_dp4au<<<(n + 255) / 256, 256>>>(dau, dbu, dcu, doutu, n);
        if (cudaMemcpy(out.data(), dout, n * sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(outu.data(), doutu, n * sizeof(unsigned), cudaMemcpyDeviceToHost) != cudaSuccess) {
            std::printf("FAIL dp4a: copy back\n");
            ++failures;
        } else {
            for (int i = 0; i < n; ++i) {
                check(out[i] == dp4a_ref(a[i], b[i], c[i]), "dp4a signed", i, out[i], dp4a_ref(a[i], b[i], c[i]));
                check(outu[i] == dp4au_ref(au[i], bu[i], cu[i]), "dp4a unsigned", i, outu[i], dp4au_ref(au[i], bu[i], cu[i]));
            }
        }
    }
    // ---- match_any: value patterns over one warp, the returned mask against the CPU's grouping
    {
        std::vector<std::vector<unsigned>> cases;
        cases.push_back(std::vector<unsigned>(32, 7));                       // all one group
        std::vector<unsigned> distinct(32), pairs(32), bins(32), few(32);
        for (int i = 0; i < 32; ++i) {
            distinct[i] = (unsigned) i;
            pairs[i] = (unsigned) (i / 2);
            bins[i] = (unsigned) ((i * 37) % 5);                             // five interleaved groups
            few[i] = i < 3 ? 256u : (i < 20 ? 0u : 129u);                    // the topk shape: a bin per lane cluster
        }
        cases.push_back(distinct);
        cases.push_back(pairs);
        cases.push_back(bins);
        cases.push_back(few);
        for (const auto& cs : cases) {
            unsigned* dv = dev(cs);
            unsigned* dout = dev(std::vector<unsigned>(32, 0));
            if (!dv || !dout) {
                std::printf("pascal_compat_test: allocation failed\n");
                return 77;
            }
            k_match<<<1, 32>>>(dv, dout, 0xffffffffu);
            std::vector<unsigned> out(32);
            if (cudaMemcpy(out.data(), dout, 32 * sizeof(unsigned), cudaMemcpyDeviceToHost) != cudaSuccess) {
                std::printf("FAIL match_any: copy back\n");
                ++failures;
                continue;
            }
            for (int i = 0; i < 32; ++i) {
                unsigned want = 0;
                for (int j = 0; j < 32; ++j)
                    if (cs[j] == cs[i]) want |= 1u << j;
                check(out[i] == want, "match_any", i, out[i], want);
            }
            cudaFree(dv);
            cudaFree(dout);
        }
    }
    // ---- the WMMA tiles' elements: qk32, pv, qsa hi/lo, against sequential f32 references
    {
        const int n = 4096;
        std::vector<__half> q((size_t) n * 32), k((size_t) n * 32);
        std::vector<float> out(n);
        for (auto& h : q) h = __float2half_rn(frand(-2.f, 2.f));
        for (auto& h : k) h = __float2half_rn(frand(-2.f, 2.f));
        __half *dq = dev(q), *dk = dev(k);
        float* dout = dev(out);
        if (!dq || !dk || !dout) {
            std::printf("pascal_compat_test: allocation failed\n");
            return 77;
        }
        k_qk32<<<(n + 255) / 256, 256>>>(dq, dk, dout, n);
        if (cudaMemcpy(out.data(), dout, n * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
            std::printf("FAIL qk32: copy back\n");
            ++failures;
        } else {
            for (int i = 0; i < n; ++i) {
                float ref = 0.f;
                for (int d = 0; d < 32; ++d)
                    ref = fmaf(__half2float(q[(size_t) i * 32 + d]), __half2float(k[(size_t) i * 32 + d]), ref);
                check(std::fabs(out[i] - ref) <= 1e-5f * (1.f + std::fabs(ref)), "qk32", i, out[i], ref);
            }
        }
        cudaFree(dq);
        cudaFree(dk);
        cudaFree(dout);
    }
    {
        const int n = 1024, npos = 32, ldv = 264;   // AP_LD at HD 256
        std::vector<__half> p((size_t) n * npos), v((size_t) n * npos * ldv);
        std::vector<float> out(n);
        for (auto& h : p) h = __float2half_rn(frand(0.f, 1.f));
        for (auto& h : v) h = __float2half_rn(frand(-2.f, 2.f));
        __half *dp = dev(p), *dv = dev(v);
        float* dout = dev(out);
        if (!dp || !dv || !dout) {
            std::printf("pascal_compat_test: allocation failed\n");
            return 77;
        }
        k_pv<<<(n + 255) / 256, 256>>>(dp, dv, dout, n, ldv, npos);
        if (cudaMemcpy(out.data(), dout, n * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
            std::printf("FAIL pv: copy back\n");
            ++failures;
        } else {
            for (int i = 0; i < n; ++i) {
                float ref = 0.f;
                for (int j = 0; j < npos; ++j)
                    ref = fmaf(__half2float(p[(size_t) i * npos + j]), __half2float(v[(size_t) i * npos * ldv + (size_t) j * ldv + i]), ref);
                check(std::fabs(out[i] - ref) <= 1e-5f * (1.f + std::fabs(ref)), "pv", i, out[i], ref);
            }
        }
        cudaFree(dp);
        cudaFree(dv);
        cudaFree(dout);
    }
    {
        const int n = 2048, dim = 128;   // QSA_DIM
        std::vector<__half> qh((size_t) n * dim), ql((size_t) n * dim), k((size_t) n * dim);
        std::vector<float> out(n);
        for (int i = 0; i < n; ++i)
            for (int d = 0; d < dim; ++d) {
                const float x = frand(-2.f, 2.f);
                const __half h = __float2half_rn(x);
                qh[(size_t) i * dim + d] = h;
                ql[(size_t) i * dim + d] = __float2half_rn(x - __half2float(h));
                k[(size_t) i * dim + d] = __float2half_rn(frand(-1.f, 1.f));
            }
        __half *dqh = dev(qh), *dql = dev(ql), *dk = dev(k);
        float* dout = dev(out);
        if (!dqh || !dql || !dk || !dout) {
            std::printf("pascal_compat_test: allocation failed\n");
            return 77;
        }
        k_qsa<<<(n + 255) / 256, 256>>>(dqh, dql, dk, dout, n, dim);
        if (cudaMemcpy(out.data(), dout, n * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
            std::printf("FAIL qsa_dot: copy back\n");
            ++failures;
        } else {
            for (int i = 0; i < n; ++i) {
                float hi = 0.f, lo = 0.f;
                for (int d = 0; d < dim; ++d) {
                    hi = fmaf(__half2float(qh[(size_t) i * dim + d]), __half2float(k[(size_t) i * dim + d]), hi);
                    lo = fmaf(__half2float(ql[(size_t) i * dim + d]), __half2float(k[(size_t) i * dim + d]), lo);
                }
                const float ref = hi + lo;
                check(std::fabs(out[i] - ref) <= 1e-5f * (1.f + std::fabs(ref)), "qsa_dot", i, out[i], ref);
            }
        }
        cudaFree(dqh);
        cudaFree(dql);
        cudaFree(dk);
        cudaFree(dout);
    }
    if (failures) {
        std::printf("pascal_compat_test: %d failures\n", failures);
        return 1;
    }
    std::printf("pascal_compat_test: PASS (dp4a signed/unsigned, match_any, qk32, pv, qsa_dot)\n");
    return 0;
#endif
}
