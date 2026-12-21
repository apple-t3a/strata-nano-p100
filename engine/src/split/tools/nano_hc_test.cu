// Mistral 5 Nano's hyper-connection kernels (src/nano_hc.cuh) against CPU references of the
// formulas in llama.cpp's nemochonk trunk: a read is the streams' weighted sum under one
// RMSNorm, a write is the [HC][HC] mix (stored [in][out]) plus the rank-1 update. The CPU
// references accumulate in double, so the checks are tolerances, not bits: the GPU sums the
// streams in order but its square sum is a block reduction's. With a GGUF path the case runs
// again on layer 0's real hc tensors out of the file, which is what pins the mix's stored
// orientation and the f16 bits. Not a ctest on HIP; skips (77) without a GPU.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "gguf.hpp"
#include "model.hpp"

using namespace fnx;

#include "nano_hc.cuh"

namespace {

uint64_t rng_state = 0x2545F4914F6CDD1Dull;
uint64_t rnd() {   // splitmix64
    uint64_t z = (rng_state += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}
float frand(float lo, float hi) { return lo + (hi - lo) * (float) ((rnd() >> 40) * (1.0 / 16777216.0)); }

int failures = 0;
void check_close(const char* what, int idx, double got, double want, double tol) {
    if (!(std::fabs(got - want) <= tol)) {
        if (failures < 10) std::printf("FAIL %s [%d]: got %.9g want %.9g (tol %.3g)\n", what, idx, got, want, tol);
        ++failures;
    }
}

template <class T> T* dnew(size_t n) {
    T* p = nullptr;
    if (cudaMalloc(&p, n * sizeof(T)) != cudaSuccess) throw std::runtime_error("cudaMalloc");
    return p;
}
template <class T> void dtoh(T* h, const T* d, size_t n) {
    if (cudaMemcpy(h, d, n * sizeof(T), cudaMemcpyDeviceToHost) != cudaSuccess) throw std::runtime_error("cudaMemcpy D2H");
}
template <class T> void htod(T* d, const T* h, size_t n) {
    if (cudaMemcpy(d, h, n * sizeof(T), cudaMemcpyHostToDevice) != cudaSuccess) throw std::runtime_error("cudaMemcpy H2D");
}

// one case: random (or the caller's) weights, T tokens of random streams; read, then a write
// with a random update, then a second read of the written streams, each step against its CPU
// reference. eps as the GGUF's kind of value.
void run_case(const char* name, const float* read_w, const float* norm_w, const uint16_t* mix_bits, const float* write_w,
              float eps, int T) {
    std::vector<float> R((size_t) T * D), u((size_t) T * N);
    for (float& v : R) v = frand(-1.f, 1.f);
    for (float& v : u) v = frand(-1.f, 1.f);
    float *dR = dnew<float>(R.size()), *du = dnew<float>(u.size()), *dmix = dnew<float>((size_t) T * N);
    float *dread = dnew<float>(HC), *dnorm = dnew<float>(N), *dwrite = dnew<float>(HC);
    uint16_t* dmixw = dnew<uint16_t>((size_t) HC * HC);
    htod(dR, R.data(), R.size());
    htod(du, u.data(), u.size());
    htod(dread, read_w, HC);
    htod(dnorm, norm_w, N);
    htod(dwrite, write_w, HC);
    htod(dmixw, mix_bits, (size_t) HC * HC);

    std::vector<double> mixv((size_t) HC * HC);
    for (size_t i = 0; i < mixv.size(); ++i) mixv[i] = __half2float(__ushort_as_half(mix_bits[i]));
    auto ref_read = [&](const std::vector<float>& streams, std::vector<double>& out) {
        out.assign((size_t) T * N, 0.0);
        for (int t = 0; t < T; ++t) {
            double ss = 0.0;
            for (int i = 0; i < N; ++i) {
                double v = 0.0;
                for (int c = 0; c < HC; ++c) v += (double) read_w[c] * streams[(size_t) t * D + (size_t) c * N + i];
                out[(size_t) t * N + i] = v;
                ss += v * v;
            }
            const double rs = 1.0 / std::sqrt(ss / N + eps);
            for (int i = 0; i < N; ++i) out[(size_t) t * N + i] *= rs * norm_w[i];
        }
    };

    std::vector<float> got((size_t) T * N);
    std::vector<double> want;
    nano_hc_read(dR, dread, dnorm, eps, dmix, T, nullptr);
    if (cudaDeviceSynchronize() != cudaSuccess) throw std::runtime_error("nano_hc_read launch");
    dtoh(got.data(), dmix, got.size());
    ref_read(R, want);
    for (size_t i = 0; i < got.size(); ++i) check_close(name, (int) i, got[i], want[i], 2e-5 + 2e-5 * std::fabs(want[i]));

    nano_hc_write(dR, dmixw, dwrite, du, T, nullptr);
    if (cudaDeviceSynchronize() != cudaSuccess) throw std::runtime_error("nano_hc_write launch");
    std::vector<float> Rw(R.size());
    dtoh(Rw.data(), dR, Rw.size());
    for (int t = 0; t < T; ++t)
        for (int i = 0; i < N; ++i)
            for (int c = 0; c < HC; ++c) {
                double v = (double) write_w[c] * u[(size_t) t * N + i];
                for (int j = 0; j < HC; ++j) v += mixv[(size_t) j + HC * c] * R[(size_t) t * D + (size_t) j * N + i];
                check_close("write", t * D + c * N + i, Rw[(size_t) t * D + (size_t) c * N + i], v, 2e-5 + 2e-5 * std::fabs(v));
            }

    nano_hc_read(dR, dread, dnorm, eps, dmix, T, nullptr);
    if (cudaDeviceSynchronize() != cudaSuccess) throw std::runtime_error("nano_hc_read 2 launch");
    dtoh(got.data(), dmix, got.size());
    ref_read(Rw, want);
    for (size_t i = 0; i < got.size(); ++i) check_close("read-after-write", (int) i, got[i], want[i], 2e-5 + 2e-5 * std::fabs(want[i]));

    cudaFree(dR), cudaFree(du), cudaFree(dmix), cudaFree(dread), cudaFree(dnorm), cudaFree(dwrite), cudaFree(dmixw);
    std::printf("%s (T=%d): done\n", name, T);
}

}  // namespace

int main(int argc, char** argv) {
    int dev = 0;
    if (cudaGetDeviceCount(&dev) != cudaSuccess || dev == 0) {
        std::printf("nano_hc_test: no GPU, skipping\n");
        return 77;
    }
    cudaSetDevice(0);
    try {
        const float eps = 1e-6f;
        std::vector<float> read_w(HC), write_w(HC), norm_w(N);
        std::vector<uint16_t> mix_bits((size_t) HC * HC);
        for (float& v : read_w) v = frand(-1.f, 1.f);
        for (float& v : write_w) v = frand(-1.f, 1.f);
        for (float& v : norm_w) v = frand(0.5f, 1.5f);
        for (uint16_t& b : mix_bits) b = __half_as_ushort(__float2half(frand(-1.f, 1.f)));
        for (int T : {1, 5, 16}) run_case("synthetic", read_w.data(), norm_w.data(), mix_bits.data(), write_w.data(), eps, T);

        if (argc > 1) {   // the real file: layer 0's attention read/mix/write and norm
            Gguf g(argv[1]);
            auto take = [&](const char* nm) {
                const Tensor* t = g.find(nm);
                if (!t) throw std::runtime_error(std::string("nano_hc_test: no tensor ") + nm);
                return t;
            };
            const Tensor* rd = take("blk.0.hc_attn_read.weight");
            const Tensor* mx = take("blk.0.hc_attn_mix.weight");
            const Tensor* wr = take("blk.0.hc_attn_write.weight");
            const Tensor* no = take("blk.0.attn_norm.weight");
            run_case("gguf blk.0", (const float*) rd->data, (const float*) no->data, (const uint16_t*) mx->data,
                     (const float*) wr->data, eps, 4);
        }
    } catch (const std::exception& e) {
        std::printf("nano_hc_test: FAILED: %s\n", e.what());
        return 1;
    }
    std::printf("nano_hc_test: %s (%d failures)\n", failures ? "FAILED" : "ok", failures);
    return failures ? 1 : 0;
}
