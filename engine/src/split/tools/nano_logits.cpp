// nano_logits: phase 7's terminal-check driver for the Nano trunk. fnx_run's logits mode does
// the same job but its translation unit is POSIX-only (dlfcn.h/unistd.h) and has never built
// on Windows; this driver is the portable subset: teacher-forced top-64 logits in
// fnx_logref's .lgr format, the prompt through the prompt path (FNX_PREFILL=1) or in windows
// of MAXT, then the reference continuation in windows of T. Compare with lgr_compare's
// definitions (see the phase report's compare_lgr.py).
//
// usage: split_nano_logits MODEL.gguf PROMPT.bin CONT.lgr T OUT.lgr
#include "../src/engine.hpp"
#include "ref_tokens.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 6) {
        std::fprintf(stderr, "usage: split_nano_logits MODEL.gguf PROMPT.bin CONT.lgr T OUT.lgr\n");
        return 2;
    }
    try {
        fnx::Model m(argv[1]);
        const std::vector<int> prompt = ref_tokens(argv[2]);
        const int T = std::atoi(argv[4]);
        if (T < 1 || T > fnx::MAXT) { std::fprintf(stderr, "T: 1..%d\n", fnx::MAXT); return 2; }
        std::vector<int> cont;
        {
            std::FILE* f = std::fopen(argv[3], "rb");
            char magic[4];
            uint32_t k = 0;
            int32_t np = 0, ns = 0;
            if (!f || std::fread(magic, 1, 4, f) != 4 || std::memcmp(magic, "LGR1", 4) || std::fread(&k, 4, 1, f) != 1 ||
                std::fread(&np, 4, 1, f) != 1) { std::fprintf(stderr, "%s: not an .lgr file\n", argv[3]); return 1; }
            std::vector<int32_t> pr((size_t) np);
            if (std::fread(pr.data(), 4, pr.size(), f) != pr.size() || std::fread(&ns, 4, 1, f) != 1) return 1;
            if (std::vector<int>(pr.begin(), pr.end()) != prompt) { std::fprintf(stderr, "the .lgr file has another prompt\n"); return 1; }
            for (int i = 0; i < ns; ++i) {
                int32_t tok;
                if (std::fread(&tok, 4, 1, f) != 1) return 1;
                cont.push_back(tok);
                std::fseek(f, 4 + (long) k * 8, SEEK_CUR);
            }
            std::fclose(f);
        }
        fnx::Engine e(m, 4096, 1);
        constexpr uint32_t K = 64;
        std::FILE* out = std::fopen(argv[5], "wb");
        if (!out) { std::perror(argv[5]); return 1; }
        const int32_t np = (int32_t) prompt.size(), ns = (int32_t) cont.size();
        std::fwrite("LGR1", 1, 4, out);
        std::fwrite(&K, 4, 1, out);
        std::fwrite(&np, 4, 1, out);
        for (int t : prompt) { const int32_t v = t; std::fwrite(&v, 4, 1, out); }
        std::fwrite(&ns, 4, 1, out);
        int written = 0;
        auto put_rows = [&](const std::vector<float>& lg, int vocab, int r0, int r1) {
            for (int r = r0; r < r1 && written < ns; ++r, ++written) {
                const float* row = lg.data() + (size_t) r * vocab;
                float mx = -INFINITY;
                for (int i = 0; i < vocab; ++i) mx = std::max(mx, row[i]);
                double s = 0;
                for (int i = 0; i < vocab; ++i) s += std::exp((double) row[i] - mx);
                const float lse = (float) (mx + std::log(s));
                std::vector<int> idx((size_t) vocab);
                std::iota(idx.begin(), idx.end(), 0);
                std::partial_sort(idx.begin(), idx.begin() + K, idx.end(),
                                  [&](int a, int b) { return row[a] > row[b] || (row[a] == row[b] && a < b); });
                const int32_t taken = cont[(size_t) written];
                std::fwrite(&taken, 4, 1, out);
                std::fwrite(&lse, 4, 1, out);
                for (uint32_t k2 = 0; k2 < K; ++k2) {
                    const int32_t id = idx[k2];
                    std::fwrite(&id, 4, 1, out);
                    std::fwrite(&row[id], 4, 1, out);
                }
            }
        };
        const int vocab = m.cards[fnx::NCARD - 1].v1;
        const bool prefill = std::getenv("FNX_PREFILL") && std::atoi(std::getenv("FNX_PREFILL")) != 0;
        if (prefill) {
            const auto t0 = std::chrono::steady_clock::now();
            e.prefill(std::vector<int>(prompt.begin(), prompt.end() - 1));
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::fprintf(stderr, "prefill: %zu tokens in %.2f s (%.0f tok/s)\n", prompt.size() - 1, s, (prompt.size() - 1) / s);
            e.window({prompt.back()});
            put_rows(e.last_logits(1), vocab, 0, 1);
        } else
            for (size_t i = 0; i < prompt.size(); i += fnx::MAXT) {
                std::vector<int> w(prompt.begin() + i, prompt.begin() + std::min(prompt.size(), i + fnx::MAXT));
                e.window(w);
                if (i + w.size() == prompt.size()) put_rows(e.last_logits((int) w.size()), vocab, (int) w.size() - 1, (int) w.size());
            }
        for (int j = 0; j + 1 < ns; j += T) {
            std::vector<int> w(cont.begin() + j, cont.begin() + std::min(ns - 1, j + T));
            e.window(w);
            put_rows(e.last_logits((int) w.size()), vocab, 0, (int) w.size());
        }
        if (std::fclose(out) != 0) { std::fprintf(stderr, "logits: %s: close failed\n", argv[5]); return 1; }
        std::fprintf(stderr, "logits: %d prompt tokens, %d steps in windows of %d (%s)\n", np, written, T,
                     prefill ? "prefill" : "windows");
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "nano_logits: %s\n", ex.what());
        return 1;
    }
}
