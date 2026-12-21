// Pure host check of the layout adapter's ordering, byte ranges, and rejection
// of invalid shapes. No model, CUDA runtime, or GPU is required.
#include "qwen4_tensors.hpp"
#include "tensor_convert.hpp"
#include <iostream>

using namespace fnx;

static void check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

int main() {
    try {
        std::map<std::string, Tensor> ts;
        // beta rows are +1, alpha rows -2. Splitting the halves in reverse
        // would pass shape checks but change the recurrent update.
        std::vector<uint8_t> bytes(size_t(N) * NVH * 2 / 32 * 34);
        for (size_t b = 0; b < bytes.size() / 34; ++b) {
            const uint16_t scale = 0x3c00;  // f16 1
            std::memcpy(bytes.data() + b * 34, &scale, 2);
            std::memset(bytes.data() + b * 34 + 2, b < size_t(N) * NVH / 32 ? 1 : 254, 32);
        }
        Tensor t;
        t.name = "blk.0.ssm_beta_alpha.weight";
        t.type = T_Q8_0; t.ne[0] = N; t.ne[1] = 2 * NVH; t.n_dims = 2;
        t.data = bytes.data(); t.nbytes = bytes.size(); t.shard = 0; t.offset = 4096;
        ts[t.name] = t;
        qwen4::unfuse(ts);
        auto beta = ts.at("blk.0.ssm_beta.weight"), alpha = ts.at("blk.0.ssm_alpha.weight");
        check(ts.size() == 2 && !ts.count(t.name), "fused entry was not replaced");
        check(beta.data == bytes.data() && alpha.data == bytes.data() + bytes.size() / 2, "mapped row ranges");
        check(alpha.offset == 4096 + bytes.size() / 2 && alpha.shard == 0, "staging file range");
        std::vector<uint8_t> a, b;
        conv::convert(beta, T_F32, b); conv::convert(alpha, T_F32, a);
        for (size_t i = 0; i < b.size() / 4; ++i) {
            float bv, av;
            std::memcpy(&bv, b.data() + 4 * i, 4); std::memcpy(&av, a.data() + 4 * i, 4);
            check(bv == 1 && av == -2, "beta/alpha numerical order");
        }
        check(beta.shard == -1 && alpha.shard == -1, "converted tensors must bypass file staging");
        ts.clear(); t.ne[1]--; ts[t.name] = t;
        bool rejected = false;
        try { qwen4::unfuse(ts); } catch (const std::runtime_error&) { rejected = true; }
        check(rejected, "malformed shape accepted");
        ts.clear(); ++t.ne[1]; ts[t.name] = t; ts["blk.0.ssm_beta.weight"] = t;
        rejected = false;
        try { qwen4::unfuse(ts); } catch (const std::runtime_error&) { rejected = true; }
        check(rejected, "ambiguous fused/separate layout accepted");
        std::cout << "Qwen4 fused layout: numerical beta/alpha order, mapping/staging offsets, converted ownership, malformed and ambiguous rejection PASS\n";
        return 0;
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
