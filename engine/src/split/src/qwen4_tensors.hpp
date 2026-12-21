// Qwen4's merged GGUF rows as the separate tensors the split loader reads.
// Layouts follow ggml-org/llama.cpp src/models/qwen4exp.cpp create_merged:
// [down | inject], [qkv | gate], [beta | alpha] (beta is FIRST).
#pragma once

#include "model.hpp"
#include <stdexcept>

namespace fnx::qwen4 {

inline void split_rows(std::map<std::string, Tensor>& ts, const std::string& src,
                       const std::string& first, const std::string& second,
                       int width, int first_rows, int second_rows) {
    const auto it = ts.find(src);
    if (it == ts.end()) return;   // also accept the older, separate layout
    const Tensor t = it->second;
    if (t.n_dims != 2 || t.ne[0] != width || t.ne[1] != first_rows + second_rows || t.ne[2] != 1 || t.ne[3] != 1 ||
        width % type_info(t.type).block || t.nbytes != t.row_bytes() * (first_rows + second_rows))
        throw std::runtime_error("qwen4: malformed fused tensor " + src);
    if (ts.count(first) || ts.count(second))
        throw std::runtime_error("qwen4: both fused and separate tensors for " + src);
    Tensor a = t, b = t;
    a.name = first;
    a.ne[1] = first_rows;
    a.nbytes = a.row_bytes() * first_rows;
    b.name = second;
    b.ne[1] = second_rows;
    b.nbytes = b.row_bytes() * second_rows;
    b.data += a.nbytes;
    b.offset += a.nbytes;   // Stager reads file offsets, not only mapped pointers
    ts.emplace(a.name, a);
    ts.emplace(b.name, b);
    ts.erase(it);
}

inline void unfuse(std::map<std::string, Tensor>& ts) {
    // The embedded MTP block is not part of the 40-layer trunk.
    for (int l = 0; l < NL; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        for (const char* hc : {"hc_attn_", "hc_ffn_"}) {
            const std::string h = p + hc;
            split_rows(ts, h + "down_inject.weight", h + "down.weight", h + "inject.weight", D, LR, HC);
        }
        if (!is_attn(l)) {
            split_rows(ts, p + "attn_qkv_gate.weight", p + "attn_qkv.weight", p + "attn_gate.weight",
                       N, (2 * NKH + NVH) * HS, NVH * HS);
            split_rows(ts, p + "ssm_beta_alpha.weight", p + "ssm_beta.weight", p + "ssm_alpha.weight", N, NVH, NVH);
        }
    }
}

}  // namespace fnx::qwen4
