// Mistral 5 Nano's (nemochonk) GGUF tensors as the split loader will read them: the correspondence table
// between the file's tensor names and the FNX_NANO geometry in model.hpp, plus the validator the CPU tensor
// test runs against the real file. Unlike Qwen4's GGUF nothing here is fused (q/k/v, beta/alpha and the HC
// parts are all stored separately), so this header's work is the table and its check, not a split.
// Shapes and types are this file's own, cross-checked three ways in phase 1 (params.json, a probe of all
// 1,048 tensors, llama.cpp's nemochonk.cpp). Dims are the file's as stored: its writer kept most tensors
// at n_dims 4 with trailing 1s (only the big matrices are 2), and the table records them that way because
// the loader's checks compare them as stored. The one type exception: the down experts of blk.3 and blk.4
// are Q2_K, not IQ2_XXS (the quantizer's choice). The table keeps that strict, so a re-quantized file with
// a different exception set fails loudly instead of loading silently different bytes.
#pragma once

#include "model.hpp"
#include <initializer_list>
#include <stdexcept>

namespace fnx::nano {

// what model.hpp's geometry block does not name
constexpr int VOCAB = 262144;    // nemochonk.vocab_size (tokenizer.ggml.tokens holds the same count)
constexpr int LATENT = 768;      // nemochonk.moe_latent_size: the routed experts' in/out width
constexpr int GDP_VHS = 64;      // the GDP value heads' size (the key heads' is model.hpp's HS)
constexpr int GDP_HH = 3;        // GDP Householder stages: k rows are NKH * HS * GDP_HH, v rows NVH * GDP_VHS * GDP_HH, beta rows NVH * GDP_HH
constexpr int GDP_INNER = NVH * GDP_VHS;                 // 1536: ssm.inner_size, the GDP output projection's input width
constexpr int CONV_K = 4;                                // ssm.conv_kernel
constexpr int CONV_CH = N + NKH * HS * GDP_HH + GDP_INNER * GDP_HH;   // 16896: ssm_conv1d's channels (the q, k and v rows)
constexpr int NGDP = 32, NDSA = 8, NMOE = 28, NDENSE = 4, NATTN_ONLY = 8;   // the trunk's sublayer counts

// the trunk's block pattern in this GGUF, measured block by block in phase 1 (it is the architecture's
// pattern from params.json, not a property of the quantization): the DSA blocks, the blocks whose FFN
// sublayer is the dense FFN, and the blocks with no FFN sublayer at all. Every other block is GDP + MoE.
inline bool in_set(int l, std::initializer_list<int> s) {
    for (const int x : s)
        if (x == l) return true;
    return false;
}
inline bool is_dsa_block(int l) { return in_set(l, {3, 7, 12, 17, 22, 27, 32, 36}); }
inline bool is_dense_block(int l) { return in_set(l, {0, 1, 38, 39}); }
inline bool is_attn_only_block(int l) { return in_set(l, {2, 6, 11, 16, 21, 26, 31, 35}); }

// one expected tensor: its name after "blk.<l>." (the whole name for a global tensor), its dims and its type
struct Spec {
    const char* suffix;
    int64_t ne[4];
    int n_dims;
    uint32_t type;
};

inline const Spec kGlobal[] = {
    {"token_embd.weight", {N, VOCAB, 1, 1}, 2, T_Q8_0},
    {"output.weight", {N, VOCAB, 1, 1}, 2, T_Q8_0},
    {"output_norm.weight", {N, 1, 1, 1}, 4, T_F32},
    {"hc_head_read.weight", {HC, 1, 1, 1}, 4, T_F32},
};
// every block: the attention sublayer's norm and its hyper-connection read/mix/write
inline const Spec kCommon[] = {
    {"attn_norm.weight", {N, 1, 1, 1}, 4, T_F32},
    {"hc_attn_read.weight", {HC, 1, 1, 1}, 4, T_F32},
    {"hc_attn_mix.weight", {HC, HC, 1, 1}, 4, T_F16},
    {"hc_attn_write.weight", {HC, 1, 1, 1}, 4, T_F32},
};
// GDP (gated delta product): q/k/v are separate, the Householder stages folded into the k/v row counts
inline const Spec kGdp[] = {
    {"attn_q.weight", {N, N, 1, 1}, 2, T_Q8_0},
    {"attn_k.weight", {N, NKH * HS * GDP_HH, 1, 1}, 2, T_Q8_0},
    {"attn_v.weight", {N, NVH * GDP_VHS * GDP_HH, 1, 1}, 2, T_Q8_0},
    {"attn_output.weight", {GDP_INNER, N, 1, 1}, 2, T_Q8_0},
    {"attn_gate.weight", {N, GDP_INNER, 1, 1}, 2, T_Q8_0},
    {"ssm_conv1d.weight", {CONV_K, CONV_CH, 1, 1}, 4, T_F32},
    {"ssm_a.weight", {NKH, 1, 1, 1}, 4, T_F32},
    {"ssm_alpha.weight", {N, NKH, 1, 1}, 4, T_Q8_0},
    {"ssm_beta.weight", {N, NVH * GDP_HH, 1, 1}, 4, T_Q8_0},
    {"ssm_dt.bias", {NKH, 1, 1, 1}, 4, T_F32},
    {"ssm_norm.weight", {GDP_INNER, 1, 1, 1}, 4, T_F32},
};
// DSA (sparse attention): MQA over one KV head, plus the indexer (its heads/key/top-k are model.hpp's QSA_*)
inline const Spec kDsa[] = {
    {"attn_q.weight", {N, NQH * HD, 1, 1}, 2, T_Q8_0},
    {"attn_k.weight", {N, NKVH * HD, 1, 1}, 2, T_Q8_0},
    {"attn_v.weight", {N, NKVH * HD, 1, 1}, 2, T_Q8_0},
    {"attn_output.weight", {NQH * HD, N, 1, 1}, 2, T_Q8_0},
    {"indexer.attn_q_b.weight", {N, QSA_HEADS * QSA_KEY, 1, 1}, 4, T_Q8_0},
    {"indexer.attn_k.weight", {N, QSA_KEY, 1, 1}, 4, T_Q8_0},
    {"indexer.proj.weight", {N, QSA_HEADS, 1, 1}, 4, T_Q8_0},
    {"indexer.q_norm.weight", {N, 1, 1, 1}, 4, T_F32},
    {"indexer.q_norm.bias", {N, 1, 1, 1}, 4, T_F32},
    {"indexer.k_norm.weight", {QSA_KEY, 1, 1, 1}, 4, T_F32},
    {"indexer.k_norm.bias", {QSA_KEY, 1, 1, 1}, 4, T_F32},
};
// the latent MoE: router and latent_down read the sublayer's HC streams (hc_moe_read), the shared expert
// reads the attention output; the experts themselves run in the latent space, hence LATENT-wide rows
inline const Spec kMoe[] = {
    {"ffn_norm.weight", {N, 1, 1, 1}, 4, T_F32},
    {"hc_ffn_read.weight", {HC, 1, 1, 1}, 4, T_F32},
    {"hc_ffn_mix.weight", {HC, HC, 1, 1}, 4, T_F16},
    {"hc_ffn_write.weight", {HC, 1, 1, 1}, 4, T_F32},
    {"hc_moe_read.weight", {HC, 1, 1, 1}, 4, T_F32},
    {"ffn_gate_inp.weight", {N, NEXP, 1, 1}, 4, T_F32},
    {"exp_probs_b.bias", {NEXP, 1, 1, 1}, 4, T_F32},
    {"ffn_latent_down.weight", {N, LATENT, 1, 1}, 2, T_Q8_0},
    {"ffn_latent_up.weight", {LATENT, N, 1, 1}, 2, T_Q8_0},
    {"ffn_routed_norm.weight", {LATENT, 1, 1, 1}, 4, T_F32},
    {"ffn_pre_exp_norm.weight", {N, 1, 1, 1}, 4, T_F32},
    {"ffn_up_exps.weight", {LATENT, FF, NEXP, 1}, 4, T_IQ2_XXS},
    {"ffn_down_exps.weight", {FF, LATENT, NEXP, 1}, 4, T_IQ2_XXS},
    {"ffn_up_shexp.weight", {N, FF_SH, 1, 1}, 2, T_Q8_0},
    {"ffn_down_shexp.weight", {FF_SH, N, 1, 1}, 2, T_Q8_0},
};
// the dense FFN (squared-ReLU like the experts, no gate matrix)
inline const Spec kDense[] = {
    {"ffn_norm.weight", {N, 1, 1, 1}, 4, T_F32},
    {"hc_ffn_read.weight", {HC, 1, 1, 1}, 4, T_F32},
    {"hc_ffn_mix.weight", {HC, HC, 1, 1}, 4, T_F16},
    {"hc_ffn_write.weight", {HC, 1, 1, 1}, 4, T_F32},
    {"ffn_up.weight", {N, FFD, 1, 1}, 2, T_Q8_0},
    {"ffn_down.weight", {FFD, N, 1, 1}, 2, T_Q8_0},
};

// the type a tensor of block l must have: the table's, except the two measured Q2_K down experts
// in the IQ2_XXS file, and the MXFP4 experts in the MXFP4 file (the variant the caller names)
inline uint32_t type_of(int l, const Spec& s, bool mxfp4 = false) {
    if (mxfp4 && (std::string(s.suffix) == "ffn_up_exps.weight" || std::string(s.suffix) == "ffn_down_exps.weight"))
        return T_MXFP4;
    if ((l == 3 || l == 4) && std::string(s.suffix) == "ffn_down_exps.weight") return T_Q2_K;
    return s.type;
}

// every tensor the table accounts for, by full name, with its spec and the type it must have
template <typename F>
void for_each_expected(F&& f, bool mxfp4 = false) {
    for (const Spec& s : kGlobal) f(std::string(s.suffix), s, s.type);
    for (int l = 0; l < NL; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        for (const Spec& s : kCommon) f(p + s.suffix, s, s.type);
        if (is_dsa_block(l)) {
            for (const Spec& s : kDsa) f(p + s.suffix, s, s.type);
        } else {
            for (const Spec& s : kGdp) f(p + s.suffix, s, s.type);
        }
        if (is_dense_block(l)) {
            for (const Spec& s : kDense) f(p + s.suffix, s, s.type);
        } else if (!is_attn_only_block(l)) {
            for (const Spec& s : kMoe) f(p + s.suffix, s, type_of(l, s, mxfp4));
        }
    }
}

inline std::string dims_of(const Tensor& t) {
    std::string d;
    for (int i = 0; i < 4; ++i) {
        if (i) d += "x";
        d += std::to_string(t.ne[i]);
    }
    return d + "/" + std::to_string(t.n_dims) + "d";
}

inline void check_one(const std::map<std::string, Tensor>& ts, const std::string& name, const Spec& s, uint32_t type) {
    const auto it = ts.find(name);
    if (it == ts.end()) throw std::runtime_error("nano: missing tensor " + name);
    const Tensor& t = it->second;
    // the MXFP4 exporter pads some tensors' dim counts with trailing 1s (token_embd is
    // 4-D there, 2-D in the IQ2 file): the same tensor, so dims past the table's count
    // may be present when they are all 1
    bool dims_ok = t.ne[0] == s.ne[0] && t.ne[1] == s.ne[1] && t.ne[2] == s.ne[2] && t.ne[3] == s.ne[3] && t.n_dims >= s.n_dims;
    for (int i = s.n_dims; dims_ok && i < t.n_dims; ++i) dims_ok = t.ne[i] == 1;
    if (t.type == type && dims_ok)
        return;
    throw std::runtime_error("nano: " + name + " is type " + std::to_string(t.type) + " [" + dims_of(t) +
                             "], the table wants type " + std::to_string(type) + " [" + std::to_string(s.ne[0]) + "x" +
                             std::to_string(s.ne[1]) + "x" + std::to_string(s.ne[2]) + "x" + std::to_string(s.ne[3]) + "/" + std::to_string(s.n_dims) + "d]");
}

struct Counts {
    int tensors = 0, gdp = 0, dsa = 0, moe = 0, dense = 0, attn_only = 0;
};

// The whole table against a tensor map (the Gguf reader's, in the engine's own terms): every tensor the
// table names must be present with its shape and type, the file must hold nothing else, and each block's
// own tensor set must agree with the table's block pattern. Throws on the first mismatch.
inline Counts validate(const std::map<std::string, Tensor>& ts, bool mxfp4 = false) {
    Counts c;
    for (int l = 0; l < NL; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        const bool gdp = ts.count(p + "ssm_conv1d.weight") != 0;
        const bool dsa = ts.count(p + "indexer.attn_k.weight") != 0;
        const bool ffn = ts.count(p + "ffn_norm.weight") != 0;
        const bool moe = ts.count(p + "ffn_up_exps.weight") != 0;
        const bool dense = ts.count(p + "ffn_up.weight") != 0;
        if (gdp == dsa)
            throw std::runtime_error("nano: blk." + std::to_string(l) + " is neither GDP nor DSA (or both)");
        if (dsa != is_dsa_block(l))
            throw std::runtime_error("nano: blk." + std::to_string(l) + "'s attention kind disagrees with the table's pattern");
        if (ffn == is_attn_only_block(l))
            throw std::runtime_error("nano: blk." + std::to_string(l) + "'s FFN presence disagrees with the table's pattern");
        if (moe && dense)
            throw std::runtime_error("nano: blk." + std::to_string(l) + " holds both the MoE and the dense FFN");
        if (moe != (ffn && !is_dense_block(l)) || dense != is_dense_block(l))
            throw std::runtime_error("nano: blk." + std::to_string(l) + "'s FFN kind disagrees with the table's pattern");
        if (gdp) ++c.gdp; else ++c.dsa;
        if (moe) ++c.moe; else if (dense) ++c.dense; else ++c.attn_only;
    }
    for_each_expected([&](const std::string& name, const Spec& s, uint32_t type) {
        check_one(ts, name, s, type);
        ++c.tensors;
    }, mxfp4);
    if ((int) ts.size() != c.tensors)
        throw std::runtime_error("nano: the file holds " + std::to_string(ts.size()) + " tensors, the table accounts for " +
                                 std::to_string(c.tensors));
    if (c.gdp != NGDP || c.dsa != NDSA || c.moe != NMOE || c.dense != NDENSE || c.attn_only != NATTN_ONLY)
        throw std::runtime_error("nano: sublayer counts are GDP " + std::to_string(c.gdp) + ", DSA " + std::to_string(c.dsa) +
                                 ", MoE " + std::to_string(c.moe) + ", dense " + std::to_string(c.dense) + ", attention-only " +
                                 std::to_string(c.attn_only) + ", not the table's");
    return c;
}

}  // namespace fnx::nano
