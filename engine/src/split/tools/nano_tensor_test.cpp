// Pure host check of the Nano tensor table: acceptance and rejection on a synthetic map, the IQ2 block
// layouts the reader learned for Nano's experts, and, when given a GGUF path, the whole table against the
// real file through the engine's own reader (names, shapes, types and offsets), plus the file's geometry
// metadata against model.hpp's FNX_NANO constants. No CUDA runtime or GPU is required.
#include "nano_tensors.hpp"
#include <algorithm>
#include <iostream>

using namespace fnx;

static void check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

static std::map<std::string, Tensor> synthetic() {
    std::map<std::string, Tensor> ts;
    nano::for_each_expected([&](const std::string& name, const nano::Spec& s, uint32_t type) {
        Tensor t;
        t.name = name;
        t.type = type;
        t.n_dims = s.n_dims;
        t.ne[0] = s.ne[0];
        t.ne[1] = s.ne[1];
        t.ne[2] = s.ne[2];
        t.ne[3] = s.ne[3];
        ts[name] = t;
    });
    return ts;
}

static void rejects(std::map<std::string, Tensor> ts, const char* what) {
    bool rejected = false;
    try {
        nano::validate(ts);
    } catch (const std::runtime_error&) { rejected = true; }
    check(rejected, what);
}

static void synthetic_checks() {
    const nano::Counts c = nano::validate(synthetic());
    check(c.tensors == 1048 && c.gdp == 32 && c.dsa == 8 && c.moe == 28 && c.dense == 4 && c.attn_only == 8,
          "synthetic map does not validate with the table's counts");

    { auto ts = synthetic(); ts.erase("blk.5.ffn_up_exps.weight"); rejects(ts, "missing tensor accepted"); }
    { auto ts = synthetic(); Tensor t; t.name = "blk.0.bogus.weight"; ts[t.name] = t; rejects(ts, "extra tensor accepted"); }
    { auto ts = synthetic(); ts["blk.0.attn_q.weight"].type = T_F32; rejects(ts, "wrong tensor type accepted"); }
    { auto ts = synthetic(); ts["blk.3.indexer.proj.weight"].ne[1] = 5; rejects(ts, "wrong tensor shape accepted"); }
    { auto ts = synthetic(); ts["blk.5.ffn_down_exps.weight"].type = T_Q2_K; rejects(ts, "Q2_K exception in the wrong block accepted"); }
    { auto ts = synthetic(); ts["blk.3.ffn_down_exps.weight"].type = T_IQ2_XXS; rejects(ts, "blk.3's Q2_K down experts as IQ2_XXS accepted"); }
    { auto ts = synthetic(); Tensor t = ts["blk.0.ssm_conv1d.weight"]; t.name = "blk.3.ssm_conv1d.weight"; ts[t.name] = t;
      rejects(ts, "a block holding both GDP and DSA accepted"); }
    { auto ts = synthetic(); ts.erase("blk.4.ffn_up_exps.weight"); rejects(ts, "MoE block without its experts accepted"); }

    // the reader's new block layouts (ggml's values): the Nano experts' rows are counted in these
    check(fnx::type_info(T_IQ2_XXS).block == 256 && fnx::type_info(T_IQ2_XXS).bytes == 66, "IQ2_XXS block layout");
    check(fnx::type_info(T_IQ2_XS).block == 256 && fnx::type_info(T_IQ2_XS).bytes == 74, "IQ2_XS block layout");
    bool unknown = false;
    try { fnx::type_info(99); } catch (const std::runtime_error&) { unknown = true; }
    check(unknown, "unknown ggml type accepted");
    Tensor e;
    e.name = "blk.0.ffn_up_exps.weight";
    e.type = T_IQ2_XXS;
    e.ne[0] = nano::LATENT; e.ne[1] = FF; e.ne[2] = NEXP; e.ne[3] = 1; e.n_dims = 4;
    check(e.row_bytes() == 198 && e.row_bytes() * (size_t) e.nrows() == (size_t) 415236096, "IQ2_XXS expert byte count");
    std::cout << "Nano tensor table: synthetic acceptance, eight rejections, IQ2 block layouts PASS\n";
}

static void real_file_checks(const char* path) {
    Gguf g(path);
    const bool mxfp4 = g.tensors().count("blk.3.ffn_up_exps.weight") &&
                       g.tensors().at("blk.3.ffn_up_exps.weight").type == T_MXFP4;
    const nano::Counts c = nano::validate(g.tensors(), mxfp4);
    check(c.tensors == 1048 && c.gdp == 32 && c.dsa == 8 && c.moe == 28 && c.dense == 4 && c.attn_only == 8,
          "real file counts");
    // the file's geometry metadata against model.hpp's FNX_NANO constants
    check(g.s("general.architecture") == "nemochonk", "architecture is not nemochonk");
    check(g.i("nemochonk.block_count") == NL && g.i("nemochonk.embedding_length") == N &&
          g.i("nemochonk.expert_count") == NEXP && g.i("nemochonk.expert_used_count") == TOPK &&
          g.i("nemochonk.expert_shared_count") == 1 && g.i("nemochonk.moe_latent_size") == nano::LATENT &&
          g.i("nemochonk.attention.head_count") == NQH && g.i("nemochonk.attention.key_length") == HD &&
          g.i("nemochonk.attention.value_length") == HD && g.i("nemochonk.ssm.group_count") == NKH &&
          g.i("nemochonk.ssm.time_step_rank") == NVH && g.i("nemochonk.ssm.state_size") == HS &&
          g.i("nemochonk.ssm.inner_size") == nano::GDP_INNER && g.i("nemochonk.ssm.conv_kernel") == nano::CONV_K &&
          g.i("nemochonk.hyper_connection.count") == HC && g.i("nemochonk.vocab_size") == nano::VOCAB &&
          g.i("nemochonk.attention.indexer.head_count") == QSA_HEADS &&
          g.i("nemochonk.attention.indexer.key_length") == QSA_KEY &&
          g.i("nemochonk.attention.indexer.top_k") == QSA_TOP_K,
          "geometry metadata disagrees with the FNX_NANO constants");
    // per-layer KV heads: 0 in a GDP layer (recurrent), 1 in a DSA layer; an independent read of the pattern
    const std::vector<int64_t> kv = g.ia("nemochonk.attention.head_count_kv");
    check((int) kv.size() == NL, "head_count_kv is not per-layer");
    for (int l = 0; l < NL; ++l)
        check(kv[(size_t) l] == (nano::is_dsa_block(l) ? 1 : 0), "head_count_kv pattern disagrees with the DSA blocks");
    // offsets: every tensor inside its shard, byte counts from the reader's own type table, no two tensors
    // overlapping, and the phase-1 payload figures (tensor byte sum and payload extent) reproduced exactly
    std::vector<const Tensor*> v;
    for (const auto& kv2 : g.tensors()) v.push_back(&kv2.second);
    uint64_t sum = 0, lo = UINT64_MAX, hi = 0;
    for (const Tensor* t : v) {
        check(t->data != nullptr && t->shard >= 0, "tensor not mapped");
        check(t->nbytes == t->row_bytes() * (size_t) t->nrows(), "tensor byte count");
        check(t->offset + t->nbytes <= g.shard_size(t->shard), "tensor runs past its shard");
        sum += t->nbytes;
        lo = std::min(lo, (uint64_t) t->offset);
        hi = std::max(hi, (uint64_t) t->offset + t->nbytes);
    }
    std::sort(v.begin(), v.end(), [](const Tensor* a, const Tensor* b) {
        return a->shard != b->shard ? a->shard < b->shard : a->offset < b->offset;
    });
    for (size_t i = 1; i < v.size(); ++i)
        if (v[i]->shard == v[i - 1]->shard)
            check(v[i - 1]->offset + v[i - 1]->nbytes <= v[i]->offset, "tensors overlap");
    std::cout << "Nano real file: tensor byte sum " << sum << ", payload extent (single-shard files) " << (hi - lo) << "\n";
    if (mxfp4) {
        // the MXFP4 set's own figures (phase 8): two shards, so the extent check is the IQ2 file's only
        check(sum == 53363277100ULL, "tensor byte sum differs from the MXFP4 figures");
    } else {
        check(sum == 28927261996ULL, "tensor byte sum differs from phase 1");
        check(hi - lo == 28927266464ULL, "payload extent differs from phase 1");
    }
    std::cout << "Nano real file: 1,048 tensors (names, shapes, types, offsets), geometry metadata, payload figures PASS\n";
}

int main(int argc, char** argv) {
    try {
        synthetic_checks();
        if (argc > 1) real_file_checks(argv[1]);
        return 0;
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
