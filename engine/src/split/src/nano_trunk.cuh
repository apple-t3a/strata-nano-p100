// Mistral 5 Nano's trunk (phase 7 / phase 9): execution path for the Nano split engine.
// Each card holds the full hyper-connection streams (the layout nano_hc.cuh reads), sublayer
// partials are summed across cards in exact fp32 via GPU-side mapped-host all-reduce (HOSTRING,
// FNX_NANO_GPU_SUM=0 falls back to host pinned sum), dense matvecs use quantize_q8_1 + q8s_gemv
// with registered split twins, and routed experts run batched across all TOPK picks and all SMs
// with a dynamic 3-tier cache (global VRAM CLOCK pool + pre-sliced host RAM + file fallback) when
// FNX_NANO_TIER_VRAM_GIB is set.
#pragma once

#if FNX_NANO

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "model.hpp"

namespace fnx {

struct CardBuf;

// Nano's per-card trunk state: the recurrent and cache state that is the sequence, plus the
// scratch a chunk needs. Allocated lazily at the first read (nano_trunk_ensure), sized by the
// engine's max_ctx and the chunk rows. The state buffers are what save_state / load_state move.
constexpr int NANO_MAX_CTX = 16384;    // the plain trunk's caches are sized to this at most
constexpr int NANO_MAXROWS = 256;      // the widest chunk the scratch is sized for
constexpr int NANO_SCORES_ROWS = 64;   // DSA scores are kept for this many rows at a time
// Sized to hold fused MoE partials [LATENT + N] per row so lat_part and shared down share one sum.
constexpr int NANO_PIN_FLOATS = NANO_MAXROWS * (N + 768);
constexpr int NANO_STAGE_PIN_SLOTS = 8;   // experts per double-buffered pinned DMA bounce half

// Shared GPU-side FP32 all-reduce state across cards (allocated in mapped pinned host memory on
// card 0 and shared with all cards). Each slot/card flag sits on its own 64-byte cache line.
struct NanoAllReduce {
    float* mbox[2][NCARD] = {};
    unsigned* flag_buf = nullptr;   // [2 * NCARD * 16] unsigned (cache-line spaced)
    unsigned* err = nullptr;        // [1] mapped host error/abort flag
    unsigned tag = 0;               // monotonically incremented across chunks
    unsigned* flag_ptr(int slot, int c) const { return flag_buf + ((slot & 1) * NCARD + c) * 16; }
};

struct NanoTrunk {
    int rows = 0;
    // Dynamic 3-tier experts (phase 9): global VRAM CLOCK pool lives in Model::nano_pool;
    // each card only keeps small double-buffered pinned bounce memory for async H2D staging
    // and resolved slot indices (no 816 MiB stage_up/stage_dn waste).
    bool tier = false;
    uint8_t* stage_pin[2] = {nullptr, nullptr};      // [NANO_STAGE_PIN_SLOTS * slot_bytes] pinned host
    cudaEvent_t stage_ev[2] = {nullptr, nullptr};    // tracks b.st2 DMA completion per bounce half
    int stage_buf_turn = 0;
    int* pick_slots = nullptr;                       // device [rows * TOPK]: resolved Tier 1 VRAM slots
    int* pin_pick_slots[2] = {nullptr, nullptr};     // pinned host [rows * TOPK]
    int* pick_phase = nullptr;                       // device [rows * TOPK]: 0 = VRAM hit, 1 = staged this layer (phase 10 split launch)
    int* pin_pick_phase[2] = {nullptr, nullptr};     // pinned host [rows * TOPK]
    bool tier_join_pending = false;                  // staging DMA still in flight: moe_layer waits on b.join between phases
    bool tier_direct_pending = false;                // phase 12: last staging round issued direct-from-RAM DMAs (host must join before Tier 2 writes)
    cudaEvent_t pick_ev[2] = {nullptr, nullptr};
    int pick_buf_turn = 0;
    int* pin_ids = nullptr;                          // pinned host [rows * TOPK]: card 0 D2H of GPU picks
    cudaEvent_t route_ev = nullptr;                  // recorded right after pin_ids D2H
    int* pin_isel = nullptr;                         // pinned host [QSA_TOP_K]
    long tier_picks = 0, tier_hits = 0, tier_staged = 0;
    long tier_ram_hits = 0, tier_file_misses = 0;
    long long tier_bytes = 0;
    long dec_tier_toks = 0, dec_tier_picks = 0, dec_tier_hits = 0, dec_tier_staged = 0;
    long dec_tier_ram_hits = 0, dec_tier_file_misses = 0;
    long dec_miss_hist[TOPK + 1] = {};
    // Phase 13 Stage 2: CPU miss execution buffers & async background promotion state
    float* pin_wts = nullptr;                        // pinned host [TOPK]
    float* pin_lat = nullptr;                        // pinned host [LATENT]
    float* pin_cpu_tmp_lat[2] = {nullptr, nullptr};  // double-buffered pinned host [TOPK * LATENT]
    cudaEvent_t cpu_lat_ev[2] = {nullptr, nullptr};
    int cpu_buf_turn = 0;
    float* cpu_tmp_lat = nullptr;                    // device [TOPK * LATENT]
    int* pin_pick_cpu[2] = {nullptr, nullptr};       // pinned host [TOPK]
    int* pick_cpu = nullptr;                         // device [TOPK]
    int* pin_hit_slots[2] = {nullptr, nullptr};      // pinned host [TOPK]
    int* pin_hit_picks[2] = {nullptr, nullptr};      // pinned host [TOPK]
    int* hit_slots = nullptr;                        // device [TOPK]
    int* hit_picks = nullptr;                        // device [TOPK]
    cudaEvent_t promo_ev = nullptr;
    bool promo_in_flight = false;
    static constexpr int MAX_PROMO_BATCH = 4;
    int promo_cnt = 0;
    int promo_vslots[MAX_PROMO_BATCH] = {-1, -1, -1, -1};
    int promo_gids[MAX_PROMO_BATCH] = {-1, -1, -1, -1};
    std::vector<int> promo_q;
    std::vector<uint8_t> in_promo_q;
    size_t promo_q_head = 0;
    long dec_cpu_experts = 0, dec_cpu_promos = 0;
    double prof_cpu_moe_ms = 0;
    int max_ctx = 0;
    int conv_local = 0;    // this card's conv channels (q, then k, then v rows, local order)
    // the sequence state
    float* gdp_state = nullptr;    // [NGDP][nk][GDP_VHS][HS]: packed GDP delta-net states [col][row]
    float* conv_state = nullptr;   // [NL][conv_local][CONV_K - 1]: the conv inputs of the last tokens, oldest first
    float* dsa_kc = nullptr;       // [NDSA][max_ctx][HD]
    float* dsa_vc = nullptr;       // [NDSA][max_ctx][HD]
    float* dsa_ik = nullptr;       // [NDSA][max_ctx][QSA_KEY]: the indexer's normalized keys
    // scratch
    float* R = nullptr;            // [rows][D] the hyper-connection streams
    float *x = nullptr, *y = nullptr, *xs = nullptr;   // [rows][N]: sublayer in, out, the MoE shortcut
    float* emb = nullptr;          // [rows][N] the chunk's embeddings before the stream expand
    void* xq = nullptr;            // q8_1 rows, sized for the widest matvec input (FFD), twin-registered
    int8_t* xq_tq = nullptr;       // split twin int8 values for fast q8s_gemv
    float* xq_td = nullptr;        // split twin f32 scales for fast q8s_gemv
    void* xq_xs = nullptr;         // Phase 15: tiny T=1 q8_1 buffer for nt.xs (fused hc_moe+attn read)
    int8_t* xq_xs_tq = nullptr;
    float* xq_xs_td = nullptr;
    float* part = nullptr;         // a sublayer's partial output [rows][N]
    float* qbuf = nullptr;         // GDP q [rows][nk * HS]
    float* kbuf = nullptr;         // GDP k [rows][GDP_HH * nk * HS]
    float* vbuf = nullptr;         // GDP v [rows][GDP_HH * nv * GDP_VHS]
    float* abuf = nullptr;         // GDP alpha [rows][nk]
    float* bbuf = nullptr;         // GDP beta [rows][GDP_HH * nk]
    float* gbuf = nullptr;         // GDP decay g (softplus * a) [rows][GDP_HH * nk]
    float* bsig = nullptr;         // GDP beta, sigmoided [rows][GDP_HH * nk]
    float* gatebuf = nullptr;      // GDP gate [rows][nk * GDP_VHS]
    float* rawbuf = nullptr;       // GDP raw output [rows][nk * HS]; the DSA path's q and output too
    float* inner = nullptr;        // GDP gated + normed [rows][nk * GDP_VHS]
    float* dq = nullptr;           // DSA q: an alias of rawbuf (the two paths never overlap in a layer)
    float* dkvc = nullptr;         // DSA k then v [rows][2 * HD]
    float* kidx = nullptr;         // DSA indexer keys, this chunk [rows][QSA_KEY]
    float* kidx2 = nullptr;        // DSA indexer q's normed input [rows][N]
    float* qidx = nullptr;         // DSA indexer q [rows][QSA_HEADS * QSA_KEY]
    float* widx = nullptr;         // DSA indexer weights [rows][QSA_HEADS]
    float* scores = nullptr;       // DSA attention scores [NANO_SCORES_ROWS][NQH][max_ctx]
    float* iscores = nullptr;      // indexer scores [max_ctx]
    int* isel = nullptr;           // indexer picks [QSA_TOP_K]
    float* lat = nullptr;          // latent in / aggregate [rows][LATENT]
    float* lat_part = nullptr;     // this card's experts' partial [rows][LATENT]
    float* tmp_lat = nullptr;      // [rows][TOPK][LATENT]: per-pick down outputs for deterministic reduction
    float* logits = nullptr;       // router logits [rows][NEXP]
    int* ids = nullptr;            // picks [rows][TOPK]
    float* wts = nullptr;          // pick weights [rows][TOPK]
    float* act = nullptr;          // batched routed picks' activated FF rows [rows][TOPK][FF_CARD_MAX]
    float* sh_act = nullptr;       // shared expert activated FF rows [rows][FF_CARD_MAX]
    float* ffnbuf = nullptr;       // the dense FFN's hidden rows [rows][FFD]
    float* pin[2] = {nullptr, nullptr};   // pinned host [NANO_PIN_FLOATS]: host fallback sum staging
    float* pin_bv = nullptr;       // pinned host [MAXT]: argmax values
    int* pin_bi = nullptr;         // pinned host [MAXT]: argmax token ids
    int* conv_map = nullptr;       // [conv_local]: each local conv channel's global channel
    NanoAllReduce* ar = nullptr;   // shared GPU all-reduce buffers (allocated on card 0)
    // Optional per-stage profiler accumulators (FNX_NANO_PROF=1, tracked on card 0)
    double prof_attn_ms = 0, prof_sum_attn_ms = 0, prof_route_ms = 0, prof_stage_ms = 0;
    double prof_moe_exp_ms = 0, prof_moe_rest_ms = 0, prof_sum_moe_ms = 0, prof_head_ms = 0;
    long prof_tokens = 0;
};

// this card's local conv channels: q (nk * HS), then k (nano::GDP_HH * nk * HS), then v
// (nano::GDP_HH * nv * nano::GDP_VHS); the per-card count is computed at ensure time
constexpr int NANO_DSA_LAYERS = 8;

// allocate b.nano if needed (and check the run's shape: every dense matrix in the Q8_0 split
// layout, the experts in VRAM or in Model::nano_pool). Throws on anything the trunk does not drive.
void nano_trunk_ensure(const Model& m, CardBuf& b, const CardW& w, int max_ctx, bool is_card0 = false);
void nano_trunk_zero(CardBuf& b, const CardW& w);   // the sequence state back to empty (reset)
// the state save_state / load_state move, in order (kv: with the DSA caches; without: the
// recurrent state only, the caches stay the engine's, as the Flash path's checkpoints leave them)
std::vector<std::pair<char*, size_t>> nano_trunk_pieces(CardBuf& b, const CardW& w, bool kv);

}  // namespace fnx

#endif   // FNX_NANO
