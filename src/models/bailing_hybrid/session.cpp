#include "models/bailing_hybrid/session.hpp"
#include "models/bailing_hybrid/kernels/dflash2.hpp"
#include "models/bailing_hybrid/kernels/draft_ops.hpp"
#include "models/bailing_hybrid/kernels/router_noaux.hpp"

#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/fp8_gemm.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/moe_ffn.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/prefill/moe_fp4.hpp"
#include "basalt/program/expert_spill.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <type_traits>

namespace basalt::models::bailing_hybrid {
namespace {
namespace bk = basalt::kernels;
namespace wg = bk::wgemm;
namespace moe = bk::moe;
namespace fp4 = basalt::prefill::fp4;

model::Result fail(const std::string& why) { return {model::Status::Error, "bailing_hybrid: " + why}; }

constexpr int kState = kInner * kDim, kRing = 3 * kInner;
// One scratch region, used successively for attention, the shared/dense FFN and the sorted and unsorted experts.
constexpr int kKdaWork = 11 * kInner + 2 * kHeads;
constexpr int kQWidth = kHeads * (kDim + kRope);
constexpr int kMlaInputs = kQuery + kQWidth + kCache + kHeads + kInner + kHeads * kRope;
constexpr int kMlaPrompt = kMlaInputs + kInner + 2 * kHeads;   // output, running max and denominator
constexpr int kMlaWork = std::max(kMlaInputs + 2 * kHeads * kRank, kMlaPrompt + (kRank + kRope + 2 * kInner) / 2);
constexpr int kWork = std::max({kKdaWork, kMlaWork, 2 * kDense, 2 * kTop * kHidden});
// In addition to the projected inputs, masked MLA keeps absorbed queries, normalized
// latents, rotated keys and interleaved and split KV.
constexpr int kDraftMlaWork = kMlaInputs + kHeads * kRank + kCache + 4 * kInner;
static_assert(kDecodeMax <= kMaxSlots && kMaxSlots <= wg::kRows && kMaxSlots * kTop <= bk::kPlanMaxPairs);
static_assert(kUbTree.block <= kDecodeMax && kSelfRows <= kDecodeMax && kUbTree.ff <= kDense);
static_assert(kUbTree.top_k <= bk::kLogprobMaxTop && kDf2SelRank % 32 == 0 && kDf2SelRank <= 1024);

bk::RopeSpec df2_rope(const Df2Geometry& g) {
    bk::RopeSpec rope;
    rope.rot = kDf2HeadDim;
    rope.theta = g.theta;
    return rope;
}

// A diagnostic run compares the first block with a reference conditioned on the same prefix.
template<class T>
void dump_rows(const std::string& dir, const std::string& name, const T* src, size_t count, cudaStream_t stream,
               size_t offset = 0, size_t capacity = 0) {
    std::vector<T> host(count);
    const size_t first = capacity ? std::min(count, capacity - offset) : count;
    if (cudaMemcpyAsync(host.data(), src + offset, first * sizeof(T), cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
        (first < count && cudaMemcpyAsync(host.data() + first, src, (count - first) * sizeof(T),
                                          cudaMemcpyDeviceToHost, stream) != cudaSuccess) ||
        cudaStreamSynchronize(stream) != cudaSuccess) throw std::runtime_error("cannot read " + name);
    auto* file = platform::open_file_utf8(dir + "/" + name, "wb");
    if (!file) throw std::runtime_error("cannot open " + name);
    const auto n = std::fwrite(host.data(), sizeof(T), count, file);
    if (std::fclose(file) || n != count) throw std::runtime_error("cannot write " + name);
}

struct ArenaLayout {
    core::DeviceArena* arena;
    size_t bytes = 0;
    template<class T> void operator()(T*& p, size_t count) {
        const size_t n = count * sizeof(T);
        bytes = ((bytes + 255) & ~size_t(255)) + n;
        p = arena ? static_cast<T*>(arena->alloc(n)) : nullptr;
    }
};

void copy_device(void* dst, const void* src, size_t bytes, cudaStream_t stream) {
    const auto status = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, stream);
    if (status != cudaSuccess) throw core::CudaError(cudaGetErrorString(status), status);
}

LoraProjection projection(const LoraPair& pair, float* y, int out) {
    return {pair.A, pair.B, y, out};
}

wg::Matrix fp8_matrix(const Fp8Matrix& w, float* y) {
    wg::Matrix m{w.codes, w.rows, nullptr, y, w.rows};
    m.row_scales = w.row_scales;
    return m;
}

wg::Matrix bf16_matrix(const uint16_t* w, int n, float* y) {
    return {reinterpret_cast<const uint8_t*>(w), n, nullptr, y, n};
}

// Each decode product finishes before the next uses its split sums and tickets.
wg::Workspace window_workspace(DraftKind kind, const Df2Geometry& g) {
    wg::Workspace ws;
    auto need = [&](wg::Format fmt, int k, std::initializer_list<int> widths, wg::Epilogue epi = wg::Epilogue::Store) {
        wg::Call c;
        c.fmt = fmt;
        c.K = k;
        c.n = 0;
        c.epi = epi;
        for (int n : widths) c.m[c.n++].rows = n;
        size_t partial = 0, tickets = 0;
        wg::workspace_need(c, partial, tickets);
        ws.partial_floats = std::max(ws.partial_floats, partial);
        ws.tickets_n = std::max(ws.tickets_n, tickets);
    };
    need(wg::Format::F8, kHidden, {kInner, kInner, kInner});
    need(wg::Format::F8, kHidden, {kInner, kInner});
    need(wg::Format::F8, kInner, {kHidden}, wg::Epilogue::Add);
    need(wg::Format::Bf16, kHidden, {kQuery, kCache});
    need(wg::Format::Bf16, kHidden, {kHeads});
    if (kind == DraftKind::Self) {
        need(wg::Format::Bf16, kRank, {2 * kInner});
    } else if (kind == DraftKind::DFlash2) {
        need(wg::Format::F8, g.tap_width(), {kHidden});
        need(wg::Format::F8, kHidden, {g.kv_width(), g.kv_width()});
        need(wg::Format::F8, kHidden, {g.q_width(), g.kv_width(), g.kv_width()});
        need(wg::Format::F8, g.q_width(), {kHidden}, wg::Epilogue::Add);
        need(wg::Format::F8, kHidden, {g.ff, g.ff});
        need(wg::Format::F8, g.ff, {kHidden}, wg::Epilogue::Add);
        need(wg::Format::F8, kHidden, {kDf2SelRank});
    }
    need(wg::Format::Bf16, kQuery, {kQWidth});
    need(wg::Format::Bf16, kInner, {kHidden}, wg::Epilogue::Add);
    need(wg::Format::F8, kHidden, {kDense, kDense});
    need(wg::Format::F8, kDense, {kHidden}, wg::Epilogue::Add);
    need(wg::Format::F8, kHidden, {kFF, kFF});
    need(wg::Format::F8, kFF, {kHidden});
    need(wg::Format::F8, kHidden, {kVocab});
    return ws;
}

// Row-major Y[rows,N] = X[rows,K] W[N,K]^T, viewed by cuBLAS as Y^T = W X^T.
template<class T, class U>
void prompt_gemm(cublasHandle_t blas, const T* x, const T* w, U* y, int rows, int n, int k) {
    constexpr auto in = std::is_same_v<T, float> ? CUDA_R_32F : CUDA_R_16BF;
    constexpr auto out = std::is_same_v<U, float> ? CUDA_R_32F : CUDA_R_16BF;
    const float one = 1.f, zero = 0.f;
    const auto status = cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, n, rows, k, &one, w, in, k, x, in, k,
                                     &zero, y, out, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("prefill cuBLAS status " + std::to_string((int) status) + " for " +
                                 std::to_string(n) + " x " + std::to_string(rows) + " x " + std::to_string(k));
}

enum ProfStage {
    kProfEmbed = 0,
    kProfKdaProj,
    kProfKdaB,
    kProfKdaFront,
    kProfKdaScan,
    kProfKdaNorm,
    kProfKdaO,
    kProfMlaProj,
    kProfMlaPrep,
    kProfMlaAbsQ,
    kProfMlaUnpack,
    kProfMlaExpand,
    kProfMlaAttend,
    kProfMlaProjV,
    kProfMlaO,
    kProfFfnL0,
    kProfFfnShared,
    kProfMoeRouter,
    kProfMoeExperts,
    kProfLmHead,
    kProfNormAdd,
    kProfDf2Commit,
    kProfDf2Draft,
    kProfSettle,
    kProfCount
};

constexpr const char* kProfNames[kProfCount] = {
    "embed", "kda_proj", "kda_b", "kda_front", "kda_scan", "kda_norm", "kda_o",
    "mla_proj", "mla_prep", "mla_abs_q", "mla_unpack_kv", "mla_expand_kv", "mla_attend", "mla_proj_v", "mla_o",
    "ffn_l0", "ffn_shared", "moe_router", "moe_experts", "lm_head", "norm_add", "df2_commit", "df2_draft", "settle"
};

struct LingProfiler {
    bool enabled = false;
    bool active = false;
    cudaStream_t stream = nullptr;
    std::array<double, kProfCount> dec_ms{};
    std::array<double, kProfCount> pp_ms{};
    long long dec_calls = 0;
    int last_pos = 0;
    cudaEvent_t ev0 = nullptr;
    cudaEvent_t ev1 = nullptr;

    LingProfiler() {
        const char* env = std::getenv("BASALT_LING_PROFILE");
        enabled = (env && env[0] == '1' && env[1] == '\0');
    }
    void ensure_events() {
        if (!ev0) {
            cudaEventCreate(&ev0);
            cudaEventCreate(&ev1);
        }
    }
    void start_span(cudaStream_t s) {
        if (!active) return;
        stream = s;
        ensure_events();
        cudaEventRecord(ev0, s);
    }
    void end_span(ProfStage st, bool prompt) {
        if (!active) return;
        cudaEventRecord(ev1, stream);
        cudaEventSynchronize(ev1);
        float ms = 0.f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        if (prompt) pp_ms[st] += ms;
        else dec_ms[st] += ms;
    }
    void report_and_reset(int pos, int rows = 0) {
        if (!enabled) return;
        if (rows > 0) {
            double total = 0.0;
            for (double v : pp_ms) total += v;
            log::raw("[LING_PROF] PREFILL pos=%d rows=%d total_ms=%.3f (%.1f tok/s):",
                     pos, rows, total, total > 0 ? rows * 1000.0 / total : 0.0);
            for (int i = 0; i < kProfCount; ++i)
                if (pp_ms[i] > 0.001) log::raw(" %s=%.3f", kProfNames[i], pp_ms[i]);
            log::raw("\n");
            pp_ms.fill(0.0);
        } else if (dec_calls > 0) {
            double total = 0.0;
            for (double v : dec_ms) total += v / dec_calls;
            log::raw("[LING_PROF] DECODE pos~%d calls=%lld avg_ms=%.3f (%.1f tok/s):",
                     pos, dec_calls, total, total > 0 ? 1000.0 / total : 0.0);
            for (int i = 0; i < kProfCount; ++i)
                if (dec_ms[i] > 0.001) log::raw(" %s=%.3f", kProfNames[i], dec_ms[i] / dec_calls);
            log::raw("\n");
            dec_ms.fill(0.0);
            dec_calls = 0;
        }
    }
    ~LingProfiler() {
        if (ev0) cudaEventDestroy(ev0);
        if (ev1) cudaEventDestroy(ev1);
    }
};

thread_local LingProfiler g_prof;

struct ScopedProf {
    ProfStage st;
    bool prompt;
    bool on;
    ScopedProf(ProfStage s, bool p, cudaStream_t str) : st(s), prompt(p), on(g_prof.active) {
        if (on) g_prof.start_span(str);
    }
    ~ScopedProf() {
        if (on) g_prof.end_span(st, prompt);
    }
};

}  // namespace

size_t Session::Scratch::layout(int context, DraftKind kind, const Df2Geometry& g, int slots, core::DeviceArena* arena) {
    const int width = std::max(kDecodeMax, slots);
    const int rows = std::max(width, std::min(context, kChunk)), pairs = rows * kTop;
    ArenaLayout take{arena};
    take(h, rows * kHidden);
    take(xn, rows * kHidden);
    take(out, rows * (kind == DraftKind::DFlash2 ? std::max(kHidden, g.kv_width()) : kHidden));
    take(work, rows * kWork);
    // The expanded KV chunk fits after all prompt queries and accumulators. Size by context,
    // since even one query at the end of a prompt can attend to a full chunk.
    static_assert(kKvChunk <= kChunk);
    const int keys = std::min(context, kKvChunk);
    c_kv_bf16 = work ? reinterpret_cast<uint16_t*>(work + rows * kMlaPrompt) : nullptr;
    k_rope_f16 = work ? c_kv_bf16 + keys * kRank : nullptr;
    kv_expanded_bf16 = work ? k_rope_f16 + keys * kRope : nullptr;
    static_assert(kDense >= 2 * kInner);   // FP8 FFN rows or BF16 attention rows
    const int prompt_width = kind == DraftKind::DFlash2 ? std::max(kDense, g.tap_width()) : kDense;
    take(act, std::max(wg::act_bytes(kDense), (size_t) rows * prompt_width));
    ws = window_workspace(kind, g);
    take(ws.partial, ws.partial_floats);
    take(ws.tickets, ws.tickets_n);
    take(scales, rows);
    const size_t draft_attn = kind == DraftKind::Self ? mla_draft_workspace_bytes(kDraftBlock, kHeads, kRank, kSplits) : 0;
    take(attention, std::max(mla_decode_workspace_bytes(width, kHeads, kRank, kSplits), draft_attn));
    take(router, rows * kExperts);
    take(weights, pairs);
    take(ids, pairs);
    take(tok, pairs);
    take(dst, pairs);
    take(exp, pairs);
    take(bounds, std::max(kExperts + 1, width * kTop + 2));
    take(tile, kExperts + 1);
    take(block, kExperts + 1);
    take(block_gate, kExperts + 1);
    take(groups, 1);
    take(ptr, width * kTop);
    take(xh, width * kHidden);
    take(intermediate, pairs * kFF);
    take(a4x, fp4::token_bytes(rows, kHidden));
    take(a4h, fp4::a4_bytes(pairs, kFF, kExperts));
    take(gsx, rows);
    take(gsh, fp4::scale_count(pairs, kExperts));
    static_assert(kMaxSlots <= kWindow);
    // Keep each session's last logits live for resampling and logprobs.
    take(logits, slots * (kWindow + 1) * kVocab);
    if (slots > 1) {
        take(batch, 1);
        take(batch_logits, slots * kVocab);
    }
    take(lp, bk::row_logprobs_scratch_floats(kWindow, kVocab) + kWindow * bk::kLogprobStride);
    take(pick, kWindow);
    take(tokens, kChunk);
    take(position, 1);
    return take.bytes;
}

size_t Session::DraftScratch::layout(core::DeviceArena* arena, Df2Scratch* df2, const Df2Geometry& g, int selector_vocab) {
    ArenaLayout take{arena};
    // Both drafters verify through the target and can keep just a prefix.
    take(state_snap, recurrent_bytes() / sizeof(float));
    take(kda_replay, kKdaLayers);
    const int drafts = df2 ? g.drafts() : kDraftBlock;
    take(logits, drafts * (selector_vocab ? selector_vocab : kVocab));
    if (df2) {
        const size_t plane = (size_t) g.capacity() * g.kv_width();
        df2->ring_values = 2 * kDf2Layers * plane;
        take(df2->kv, df2->ring_values);
        if (arena) {
            for (int i = 0; i < kDf2Layers; ++i) {
                auto* k = df2->kv + 2 * i * plane;
                df2->ring[i] = {k, k + plane};
            }
        }
        take(df2->taps_bf16, kChunk * g.tap_width());
        take(df2->commit_pos3, kChunk * 3);
        take(df2->x, g.block * kHidden);
        take(df2->q, g.block * g.q_width());
        take(df2->qo, g.block * g.q_width());
        take(df2->gate, g.block * g.ff);
        take(df2->up, g.block * g.ff);
        take(df2->att_scr, bk::gqa_decode_scratch_floats(g.window + g.block, g.block, g.heads, kDf2HeadDim));
        if (selector_vocab) {
            take(df2->sel_h, g.drafts() * kDf2SelRank);
            take(df2->lp, g.drafts() * bk::kLogprobStride);
            take(df2->lp_scr, bk::row_logprobs_scratch_floats(g.drafts(), selector_vocab));
            take(df2->sel_pairs, bk::candidate_path_pair_floats(g.drafts(), g.top_k));
            take(df2->dummy_picks, g.drafts());
        } else {
            take(df2->argmax_work, g.drafts() * 96);
        }
        take(df2->ctrl, 1);
        take(df2->result, 1);
        if (g.ubtree() && selector_vocab > 0) {
            take(tree_kda_states, (size_t) kDecodeMax * kInner * kDim);
            take(tree_save_mask, 1);
            take(d_tree, 1);
            take(d_tree_out, 1);
        }
        return take.bytes;
    }
    take(h, kSelfRows * kHidden);
    take(xn, kSelfRows * kHidden);
    take(out, kSelfRows * kHidden);
    take(work, kSelfRows * std::max(kWork, kDraftMlaWork));
    take(init_work, draft_init_workspace_floats(kDraftBlock, kHidden));
    take(lora_tmp, kMaxLoraProjections * kDraftBlock * kDraftRank);
    take(ctrl, 1);
    take(result, 1);
    take(route_weights, kTop);
    return take.bytes;
}

size_t Session::target_workspace_bytes(int context, DraftKind kind, const Df2Geometry& g, int slots) {
    return core::cuda_malloc_bytes(Scratch{}.layout(context, kind, g, slots, nullptr));
}

size_t Session::draft_workspace_bytes(DraftKind kind, const Df2Geometry& g, int selector_vocab) {
    if (kind == DraftKind::None) return 0;
    Df2Scratch df2{};
    const size_t draft = DraftScratch{}.layout(nullptr, kind == DraftKind::DFlash2 ? &df2 : nullptr, g, selector_vocab);
    return core::cuda_malloc_bytes(draft);
}

model::Result Session::init(const Session* first, int slot) {
    layout_ = bk::native_expert_layout(kNvfp4, kNvfp4, kHidden, kFF);
    if (layout_.bytes != kBlob || !moe::tile_layout_ok(layout_) || !fp4::tma_fits(kHidden, kFF))
        return fail("unsupported NVFP4 expert layout");
    if (cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking) != cudaSuccess ||
        cudaMallocHost(&stage_, (3 * kWindow + 4) * sizeof(int32_t)) != cudaSuccess)
        return fail("cannot create the decode stream or staging buffer");
    if (draft_on_) {
        const auto status = dflash2_on_ ? cudaMallocHost(&df2_ctrl_host_, sizeof(Df2Control))
                                        : cudaMallocHost(&draft_ctrl_host_, sizeof(DraftControl));
        if (status != cudaSuccess || cudaMallocHost(&draft_output_host_, sizeof(DraftOutput)) != cudaSuccess)
            return fail("cannot allocate draft staging buffers");
        if (dflash2_on_ && g_.ubtree() && m_.dflash2_weights().has_selector && m_.slots() == 1 &&
            spec_window_ >= 2 && df2_dump_.empty()) {
            const char* chain_env = std::getenv("BASALT_UBTREE_CHAIN");
            if (!chain_env || std::strcmp(chain_env, "1") != 0) {
                if (cudaMallocHost(&h_dtree_, sizeof(bk::DraftTree)) != cudaSuccess ||
                    cudaMallocHost(&h_tree_out_, sizeof(bk::TreeVerifyOut)) != cudaSuccess)
                    return fail("cannot allocate UBTree host buffers");
                tree_on_ = true;
            }
        }
    }
    if (cublasCreate(&blas_) != CUBLAS_STATUS_SUCCESS || cublasSetStream(blas_, stream_) != CUBLAS_STATUS_SUCCESS)
        return fail("cannot initialize cuBLAS for prefill");
    try {
        const size_t row = row_bytes(kv_mode_);
        if (m_.slots() == 1) {
            const size_t cells = (size_t) kMlaLayers * context_;
            cache_ = std::make_unique<core::DeviceArena>(recurrent_bytes() + cells_bytes(context_), m_.device());
            slot_.state = static_cast<float*>(cache_->alloc(recurrent_bytes()));
            auto* kv = static_cast<uint8_t*>(cache_->alloc(cells * row));
            float* scales = kv_mode_ == kKvModeFp8
                ? static_cast<float*>(cache_->alloc(cells * sizeof(float), alignof(float))) : nullptr;
            for (int i = 0; i < kMlaLayers; ++i) {
                slot_.kv[i] = kv + i * context_ * row;
                if (scales) slot_.scales[i] = scales + i * context_;
            }
        } else {
            std::string err;
            slot_.state = static_cast<float*>(pooled_.add_fixed(recurrent_bytes(), err));
            if (!slot_.state) return fail(err);
            for (int i = 0; i < kMlaLayers; ++i) {
                slot_.kv[i] = static_cast<uint8_t*>(pooled_.add(row, context_, err));
                if (!slot_.kv[i]) return fail(err);
                if (kv_mode_ == kKvModeFp8) {
                    slot_.scales[i] = static_cast<float*>(pooled_.add(sizeof(float), context_, err));
                    if (!slot_.scales[i]) return fail(err);
                }
            }
            if (cudaMallocHost(&slot_stage_, sizeof(BatchInput)) != cudaSuccess)
                return fail("cannot allocate slot staging buffer");
            *slot_stage_ = {};
        }
        slot_.rings = slot_.state + kKdaLayers * kState;
        if (draft_on_) {
            auto* df2 = dflash2_on_ ? &df2_ : nullptr;
            const int selector_vocab = m_.dflash2_weights().has_selector ? m_.draft_vocab_size() : 0;
            const size_t draft_bytes = draft_workspace_bytes(m_.draft_kind(), g_, selector_vocab);
            draft_arena_ = std::make_unique<core::DeviceArena>(draft_bytes, m_.device());
            d_.layout(draft_arena_.get(), df2, g_, selector_vocab);
            if (cudaMemsetAsync(slot_.state, 0, recurrent_bytes(), stream_) != cudaSuccess)
                return fail("cannot initialize the draft anchor state");
        }
        // Prompt calls and decode windows are exclusive. All leaders see the
        // same scratch addresses, including the batch graph's inputs and head.
        if (first) {
            work_ = first->work_;
            s_ = first->s_;
            s_.logits += slot * (kWindow + 1) * kVocab;
        } else {
            const size_t bytes = target_workspace_bytes(context_, m_.draft_kind(), g_, m_.slots());
            work_ = std::make_shared<core::DeviceArena>(bytes, m_.device());
            s_.layout(context_, m_.draft_kind(), g_, m_.slots(), work_.get());
        }
        if (dflash2_on_) {
            static_assert(kUbTree.kv_heads * kDf2HeadDim <= kWork);
            df2_.ctx = s_.xn;
            df2_.kb = s_.out;
            df2_.vb = s_.work;
            if (cudaMemsetAsync(df2_.result, 0, sizeof(DraftOutput), stream_) != cudaSuccess)
                return fail("cannot initialize draft output");
            // row_logprobs reads a pick per row even when only the top candidates are used.
            if (df2_.dummy_picks &&
                cudaMemsetAsync(df2_.dummy_picks, 0, g_.drafts() * sizeof(int32_t), stream_) != cudaSuccess)
                return fail("cannot initialize dflash2 selector picks");
            // Only predecessor zero is reachable at depth zero. The parallel walk also visits
            // the other states, which the pairs kernel deliberately leaves unwritten.
            if (df2_.sel_pairs &&
                cudaMemsetAsync(df2_.sel_pairs, 0, g_.top_k * g_.top_k * sizeof(float), stream_) != cudaSuccess)
                return fail("cannot initialize dflash2 first-depth pairs");
        }
        if (!first && s_.ws.tickets_n && cudaMemsetAsync(s_.ws.tickets, 0, s_.ws.tickets_n * sizeof(int32_t), stream_) != cudaSuccess)
            return fail("cannot clear split-K tickets");
    } catch (const core::CudaError& e) {
        return fail(e.what());
    }
    draws_.init(kVocab, [this](size_t bytes) -> void* {
        void* p = nullptr;
        if (cudaMalloc(&p, bytes) != cudaSuccess) return nullptr;
        draw_buffers_.push_back(p);
        return p;
    });
    return {};
}

Session::~Session() {
    if (g_prof.enabled && g_prof.dec_calls > 0) g_prof.report_and_reset(g_prof.last_pos);
    if (stream_) cudaStreamSynchronize(stream_);
    for (auto& step : steps_) step.graph = {};
    for (auto& step : tree_steps_) step.graph = {};
    for (auto& step : df2_commit_steps_) step.graph = {};
    draft_graph_.graph = {};
    if (blas_) cublasDestroy(blas_);
    for (auto* p : draw_buffers_) cudaFree(p);
    if (stage_) cudaFreeHost(stage_);
    if (slot_stage_) cudaFreeHost(slot_stage_);
    if (draft_ctrl_host_) cudaFreeHost(draft_ctrl_host_);
    if (df2_ctrl_host_) cudaFreeHost(df2_ctrl_host_);
    if (draft_output_host_) cudaFreeHost(draft_output_host_);
    if (h_dtree_) cudaFreeHost(h_dtree_);
    if (h_tree_out_) cudaFreeHost(h_tree_out_);
    if (stream_) cudaStreamDestroy(stream_);
}

void Session::prompt_pack(const float* input, int rows, int k) {
    bk::fp8_a8_quantize_f32(input, k, rows, s_.act, s_.scales, stream_);
}

void Session::prompt_project(const Fp8Matrix& w, float* out, int rows) {
    bk::fp8_a8_gemm_f32({s_.act, s_.scales, w.codes, w.w_scales_bf16, w.rows, w.k, rows}, out, stream_);
}

void Session::decode_product(wg::Format fmt, int k, std::initializer_list<wg::Matrix> matrices, int rows, wg::Epilogue epi) {
    wg::Call c;
    c.fmt = fmt;
    c.K = k;
    c.n = (int) matrices.size();
    std::copy(matrices.begin(), matrices.end(), c.m);
    c.epi = epi;
    wg::gemm(c, s_.act, rows, s_.ws, stream_);
}

void Session::lora(const LoraPair& pair, const float* x, float* y, int in, int out) {
    lora_add_multi_bf16(x, in, {projection(pair, y, out)}, d_.lora_tmp, stream_);
}

void Session::kda(const Pass& p, const KdaWeights& w, int index, int rows) {
    const bool prompt = p.prompt;
    const int n = rows * kInner;
    const bool save_replay = draft_on_ && !p.drafting && !prompt && rows > 1 && rows <= kDecodeMax;
    auto& rep = d_.kda_replay[index];
    float *q = save_replay ? rep.raw : p.work;
    float *k = q + n, *v = k + n;
    float *f = save_replay ? p.work : v + n, *z = f + n;
    float *qt = save_replay ? rep.front : z + n;
    float *kt = qt + n, *vt = kt + n, *decay = vt + n;
    float *scan = save_replay ? z + n : decay + n, *norm = scan + n, *b = norm + n;
    float *beta = save_replay ? rep.beta : b + rows * kHeads;
    float* conv = slot_.rings + index * 3 * kRing;
    {
        ScopedProf _p(kProfKdaProj, prompt, stream_);
        if (prompt) {
            prompt_pack(p.xn, rows, kHidden);
            prompt_project(w.q, q, rows);
            prompt_project(w.k, k, rows);
            prompt_project(w.v, v, rows);
            prompt_project(w.f, f, rows);
            prompt_project(w.g, z, rows);
        } else {
            decode_product(wg::Format::F8, kHidden, {fp8_matrix(w.q, q), fp8_matrix(w.k, k), fp8_matrix(w.v, v)}, rows);
            decode_product(wg::Format::F8, kHidden, {fp8_matrix(w.f, f), fp8_matrix(w.g, z)}, rows);
            if (const auto* a = p.lora) {
                const auto mask = [](const LoraPair& pair, float* y) {
                    return projection(pair, y + kInner, kInner);
                };
                lora_add_multi_bf16(p.xn + kHidden, kHidden,
                                    {mask(a->kda_q, q), mask(a->kda_k, k), mask(a->kda_v, v),
                                     mask(a->kda_f, f), mask(a->kda_g, z)}, d_.lora_tmp, stream_);
            }
        }
    }
    {
        ScopedProf _p(kProfKdaB, prompt, stream_);
        if (prompt) {
            bk::to_bf16(p.xn, s_.act_bf16(), rows * kHidden, stream_);
            prompt_gemm(blas_, s_.act_bf16(), w.b, b, rows, kHeads, kHidden);
        } else {
            decode_product(wg::Format::Bf16, kHidden, {bf16_matrix(w.b, kHeads, b)}, rows);
        }
    }
    {
        ScopedProf _p(kProfKdaFront, prompt, stream_);
        if (p.tree) {
            kda_front_tree(q, k, v, f, b, w.q_conv, w.k_conv, w.v_conv, w.a_neg, w.dt_bias,
                           conv, conv + kRing, conv + 2 * kRing, qt, kt, vt, decay, beta,
                           d_.d_tree->parent, rows, kHeads, kDim, stream_);
        } else {
            kda_front(q, k, v, f, b, w.q_conv, w.k_conv, w.v_conv, w.a_neg, w.dt_bias,
                      conv, conv + kRing, conv + 2 * kRing, qt, kt, vt, decay, beta,
                      rows, kHeads, kDim, !p.drafting, stream_, {p.slots, index});
        }
    }
    {
        ScopedProf _p(kProfKdaScan, prompt, stream_);
        float* state = slot_.state + index * kState;
        // The anchor and masks form one causal sequence within this layer.
        if (p.drafting) kda_draft_scan(state, qt, kt, vt, decay, beta, scan, p.lora != nullptr, stream_);
        else if (p.tree) kda_scan_tree(state, qt, kt, vt, decay, beta, scan, d_.tree_kda_states,
                                       d_.d_tree->parent, rows, kHeads, kDim, kDim, stream_, d_.tree_save_mask);
        else kda_scan(state, qt, kt, vt, decay, beta, scan, rows, kHeads, kDim, kDim, stream_, {p.slots, index});
    }
    {
        ScopedProf _p(kProfKdaNorm, prompt, stream_);
        kda_norm(scan, z, w.o_norm, norm, rows * kHeads, kDim, kEps, stream_);
    }
    {
        ScopedProf _p(kProfKdaO, prompt, stream_);
        if (prompt) {
            prompt_pack(norm, rows, kInner);
            prompt_project(w.o, p.out, rows);
        } else {
            wg::pack(norm, kInner, kInner, rows, s_.act, stream_);
            decode_product(wg::Format::F8, kInner, {fp8_matrix(w.o, p.h)}, rows, wg::Epilogue::Add);
            if (p.lora) lora(p.lora->kda_o, norm + kInner, p.h + kHidden, kInner, kHidden);
        }
    }
}

void Session::mla(const Pass& p, const MlaWeights& w, int index, int rows, int pos) {
    const bool prompt = p.prompt;
    const int clean = p.lora ? 1 : rows;
    const float scale = 1.f / std::sqrt(float(kDim + kRope));
    uint8_t* cache = slot_.kv[index];
    float* scales = slot_.scales[index];
    float *qa = p.work, *q = qa + rows * kQuery;
    float *kv = q + rows * kQWidth, *gate = kv + rows * kCache, *nope = gate + rows * kHeads;
    float *rope = nope + rows * kInner, *scratch = rope + rows * kHeads * kRope;
    {
        ScopedProf _p(kProfMlaProj, prompt, stream_);
        if (prompt) {
            prompt_gemm(blas_, s_.act_bf16(), w.q_a, qa, rows, kQuery, kHidden);
            prompt_gemm(blas_, s_.act_bf16(), w.kv_a, kv, rows, kCache, kHidden);
            prompt_gemm(blas_, s_.act_bf16(), w.gate, gate, rows, kHeads, kHidden);
        } else {
            decode_product(wg::Format::Bf16, kHidden, {bf16_matrix(w.q_a, kQuery, qa), bf16_matrix(w.kv_a, kCache, kv)}, rows);
            decode_product(wg::Format::Bf16, kHidden, {bf16_matrix(w.gate, kHeads, gate)}, rows);
            if (p.lora) {
                lora_add_multi_bf16(p.xn + kHidden, kHidden,
                                    {projection(p.lora->mla_q_a, qa + kQuery, kQuery),
                                     projection(p.lora->mla_kv_a, kv + kCache, kCache)}, d_.lora_tmp, stream_);
            }
        }
        float* qa_norm = p.lora ? scratch : nullptr;
        wg::norm_pack(qa, w.q_norm, kEps, kQuery, rows, s_.act, qa_norm, stream_);
        if (prompt) prompt_gemm(blas_, s_.act_bf16(), w.q_b, q, rows, kQWidth, kQuery);
        else decode_product(wg::Format::Bf16, kQuery, {bf16_matrix(w.q_b, kQWidth, q)}, rows);
        if (p.lora) lora(p.lora->mla_q_b, qa_norm + kQuery, q + kQWidth, kQuery, kQWidth);
    }
    {
        ScopedProf _p(kProfMlaPrep, prompt, stream_);
        mla_prepare_kv_and_rope(q, kv, w.kv_norm, cache, scales, nope, rope, p.position,
                                pos, context_, clean, kHeads, kRank, kDim, kRope, kEps, kTheta, kv_mode_, stream_,
                                {p.slots, index}, p.tree ? d_.d_tree->depth : nullptr);
    }
    // Prefill keeps the query live for every chunk. Decode can reuse its space after absorption.
    float* value = prompt ? scratch : nope;
    if (prompt) {
        float *m_acc = value + rows * kInner, *l_acc = m_acc + rows * kHeads;
        const int end = pos + rows;
        for (int k0 = 0; k0 < end; k0 += kKvChunk) {
            const int count = std::min(kKvChunk, end - k0);
            {
                ScopedProf _p(kProfMlaUnpack, true, stream_);
                mla_unpack_kv_chunk(cache, scales, k0, count, context_, kRank, kRope, kv_mode_,
                                    s_.c_kv_bf16, s_.k_rope_f16, stream_);
            }
            {
                ScopedProf _p(kProfMlaExpand, true, stream_);
                prompt_gemm(blas_, s_.c_kv_bf16, m_.kv_b(index), s_.kv_expanded_bf16, count, 2 * kInner, kRank);
            }
            {
                ScopedProf _p(kProfMlaAttend, true, stream_);
                mla_flash_prefill_chunk(nope, rope, s_.kv_expanded_bf16, s_.k_rope_f16, pos, k0, rows, count,
                                        kHeads, scale, value, m_acc, l_acc, k0 == 0, k0 + count == end, stream_);
            }
        }
    } else if (p.lora) {
        // Both the anchor and the masks see the cache through the anchor.
        // Only masks also attend to the uncompressed masked block.
        constexpr int B = kDraftBlock;
        float *ckv = scratch + rows * kHeads * kRank, *kr = ckv + B * kRank;
        float *kvb = kr + B * kRope, *kb = kvb + B * 2 * kInner, *vb = kb + B * kInner;
        {
            ScopedProf _p(kProfMlaPrep, false, stream_);
            mla_prepare_draft_qkv(q + kQWidth, kv + kCache, w.kv_norm, nope + kInner, rope + kHeads * kRope,
                                  ckv, kr, p.position, 0, B, kHeads, kRank, kDim, kRope, kEps, kTheta, stream_);
            mla_absorb_q(nope, w.uk, scratch, rows, kHeads, kDim, kRank, stream_);
            wg::pack(ckv, kRank, kRank, B, s_.act, stream_);
            decode_product(wg::Format::Bf16, kRank, {bf16_matrix(m_.kv_b(index), 2 * kInner, kvb)}, B);
            lora(p.lora->mla_kv_b, ckv, kvb, kRank, 2 * kInner);
            mla_deinterleave_kv_b(kvb, kb, vb, B, kHeads, kDim, kDim, stream_);
        }
        ScopedProf _p(kProfMlaAttend, false, stream_);
        mla_draft_attend(scratch, nope, rope, kb, kr, vb, w.uv, cache, scales, p.position, 0, context_, B,
                         kHeads, kRank, kDim, kRope, kDim, scale, kv_mode_, s_.attention, kSplits, value, stream_);
    } else {
        float *abs = scratch, *latent = abs + clean * kHeads * kRank;
        {
            ScopedProf _p(kProfMlaAbsQ, false, stream_);
            mla_absorb_q(nope, w.uk, abs, clean, kHeads, kDim, kRank, stream_);
        }
        {
            ScopedProf _p(kProfMlaAttend, false, stream_);
            mla_decode_attend(abs, rope, cache, scales, p.position, 0, context_, clean, kHeads, kRank, kRope,
                              scale, kv_mode_, s_.attention, kSplits, latent, stream_, {p.slots, index},
                              p.tree ? d_.d_tree->mask : nullptr);
        }
        {
            ScopedProf _p(kProfMlaProjV, false, stream_);
            mla_project_v(latent, w.uv, value, clean, kHeads, kDim, kRank, stream_);
        }
    }
    {
        ScopedProf _p(kProfMlaO, prompt, stream_);
        mla_head_gate(value, gate, rows, kHeads, kDim, stream_);
        wg::pack(value, kInner, kInner, rows, s_.act, stream_);
        if (prompt) prompt_gemm(blas_, s_.act_bf16(), w.o, p.out, rows, kHidden, kInner);
        else decode_product(wg::Format::Bf16, kInner, {bf16_matrix(w.o, kHidden, p.h)}, rows, wg::Epilogue::Add);
        if (p.lora) lora(p.lora->mla_dense, value + kInner, p.h + kHidden, kInner, kHidden);
    }
}

void Session::experts(const Pass& p, const Layer& w, int rows, int skip) {
    const bool prompt = p.prompt;
    const int pairs = rows * kTop;
    {
        ScopedProf _p(kProfMoeRouter, prompt, stream_);
        const int routes = p.lora ? 1 : rows;
        float* router = s_.router;
        int32_t* ids = s_.ids;
        float* weights = p.lora ? d_.route_weights : s_.weights;
        if (prompt) {
            prompt_gemm(blas_, p.xn, w.router, router, rows, kExperts, kHidden);
        } else {
            bk::RouterArgs args;
            args.n_expert = kExperts;
            args.n_embd = kHidden;
            args.k = kTop;
            bk::router_logits(p.xn, w.router, routes, args, router, stream_);
        }
        router_noaux_tc(router, w.bias, ids, weights, routes, kExperts, kGroups, kTopGroups, kTop, true,
                        kRouteScale, stream_);
    }
    float* routed = p.work;
    {
        ScopedProf _p(kProfMoeExperts, prompt, stream_);
        if (prompt) {
            static_assert(kExperts <= fp4::kMaxBatch);
            moe::group(s_.ids, rows, kTop, kExperts, s_.bounds, s_.tok, s_.dst, s_.exp, stream_);
            fp4::plan_blocks(s_.bounds, kExperts, s_.tile, s_.block, stream_, s_.block_gate);
            fp4::quantize_tokens(p.xn, rows, kHidden, kHidden, s_.a4x, s_.gsx, stream_);
            fp4::Batch batch;
            batch.n = kExperts;
            for (int e = 0; e < kExperts; ++e) batch.blob[e] = w.experts + e * kBlob;
            batch.bounds = s_.bounds;
            batch.tile_off = s_.tile;
            batch.blk_off = s_.block;
            batch.blk_gate = s_.block_gate;
            batch.ids = s_.tok;
            batch.a4x = s_.a4x;
            batch.gsx = s_.gsx;
            batch.tokens = rows;
            batch.total_rows = pairs;
            batch.down_off = layout_.down_off;
            batch.tail_off = kBlob - 16;
            batch.h_bf16 = s_.intermediate;
            batch.a4h = s_.a4h;
            batch.gsh = s_.gsh;
            batch.dm = routed + pairs * kHidden;
            batch.n_embd = kHidden;
            batch.ff = kFF;
            fp4::run_batch(batch, stream_);
            // run_batch returns expert order. The weights and combine use token-major top-k order.
            bk::scatter_rows_f32(batch.dm, routed, s_.dst, pairs, kHidden, stream_);
        } else {
            const moe::TilePlan plan{s_.ptr, s_.bounds, s_.groups, s_.dst, s_.tok, pairs};
            if (p.lora) {
                // The anchor selected exactly kTop groups. Build their entries directly
                // and bound the tile grid by the groups present in this block.
                draft_route(s_.ids, d_.route_weights, w.expert_ptrs, rows, kTop, s_.ptr, s_.bounds, s_.groups,
                            s_.dst, s_.tok, s_.weights, stream_);
                const moe::Experts e{w.experts, kBlob, kTop, kHidden, kFF, kNvfp4};
                moe::gate_up_tile(e, plan, p.xn + skip * kHidden, rows, s_.xh, s_.intermediate, stream_);
                moe::down_tile(e, plan, s_.intermediate, routed, stream_);
            } else {
                bk::moe_plan(s_.ids, rows, kTop, kExperts, w.expert_ptrs, s_.ptr, s_.bounds, s_.groups, s_.dst, s_.tok, stream_);
                moe::rows_xh(layout_, p.xn, rows, s_.xh, nullptr, nullptr, 0, stream_);
                moe::gate_up_layout(layout_, kExperts, plan, s_.xh, s_.intermediate, stream_);
                moe::down_layout(layout_, kExperts, plan, s_.intermediate, routed, stream_);
            }
        }
        moe_combine_unweighted_shared_f32(p.h + skip * kHidden, routed, s_.weights, p.out, rows, kTop, kHidden, stream_);
    }
}

void Session::ffn(const Pass& p, const Layer& w, int rows, int skip) {
    const bool prompt = p.prompt;
    const int width = w.gate.rows;
    float *gate = p.work, *up = gate + rows * width;
    {
        ScopedProf _p(w.experts ? kProfFfnShared : kProfFfnL0, prompt, stream_);
        if (prompt) {
            prompt_pack(p.xn, rows, kHidden);
            prompt_project(w.gate, gate, rows);
            prompt_project(w.up, up, rows);
            bk::swiglu_scaled(gate, up, nullptr, nullptr, gate, rows, width, width, stream_);
            prompt_pack(gate, rows, width);
            prompt_project(w.down, p.out, rows);
        } else {
            const int mask = 1 - skip;
            if (skip) wg::pack(p.xn + kHidden, kHidden, kHidden, rows, s_.act, stream_);
            decode_product(wg::Format::F8, kHidden, {fp8_matrix(w.gate, gate), fp8_matrix(w.up, up)}, rows);
            if (p.lora) {
                lora_add_multi_bf16(p.xn + kHidden, kHidden,
                                    {projection(p.lora->sh_gate, gate + mask * width, width),
                                     projection(p.lora->sh_up, up + mask * width, width)}, d_.lora_tmp, stream_);
                draft_swiglu(gate, up, s_.act_bf16(), rows * width, stream_);
            } else {
                bk::swiglu_bf16(gate, up, s_.act, rows, width, width, stream_);
            }
            decode_product(wg::Format::F8, width, {fp8_matrix(w.down, w.experts ? p.out : p.h)}, rows,
                           w.experts ? wg::Epilogue::Store : wg::Epilogue::Add);
            if (p.lora) lora(p.lora->sh_down, gate + mask * width, p.out + mask * kHidden, width, kHidden);
        }
    }
    if (w.experts) experts(p, w, rows, skip);
    else if (prompt) {
        ScopedProf _p(kProfNormAdd, prompt, stream_);
        bk::add_inplace(p.h, p.out, rows * kHidden, stream_);
    }
}

void Session::layers(Pass p, int first, int end, int rows, int pos, const DraftWeights* draft) {
    const bool prompt = p.prompt;
    for (int i = first; i < end; ++i) {
        const auto& l = m_.weights().layers[i];
        p.lora = draft ? &draft->layers[i] : nullptr;
        {
            ScopedProf _p(kProfNormAdd, prompt, stream_);
            if (prompt && !is_mla(i)) bk::rms_norm_rows(p.h, l.attn_norm, rows, kHidden, kEps, p.xn, stream_);
            else wg::norm_pack(p.h, l.attn_norm, kEps, kHidden, rows, s_.act, prompt ? nullptr : p.xn, stream_);
        }
        if (is_mla(i)) mla(p, l.mla, i / kPeriod, rows, pos);
        else kda(p, l.kda, i - i / kPeriod, rows);
        {
            ScopedProf _p(kProfNormAdd, prompt, stream_);
            if (prompt) {
                bk::add_inplace(p.h, p.out, rows * kHidden, stream_);
                bk::rms_norm_rows(p.h, l.ffn_norm, rows, kHidden, kEps, p.xn, stream_);
            } else {
                wg::norm_pack(p.h, l.ffn_norm, kEps, kHidden, rows, s_.act, p.xn, stream_);
            }
        }
        // The last draft layer still routes on the anchor but only the masks need its FFN output.
        const int skip = draft && i == kLayers - 1;
        ffn(p, l, rows - skip, skip);
        if (dflash2_on_ && !p.drafting) {
            for (int slot = 0; slot < g_.taps; ++slot)
                if (i == g_.tap_layers[slot]) {
                    df2_capture_tap_bf16(p.h, df2_.taps_bf16, rows, slot, g_.tap_width(), stream_);
                    if (p.prompt && !df2_dump_.empty())
                        dump_rows(df2_dump_, "layer" + std::to_string(i), p.h, rows * kHidden, stream_);
                }
        }
    }
}

model::Result Session::df2_reset(int pos) {
    // Attention stages whole tiles, including masked values before a restored prefix.
    if (cudaMemsetAsync(df2_.kv, 0, df2_.ring_values * sizeof(uint16_t), stream_) != cudaSuccess)
        return fail("cannot reset dflash2 KV rings");
    df2_min_pos_ = pos;
    return {};
}

void Session::df2_commit_prompt(int rows, int pos) {
    // A prompt chunk writes all its cells in parallel. It must fit even in the smallest sliding ring.
    static_assert(kChunk <= 2048);
    const auto& w = m_.dflash2_weights();
    const auto rope = df2_rope(g_);
    if (!df2_dump_.empty()) dump_rows(df2_dump_, "taps", df2_.taps_bf16, rows * g_.tap_width(), stream_);
    // The prefill loop synchronizes before reusing the pinned position for the next chunk.
    *stage_ = pos;
    if (cudaMemcpyAsync(s_.position, stage_, sizeof(int32_t), cudaMemcpyHostToDevice, stream_) != cudaSuccess)
        throw std::runtime_error("dflash2 prompt position upload failed");
    df2_fill_pos3(s_.position, rows, df2_.commit_pos3, stream_);
    bk::fp8_a8_quantize_bf16(df2_.taps_bf16, g_.tap_width(), rows, s_.act, s_.scales, stream_);
    prompt_project(w.fc, df2_.ctx, rows);
    // The normalized BF16 rows are consumed before the first V projection reuses this storage.
    auto* norm = reinterpret_cast<uint16_t*>(s_.work);
    wg::norm_pack(df2_.ctx, w.hidden_norm, kEps, kHidden, rows, norm, nullptr, stream_);
    bk::fp8_a8_quantize_bf16(norm, kHidden, rows, s_.act, s_.scales, stream_);
    for (int i = 0; i < kDf2Layers; ++i) {
        const auto& l = w.layers[i];
        const auto& ring = df2_.ring[i];
        prompt_project(l.k, df2_.kb, rows);
        prompt_project(l.v, df2_.vb, rows);
        bk::attn_qk_prepare(nullptr, df2_.kb, df2_.vb, nullptr, l.k_norm, kEps, rope, df2_.commit_pos3, rows, 0,
                            g_.kv_heads, nullptr, ring.k, ring.v, pos, stream_, kDf2HeadDim, false, g_.capacity());
    }
}

void Session::df2_commit_decode(int rows) {
    const auto& w = m_.dflash2_weights();
    const auto rope = df2_rope(g_);
    wg::Call fc;
    fc.fmt = wg::Format::F8;
    fc.K = g_.tap_width();
    fc.m[0] = fp8_matrix(w.fc, df2_.ctx);
    wg::gemm(fc, df2_.taps_bf16, rows, s_.ws, stream_);
    wg::norm_pack(df2_.ctx, w.hidden_norm, kEps, kHidden, rows, s_.act, nullptr, stream_);
    df2_fill_pos3(s_.position, rows, df2_.commit_pos3, stream_);
    for (int i = 0; i < kDf2Layers; ++i) {
        const auto& l = w.layers[i];
        const auto& ring = df2_.ring[i];
        decode_product(wg::Format::F8, kHidden, {fp8_matrix(l.k, df2_.kb), fp8_matrix(l.v, df2_.vb)}, rows);
        bk::attn_qk_prepare(nullptr, df2_.kb, df2_.vb, nullptr, l.k_norm, kEps, rope, df2_.commit_pos3, rows, 0,
                            g_.kv_heads, nullptr, ring.k, ring.v, 0, stream_, kDf2HeadDim, false, g_.capacity(), s_.position);
    }
}

void Session::head(const Fp8Matrix& output, const float* h, int rows, float* logits) {
    wg::norm_pack(h, m_.weights().output_norm, kEps, kHidden, rows, s_.act, nullptr, stream_);
    decode_product(wg::Format::F8, kHidden, {fp8_matrix(output, logits)}, rows);
}

void Session::forward(int rows, int pos, bool prompt, bool want_head, bool batch, bool tree) {
    const bk::PdlScope pdl(!prompt, /*first_plain=*/true);
    g_prof.active = g_prof.enabled && (prompt || !m_.capture());
    if (draft_on_ && !prompt && rows > 1) copy_device(d_.state_snap, slot_.state, recurrent_bytes(), stream_);
    {
        ScopedProf _p(kProfEmbed, prompt, stream_);
        bk::iq_embed_rows(kBf16, m_.weights().embedding, kHidden * sizeof(uint16_t), s_.tokens, rows, kHidden, s_.h, stream_);
    }
    layers({s_.h, s_.xn, s_.out, s_.work, prompt ? nullptr : s_.position, prompt, false, nullptr,
            batch ? s_.batch->rows : nullptr, tree}, 0, kLayers, rows, pos);
    if (dflash2_on_ && !tree) {
        ScopedProf _p(kProfDf2Commit, prompt, stream_);
        if (prompt) df2_commit_prompt(rows, pos);
        else df2_commit_decode(rows);
    }
    if (want_head) {
        ScopedProf _p(kProfLmHead, prompt, stream_);
        // A width has one captured head. Tail-only draws select its last row outside the graph.
        head(m_.weights().output, s_.h, rows, batch ? s_.batch_logits : s_.logits + graph_logits_offset() * kVocab);
    }
    if (g_prof.active) {
        if (prompt) {
            g_prof.report_and_reset(pos, rows);
            g_prof.active = false;
        } else {
            g_prof.dec_calls++;
            g_prof.last_pos = (int) next_;
        }
    }
}

model::Result Session::begin(const int32_t* tokens, int n, int64_t pos) {
    if (!tokens || n < 1) return fail("empty token window");
    if (pos < 0 || pos > context_ - n) return {model::Status::Refused, "bailing_hybrid: window outside the context"};
    for (int i = 0; i < n; ++i)
        if (tokens[i] < 0 || tokens[i] >= kVocab) return fail("token outside the vocabulary");
    if (auto result = kv_back(pos + n); !result.ok()) return result;
    if (pos && pos != next_) {
        if (!window_valid_ || pos < window_pos_ || pos > next_) return fail("position does not match the recurrent state");
        if (auto result = settle((int) pos - window_pos_); !result.ok()) return result;
    }
    if (!pos && cudaMemsetAsync(slot_.state, 0, recurrent_bytes(), stream_) != cudaSuccess)
        return fail("cannot reset KDA state and convolution rings");
    if (dflash2_on_ && !pos) {
        if (auto r = df2_reset(0); !r.ok()) return r;
    }
    if (m_.draft_kind() == DraftKind::Self) commit_history((int) pos);
    window_valid_ = false;
    window_is_tree_ = false;
    has_tree_ = false;
    window_T_ = 0;
    next_ = pos;
    head_rows_ = 0;
    return {};
}

model::Result Session::prefill_chunk(const model::PrefillRequest& r) {
    if (auto result = begin(r.tokens, r.n_tokens, r.pos); !result.ok()) return result;
    for (int done = 0; done < r.n_tokens;) {
        if (r.stop && r.stop()) break;
        const int rows = std::min(kChunk, r.n_tokens - done);
        if (cudaMemcpyAsync(s_.tokens, r.tokens + done, rows * sizeof(int32_t), cudaMemcpyHostToDevice, stream_) != cudaSuccess)
            return fail("prefill token upload failed");
        try {
            forward(rows, (int) r.pos + done, true, false);
        } catch (const std::exception& e) {
            return fail(e.what());
        }
        if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(stream_) != cudaSuccess)
            return fail("prefill failed");
        if (m_.draft_kind() == DraftKind::Self) {
            token_hist_.insert(token_hist_.end(), r.tokens + done, r.tokens + done + rows);
            commit_history((int) next_ + rows);
        }
        done += rows;
        next_ += rows;
        if (r.progress) r.progress(done);
    }
    return {};
}

model::Result Session::launch(Step& s, const std::function<void()>& body) {
    std::string err;
    const bool graph = m_.capture() && s.warm;
    if (!graph || !s.graph.valid()) {
        cold_ = true;
        if (graph && !s.graph.begin(stream_, err)) return fail(err);
        try {
            body();
        } catch (const std::exception& e) {
            // A failed launch must leave the stream outside capture for cleanup.
            if (graph) {
                cudaGraph_t dropped = nullptr;
                cudaStreamEndCapture(stream_, &dropped);
                if (dropped) cudaGraphDestroy(dropped);
                (void) cudaGetLastError();
            }
            return fail(e.what());
        }
        const auto launch = cudaGetLastError();
        if (graph && !s.graph.end(stream_, err)) return fail(err);
        if (launch != cudaSuccess) {
            s.graph = {};
            return fail(cudaGetErrorString(launch));
        }
        s.warm = true;
    }
    if (graph && !s.graph.launch(stream_, err)) return fail(err);
    return {};
}

core::HeadRows Session::head_rows() const {
    const int32_t* history = history_len_ ? static_cast<const int32_t*>(history_->base()) : nullptr;
    return {s_.logits + head_offset_ * kVocab, stream_, history, history_len_, output_row_};
}

model::Result Session::prepare_decode(const model::DecodeRequest& r) {
    if (r.history_len < 0) return fail("negative sampling history length");
    if (auto result = begin(r.tokens, r.n_tokens, r.pos); !result.ok()) return result;
    for (int t = 0; t < kWindow; ++t) output_row_[t] = t;
    cold_ = false;
    history_len_ = r.history ? r.history_len : 0;
    if (history_len_) {
        const size_t bytes = (size_t) history_len_ * ((r.row_tokens || r.tree_accepted) ? std::min(kWindow, r.n_tokens) : 1) * sizeof(int32_t);
        if (!history_ || history_->capacity() < bytes) {
            try {
                history_ = std::make_unique<core::DeviceArena>(bytes, m_.device());
            } catch (const core::CudaError& e) {
                return fail(e.what());
            }
        }
    }
    sampling_ = r.sampling ? *r.sampling : bk::SamplerParams{};
    if (!r.sampling) sampling_.greedy = true;
    sampling_.logit_bias = draws_.bias();
    if (!sampling_.greedy && sampling_.temperature > 0 &&
        bk::sampler_list_len(sampling_.top_k, kVocab) > bk::kSamplerNarrowMax && !bk::sampler_wide_reserve(kVocab, stream_))
        return fail("cannot allocate the wide sampler");

    return {};
}

model::Result Session::decode_window(const model::DecodeRequest& r) {
    bool use_tree = has_tree_ && r.tree_accepted != nullptr && r.n_tokens >= 2 &&
                    r.n_tokens <= h_dtree_->n_nodes && r.tokens != nullptr;
    if (use_tree) {
        for (int i = 0; i < r.n_tokens; ++i) {
            if (r.tokens[i] != h_dtree_->tokens[i]) {
                use_tree = false;
                break;
            }
        }
    }
    has_tree_ = false;
    if (auto result = prepare_decode(r); !result.ok()) return result;
    if (use_tree) {
        const int T = r.n_tokens;
        const int base = graph_logits_offset();
        head_rows_ = T;
        head_offset_ = base;
        std::copy_n(r.tokens, T, stage_);
        int32_t* pos = stage_ + kWindow;
        *pos = (int32_t) r.pos;
        uint32_t smask = 0;
        for (int j = 1; j < T; ++j) {
            const int par = h_dtree_->parent[j];
            if (par >= 0 && par != j - 1) smask |= 1u << par;
        }
        auto* h_smask = reinterpret_cast<uint32_t*>(stage_ + 3 * kWindow);
        *h_smask = smask;
        if (cudaMemcpyAsync(s_.tokens, stage_, T * sizeof(int32_t), cudaMemcpyHostToDevice, stream_) != cudaSuccess ||
            cudaMemcpyAsync(s_.position, pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream_) != cudaSuccess ||
            cudaMemcpyAsync(d_.tree_save_mask, h_smask, sizeof(uint32_t), cudaMemcpyHostToDevice, stream_) != cudaSuccess)
            return fail("decode input upload failed");
        if (auto result = launch(tree_steps_[T], [&] { forward(T, 0, false, true, false, true); }); !result.ok())
            return result;
        int32_t* picks = stage_ + 2 * kWindow;
        sampling_.row_offsets = d_.d_tree->depth;
        sampling_.counter = r.sampling ? r.sampling->counter : 0;
        if (history_len_) {
            std::vector<int32_t> tree_history((size_t) T * history_len_);
            std::copy_n(r.history, history_len_, tree_history.data());
            for (int t = 1; t < T; ++t) {
                const int32_t* par = tree_history.data() + (size_t) h_dtree_->parent[t] * history_len_;
                int32_t* row = tree_history.data() + (size_t) t * history_len_;
                std::copy_n(par + 1, history_len_ - 1, row);
                row[history_len_ - 1] = h_dtree_->tokens[t];
            }
            if (cudaMemcpyAsync(history_->base(), tree_history.data(),
                                (size_t) T * history_len_ * sizeof(int32_t),
                                cudaMemcpyHostToDevice, stream_) != cudaSuccess)
                return fail("tree sampling history upload failed");
        }
        const auto h = head_rows();
        bk::sample_tokens(h.logits, T, kVocab, h.history, history_len_, sampling_, s_.pick, stream_);
        const bool spec_tree = !sampling_.greedy && sampling_.temperature > 0.0f &&
                               r.drawn_drafts && d_.d_tree_out != nullptr;
        if (spec_tree) {
            bk::tree_verify_sample(h.logits, kVocab, T, d_.d_tree, s_.pick,
                                   sampling_.temperature, sampling_.seed, sampling_.counter, d_.d_tree_out, stream_);
            if (cudaMemcpyAsync(h_tree_out_, d_.d_tree_out, sizeof(bk::TreeVerifyOut), cudaMemcpyDeviceToHost, stream_) != cudaSuccess)
                return fail("tree verify copy failed");
        }
        if (!spec_tree && cudaMemcpyAsync(picks, s_.pick, T * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_) != cudaSuccess)
            return fail("cannot read the sampled tokens");
        if (core::window_sync::host_sync(stream_) != cudaSuccess) return fail("tree decode window failed");
        int path[kWindow];
        int32_t out_tok[kWindow];
        int L = 0;
        if (spec_tree) {
            L = std::clamp((int) h_tree_out_->len, 1, T);
            for (int k = 0; k < L; ++k) {
                path[k] = h_tree_out_->path[k];
                out_tok[k] = h_tree_out_->tokens[k];
            }
        } else {
            int cur = 0;
            while (L < T) {
                path[L] = cur;
                const int32_t tok = picks[cur];
                out_tok[L] = tok;
                ++L;
                int child = -1;
                for (int c = cur + 1; c < T; ++c) {
                    if (h_dtree_->parent[c] == cur && h_dtree_->tokens[c] == tok) {
                        child = c;
                        break;
                    }
                }
                if (child < 0) break;
                cur = child;
            }
        }
        bk::TreePath tp{};
        tp.len = L;
        bool need_compact = false;
        for (int k = 0; k < L; ++k) {
            tp.idx[k] = path[k];
            need_compact = need_compact || (k > 0 && path[k] != k);
        }
        kda_replay_path(d_.state_snap, slot_.state, d_.kda_replay, T, tp, stream_);
        if (cudaGetLastError() != cudaSuccess) return fail("cannot commit tree KDA path");
        if (need_compact) {
            bk::KvCompactPlan plan{};
            const size_t rb = row_bytes(kv_mode_);
            for (int ai = 0; ai < kMlaLayers; ++ai) {
                const int idx = plan.n_planes++;
                plan.ptr[idx] = slot_.kv[ai];
                plan.stride[idx] = rb;
                plan.bytes[idx] = (uint32_t) rb;
                if (kv_mode_ == kKvModeFp8 && slot_.scales[ai]) {
                    const int sidx = plan.n_planes++;
                    plan.ptr[sidx] = reinterpret_cast<uint8_t*>(slot_.scales[ai]);
                    plan.stride[sidx] = sizeof(float);
                    plan.bytes[sidx] = sizeof(float);
                }
            }
            bk::compact_tree_kv(plan, r.pos, tp, stream_);
        }
        {
            ScopedProf _p(kProfDf2Commit, false, stream_);
            df2_compact_taps_bf16(df2_.taps_bf16, g_.tap_width(), tp, stream_);
            if (auto r = launch(df2_commit_steps_[L], [&] { df2_commit_decode(L); }); !r.ok()) return r;
        }
        if (r.logits && (cudaMemcpyAsync(r.logits, h.logits + (size_t) path[L - 1] * kVocab,
                                         kVocab * sizeof(float), cudaMemcpyDeviceToHost, stream_) != cudaSuccess ||
                         cudaStreamSynchronize(stream_) != cudaSuccess))
            return fail("cannot read accepted tree logits");
        *r.tree_accepted = L - 1;
        head_rows_ = L;
        for (int k = 0; k < L; ++k) output_row_[k] = path[k];
        if (r.row_tokens) std::copy_n(out_tok, L, r.row_tokens);
        if (r.next_token) *r.next_token = out_tok[L - 1];
        next_ = r.pos + L;
        window_pos_ = (int) r.pos;
        window_T_ = L;
        last_tree_T_ = T;
        last_tree_path_ = tp;
        window_is_tree_ = true;
        window_valid_ = true;
        return {};
    }
    // Graphs write at a fixed offset with room for the widest step. For a longer
    // scoring group, copy earlier slices immediately before the final step's rows.
    const int width = verify_width();
    const int base = graph_logits_offset();
    for (int first = 0; first < r.n_tokens; first += kWindow) {
        const int n = std::min(kWindow, r.n_tokens - first);
        const bool last = first + n == r.n_tokens;
        head_rows_ = r.row_tokens ? n : (last && (r.next_token || r.logits)) ? 1 : 0;
        const int prefix = std::max(0, n - width);
        head_offset_ = r.row_tokens ? base - prefix : base + n - prefix - 1;
        std::copy_n(r.tokens + first, n, stage_);
        for (int i = 0; i < n;) {
            const int rows = i < prefix ? std::min(width, prefix - i) : n - i;
            const bool want_head = rows > 1 || r.row_tokens || (head_rows_ && i + rows == n);
            int32_t* pos = stage_ + kWindow + i;
            *pos = (int32_t) r.pos + first + i;
            if (cudaMemcpyAsync(s_.tokens, stage_ + i, rows * sizeof(int32_t), cudaMemcpyHostToDevice, stream_) != cudaSuccess ||
                cudaMemcpyAsync(s_.position, pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream_) != cudaSuccess)
                return fail("decode input upload failed");
            auto& step = steps_[want_head ? rows : 0];
            if (auto result = launch(step, [&] { forward(rows, 0, false, want_head); }); !result.ok()) return result;
            if (r.row_tokens && i < prefix &&
                cudaMemcpyAsync(s_.logits + (head_offset_ + i) * kVocab, s_.logits + base * kVocab,
                                rows * kVocab * sizeof(float), cudaMemcpyDeviceToDevice, stream_) != cudaSuccess)
                return fail("cannot retain window logits");
            i += rows;
        }
        int32_t* picks = stage_ + 2 * kWindow;
        const bool draw = r.row_tokens || (last && r.next_token);
        if (head_rows_) {
            // A tail-only request already points at the last row's history and draw counter.
            const int row0 = r.row_tokens ? first : 0;
            sampling_.counter = (r.sampling ? r.sampling->counter : 0) + row0;
            if (history_len_ && cudaMemcpyAsync(history_->base(), r.history + (size_t) row0 * history_len_,
                                                (size_t) head_rows_ * history_len_ * sizeof(int32_t),
                                                cudaMemcpyHostToDevice, stream_) != cudaSuccess)
                return fail("sampling history upload failed");
            const auto h = head_rows();
            if (draw) {
                bk::sample_tokens(h.logits, head_rows_, kVocab, h.history, history_len_, sampling_, s_.pick, stream_);
                if (cudaMemcpyAsync(picks, s_.pick, head_rows_ * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_) != cudaSuccess)
                    return fail("cannot read the sampled tokens");
            }
            if (last && r.logits && cudaMemcpyAsync(r.logits, h.logits + (head_rows_ - 1) * kVocab,
                                                    kVocab * sizeof(float), cudaMemcpyDeviceToHost, stream_) != cudaSuccess)
                return fail("cannot read the last logits");
        }
        if (core::window_sync::host_sync(stream_) != cudaSuccess) return fail("decode window failed");
        if (m_.draft_kind() == DraftKind::Self) token_hist_.insert(token_hist_.end(), stage_, stage_ + n);
        next_ += n;
        if (r.row_tokens) std::copy_n(picks, n, r.row_tokens + first);
        if (last && r.next_token) *r.next_token = picks[head_rows_ - 1];
    }
    window_pos_ = (int) r.pos;
    window_T_ = r.n_tokens;
    window_valid_ = draft_on_ && window_T_ > 1 && window_T_ <= verify_width();
    return {};
}

model::Result Session::settle(int keep) {
    if (keep < 0 || keep > window_T_ || window_pos_ + window_T_ != next_) return fail("invalid kept window");
    ScopedProf _p(kProfSettle, false, stream_);
    if (keep < window_T_) {
        if (!window_valid_) return fail("no recurrent snapshot for this window");
        if (keep == 0) {
            if (cudaMemcpyAsync(slot_.state, d_.state_snap, recurrent_bytes(), cudaMemcpyDeviceToDevice, stream_) != cudaSuccess)
                return fail("cannot restore KDA snapshot");
        } else if (window_is_tree_) {
            bk::TreePath tp = last_tree_path_;
            tp.len = keep;
            kda_replay_path(d_.state_snap, slot_.state, d_.kda_replay, last_tree_T_, tp, stream_);
            if (cudaGetLastError() != cudaSuccess) return fail("cannot replay kept tree KDA path");
        } else {
            kda_replay_prefix(d_.state_snap, slot_.state, d_.kda_replay, window_T_, keep, stream_);
            if (cudaGetLastError() != cudaSuccess) return fail("cannot replay kept KDA rows");
        }
    }
    next_ = window_pos_ + keep;
    if (m_.draft_kind() == DraftKind::Self) commit_history((int) next_);
    window_valid_ = false;
    window_is_tree_ = false;
    return {};
}

model::Result Session::decode_kept(ModelSession* const* sessions, const int* kept, int n) {
    if (!sessions || !kept || n < 1 || n > m_.slots() || sessions[0] != this) return fail("invalid kept sessions");
    if (n == 1) return settle(kept[0]);
    for (int i = 0; i < n; ++i) {
        auto* s = dynamic_cast<Session*>(sessions[i]);
        if (!s || &s->m_ != &m_) return fail("window belongs to another model");
        if (auto r = s->settle(kept[i]); !r.ok()) return r;
    }
    return {};
}

void Session::commit_history(int len) {
    // A restored checkpoint can precede set_history. Unknown positions cannot match a token.
    token_hist_.resize(len, -1);
    if (len < committed_len_) {
        last_ngram_.clear();
        committed_len_ = 0;
    }
    for (; committed_len_ < len; ++committed_len_) {
        Ngram key{-1, -1, -1, -1};
        for (int j = 0; j < (int) key.size() && j <= committed_len_; ++j) {
            const int id = token_hist_[committed_len_ - j];
            if (id < 0) break;
            key[j] = id;
            last_ngram_[key] = committed_len_;
        }
    }
}

model::Result Session::set_history(const int32_t* tokens, int64_t n) {
    if (m_.draft_kind() != DraftKind::Self) return {};
    if (n < 0 || n > context_ || n != next_ || (n && !tokens)) return fail("invalid restored token history");
    for (int64_t i = 0; i < n; ++i)
        if (tokens[i] < 0 || tokens[i] >= kVocab) return fail("restored token outside the vocabulary");
    commit_history(0);
    if (n) token_hist_.assign(tokens, tokens + n);
    commit_history((int) n);
    window_valid_ = false;
    window_is_tree_ = false;
    has_tree_ = false;
    window_T_ = 0;
    return {};
}

void Session::lookup_hints(DraftControl& ctrl) const {
    const int pos = ctrl.pos;
    m_.donor_table().lookup(pos >= 2 ? token_hist_[pos - 2] : -1, pos >= 1 ? token_hist_[pos - 1] : -1,
                            ctrl.anchor, pos >= 2, pos >= 1, ctrl.ids, ctrl.probs, ctrl.hit);
    std::fill_n(ctrl.hint, kDraftBlock, -1);
    // Keys are newest first. Each longer suffix refines the match at the preceding length.
    Ngram key{-1, -1, -1, -1};
    int end = -1;
    for (int j = 0; j < (int) key.size() && j <= pos; ++j) {
        key[j] = j ? token_hist_[pos - j] : ctrl.anchor;
        if (key[j] < 0) break;
        auto match = last_ngram_.find(key);
        if (match == last_ngram_.end()) break;
        end = match->second;
    }
    if (end < 0) return;
    for (int j = 0; j < kDraftBlock && end + 1 + j <= pos; ++j) {
        const int at = end + 1 + j;
        ctrl.hint[j] = at == pos ? ctrl.anchor : token_hist_[at];
    }
}

void Session::draft_step() {
    const bk::PdlScope pdl(true, /*first_plain=*/true);
    g_prof.active = false;
    const auto& w = m_.draft_weights();
    const auto* ctrl = d_.ctrl;
    const auto* embedding = m_.weights().embedding;

    // The clean anchor writes only the next uncommitted cache row. Verification
    // starts at the same position and replaces that row in every MLA layer.
    Pass p{d_.h, d_.xn, d_.out, d_.work, &ctrl->pos, false, true};
    bk::iq_embed_rows(kBf16, embedding, kHidden * sizeof(uint16_t), &ctrl->anchor, 1, kHidden, p.h, stream_);
    layers(p, 0, kDraftCoreStart, 1, 0);
    draft_init_slots(d_.h, embedding, w.mask_embed, w.slot_embed, w.dmtp_down, w.dmtp_up, w.dmtp_g,
                     w.bnd_down, w.bnd_up, w.bnd_g, w.mixer_v, w.mixer_u, w.mixer_g, w.donor_up, w.donor_g, w.p_256,
                     ctrl->ids[0], ctrl->probs[0], ctrl->hit, ctrl->hint, d_.h + kHidden, d_.init_work,
                     kDraftBlock, kHidden, kVocab, kDraftDonorK, kEps, stream_);
    layers(p, kDraftCoreStart, kLayers, kSelfRows, 0, &w);
    head(m_.draft_output(), d_.h + kHidden, kDraftBlock, d_.logits);
    draft_result(kDraftBlock, d_.result, d_.work);
}

void Session::draft_result(int rows, DraftOutput* result, float* work) {
    draft_argmax_prob(d_.logits, rows, m_.draft_vocab_size(), result->ids, result->conf, work, stream_, m_.draft_vocab_ids());
    copy_draft_result(result);
}

void Session::copy_draft_result(const DraftOutput* result) {
    if (cudaMemcpyAsync(draft_output_host_, result, sizeof(DraftOutput), cudaMemcpyDeviceToHost, stream_) != cudaSuccess)
        throw std::runtime_error("draft output transfer failed");
}

void Session::df2_draft_step() {
    const bk::PdlScope pdl(true, /*first_plain=*/true);
    const auto& w = m_.dflash2_weights();
    const auto* ctrl = df2_.ctrl;
    const auto rope = df2_rope(g_);
    df2_init_block(m_.weights().embedding, &ctrl->anchor, w.mask_rows, df2_.x, kHidden, g_.block, g_.mask_id, stream_);

    if (!df2_dump_.empty()) {
        dump_rows(df2_dump_, "block", df2_.x, g_.block * kHidden, stream_);
        const int pos = df2_ctrl_host_->pos, rows = std::min(pos, g_.window);
        if (rows) {
            const size_t stride = g_.kv_width(), capacity = g_.capacity() * stride;
            const size_t offset = (pos - rows) % g_.capacity() * stride;
            dump_rows(df2_dump_, "key", df2_.ring[0].k, rows * stride, stream_, offset, capacity);
            dump_rows(df2_dump_, "value", df2_.ring[0].v, rows * stride, stream_, offset, capacity);
        }
    }

    // The host bounds must also describe a valid segment after restore. Replay reads
    // the anchor from ctrl and derives the exclusive upper bound as anchor + T.
    bk::GqaWindowSeg gs;
    gs.pos0 = gs.min_pos = df2_min_pos_;
    gs.T = g_.block;
    gs.hi = gs.pos0 + gs.T;
    gs.window = g_.attention_window();
    gs.cap = g_.capacity();
    gs.block = true;
    gs.pos_dev = &ctrl->pos;
    gs.causal = false;
    for (int i = 0; i < kDf2Layers; ++i) {
        const auto& l = w.layers[i];
        const auto& ring = df2_.ring[i];
        wg::norm_pack(df2_.x, l.attn_norm, kEps, kHidden, g_.block, s_.act, nullptr, stream_);
        decode_product(wg::Format::F8, kHidden, {fp8_matrix(l.q, df2_.q), fp8_matrix(l.k, df2_.kb),
                                               fp8_matrix(l.v, df2_.vb)}, g_.block);
        bk::attn_qk_prepare(df2_.q, df2_.kb, df2_.vb, l.q_norm, l.k_norm, kEps, rope, ctrl->pos3, g_.block,
                            g_.heads, g_.kv_heads, df2_.qo, ring.k, ring.v, 0, stream_, kDf2HeadDim, false,
                            g_.capacity(), &ctrl->pos);
        gs.k_cache = ring.k;
        gs.v_cache = ring.v;
        {
            // At wraparound the first tile's masked prefix can alias this block's KV.
            // Finish the writes before attention prefetches the tile.
            const bk::PdlScope attention(true, /*first_plain=*/true);
            bk::gqa_window_attn_segs(df2_.qo, g_.heads, g_.kv_heads, kDf2HeadDim, &gs, 1, df2_.att_scr,
                                     g_.window + g_.block, nullptr, stream_, false, s_.act_bf16());
        }
        decode_product(wg::Format::F8, g_.q_width(), {fp8_matrix(l.o, df2_.x)}, g_.block, wg::Epilogue::Add);
        wg::norm_pack(df2_.x, l.ffn_norm, kEps, kHidden, g_.block, s_.act, nullptr, stream_);
        decode_product(wg::Format::F8, kHidden, {fp8_matrix(l.gate, df2_.gate), fp8_matrix(l.up, df2_.up)}, g_.block);
        bk::swiglu_bf16(df2_.gate, df2_.up, s_.act, g_.block, g_.ff, g_.ff, stream_);
        decode_product(wg::Format::F8, g_.ff, {fp8_matrix(l.down, df2_.x)}, g_.block, wg::Epilogue::Add);
    }
    wg::norm_pack(df2_.x + kHidden, w.norm, kEps, kHidden, g_.drafts(), s_.act, nullptr, stream_);
    decode_product(wg::Format::F8, kHidden, {fp8_matrix(m_.draft_output(), d_.logits)}, g_.drafts());
    if (!w.has_selector) {
        draft_result(g_.drafts(), df2_.result, df2_.argmax_work);
        return;
    }
    // Both projections read the same normalized mask rows from s_.act.
    decode_product(wg::Format::F8, kHidden, {fp8_matrix(w.sel_h, df2_.sel_h)}, g_.drafts());
    bk::row_logprobs(d_.logits, g_.drafts(), m_.draft_vocab_size(), df2_.dummy_picks, g_.top_k, df2_.lp,
                     df2_.lp_scr, stream_);
    if (const auto* vocab_ids = m_.draft_vocab_ids())
        df2_remap_lp_ids(df2_.lp, g_.drafts(), g_.top_k, vocab_ids, stream_);
    if (tree_on_) {
        bk::candidate_tree(df2_.lp, bk::kLogprobStride, g_.top_k, df2_.sel_h, w.pred, w.succ, kDf2SelRank,
                           &ctrl->anchor, g_.drafts(), spec_window_, d_.d_tree, stream_,
                           w.unary_scale, w.correction_scale, df2_.sel_pairs);
        if (cudaMemcpyAsync(h_dtree_, d_.d_tree, sizeof(bk::DraftTree), cudaMemcpyDeviceToHost, stream_) != cudaSuccess)
            throw std::runtime_error("dflash2 tree transfer failed");
        return;
    }
    bk::candidate_path(df2_.lp, bk::kLogprobStride, g_.top_k, df2_.sel_h, w.pred, w.succ, kDf2SelRank,
                       &ctrl->anchor, g_.drafts(), df2_.result->ids, df2_.result->conf, bk::CandidateDraw{},
                       stream_, w.unary_scale, w.correction_scale, df2_.sel_pairs);
    if (!df2_dump_.empty()) {
        const int n = g_.drafts();
        dump_rows(df2_dump_, "hidden", s_.act_bf16(), n * kHidden, stream_);
        dump_rows(df2_dump_, "projected", df2_.sel_h, n * kDf2SelRank, stream_);
        dump_rows(df2_dump_, "logits", d_.logits, n * m_.draft_vocab_size(), stream_);
        dump_rows(df2_dump_, "unary", df2_.lp, n * bk::kLogprobStride, stream_);
        dump_rows(df2_dump_, "pairs", df2_.sel_pairs, n * g_.top_k * g_.top_k, stream_);
        dump_rows(df2_dump_, "picks", df2_.result->ids, n, stream_);
        dump_rows(df2_dump_, "conf", df2_.result->conf, n, stream_);
        df2_dump_.clear();
    }
    copy_draft_result(df2_.result);
}

model::Result Session::draft_begin(int32_t anchor, int64_t pos, int) {
    if (!draft_on_) return {model::Status::NotImplemented, "bailing_hybrid: drafter disabled"};
    if (draft_pending_) return fail("a draft is already pending");
    if (pos != next_ || pos < 0 || pos >= context_) return fail("invalid draft position");
    if (anchor < 0 || anchor >= kVocab) return fail("draft anchor outside the vocabulary");
    // draft_begin accepts the entire preceding prefix even when the caller skipped decode_kept.
    window_valid_ = false;
    window_is_tree_ = false;
    has_tree_ = false;
    if (dflash2_on_) {
        ScopedProf _p(kProfDf2Draft, false, stream_);
        auto& ctrl = *df2_ctrl_host_;
        ctrl = {};
        ctrl.anchor = anchor;
        ctrl.pos = (int32_t) pos;
        for (int t = 0; t < g_.block; ++t) std::fill_n(ctrl.pos3 + t * 3, 3, ctrl.pos + t);
        if (cudaMemcpyAsync(df2_.ctrl, df2_ctrl_host_, sizeof(Df2Control), cudaMemcpyHostToDevice, stream_) != cudaSuccess)
            return fail("dflash2 control upload failed");
        if (df2_min_pos_ != df2_graph_min_pos_) {
            draft_graph_ = {};
            df2_graph_min_pos_ = df2_min_pos_;
        }
        if (auto r = launch(draft_graph_, [this] { df2_draft_step(); }); !r.ok()) return r;
    } else {
        commit_history((int) pos);
        draft_ctrl_host_->anchor = anchor;
        draft_ctrl_host_->pos = (int32_t) pos;
        lookup_hints(*draft_ctrl_host_);
        if (cudaMemcpyAsync(d_.ctrl, draft_ctrl_host_, sizeof(DraftControl), cudaMemcpyHostToDevice, stream_) != cudaSuccess)
            return fail("draft control upload failed");
        if (auto r = launch(draft_graph_, [this] { draft_step(); }); !r.ok()) return r;
    }
    draft_pending_ = true;
    if (draft_launch_hook_) (*draft_launch_hook_)();
    return {};
}

model::Result Session::draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed&) {
    n = 0;
    if (!draft_on_) return {model::Status::NotImplemented, "bailing_hybrid: drafter disabled"};
    if (!draft_pending_) return fail("no pending draft");
    draft_pending_ = false;
    if (core::window_sync::host_sync(stream_) != cudaSuccess) return fail("draft window failed");
    if (max_n < 0 || (max_n && (!ids || !conf))) return fail("invalid draft output");
    if (tree_on_) {
        static const bool fixed = [] {
            const char* e = std::getenv("BASALT_TREE_FIXED");
            return e && std::strcmp(e, "1") == 0;
        }();
        static const float slope = [] {
            const char* e = std::getenv("BASALT_TREE_SLOPE");
            if (e && e[0]) {
                char* end = nullptr;
                const float v = std::strtof(e, &end);
                if (end != e && std::isfinite(v) && v >= 0.0f) return v;
            }
            return 0.04f;
        }();
        static const int cap_t = [] {
            const char* e = std::getenv("BASALT_TREE_MAX_T");
            return (e && e[0]) ? std::atoi(e) : 15;
        }();
        static const int ctx_cap = [] {
            const char* e = std::getenv("BASALT_TREE_CTX_CAP");
            return (e && e[0]) ? std::atoi(e) : 65536;
        }();
        static const bool use_buckets = [] {
            const char* e = std::getenv("BASALT_TREE_BUCKETS");
            return e && std::strcmp(e, "1") == 0;
        }();
        static const bool mla_t6 = [] {
            const char* e = std::getenv("BASALT_MLA_T6");
            return e && std::strcmp(e, "1") == 0;
        }();
        static const float mla_k = [] {
            const char* e = std::getenv("BASALT_TREE_MLA_K");
            if (e && e[0]) {
                char* end = nullptr;
                const float v = std::strtof(e, &end);
                if (end != e && std::isfinite(v) && v >= 0.0f) return v;
            }
            return 0.35f;
        }();
        int max_nodes = std::min({h_dtree_->n_nodes, spec_window_, max_n + 1, kWindow});
        if (cap_t >= 2 && cap_t < max_nodes) max_nodes = cap_t;
        if (ctx_cap > 0 && !fixed && next_ >= ctx_cap) max_nodes = std::min(max_nodes, 4);
        int best_T = max_nodes;
        if (!fixed && max_nodes >= 2) {
            const float pass_cost = mla_k * ((float) next_ / 32768.0f);
            float reach[kWindow];
            reach[0] = 1.0f;
            float exp_len = 1.0f;
            best_T = 2;
            float best_score = -1.0f;
            for (int t = 1; t < max_nodes; ++t) {
                const int par = h_dtree_->parent[t];
                const float ep = std::clamp(h_dtree_->edge_p[t], 0.0f, 1.0f);
                reach[t] = (par >= 0 && par < t) ? reach[par] * ep : 0.0f;
                exp_len += reach[t];
                const int T = t + 1;
                const int kv_passes = (T <= 4) ? 1
                    : (mla_t6 && (T == 6 || T == 11 || T == 12 || T == 16)) ? (T + 5) / 6
                    : (T + 4) / 5;
                const float cost = 1.0f + slope * (float) (T - 1) + (float) (kv_passes - 1) * pass_cost;
                const float score = exp_len / cost;
                if (score > best_score) {
                    best_score = score;
                    best_T = T;
                }
            }
            if (use_buckets) {
                static constexpr int kBuckets[] = {2, 4, 6, 8, 10, 12, 15, 16};
                int snapped = max_nodes;
                for (int b : kBuckets) {
                    if (b >= best_T) {
                        snapped = std::min(b, max_nodes);
                        break;
                    }
                }
                best_T = std::max(2, snapped);
            }
        }
        has_tree_ = best_T >= 2;
        n = std::max(0, best_T - 1);
        for (int i = 0; i < n; ++i) {
            ids[i] = h_dtree_->tokens[i + 1];
            conf[i] = i == 0 ? 2.0f : std::clamp(h_dtree_->edge_p[i + 1], 0.0f, 1.0f);
        }
        return {};
    }
    n = std::min({dflash2_on_ ? g_.drafts() : kDraftBlock, spec_window_ - 1, max_n});
    std::copy_n(draft_output_host_->ids, n, ids);
    std::copy_n(draft_output_host_->conf, n, conf);
    return {};
}

model::Result Session::set_logit_bias(const float* bias) {
    std::string err;
    if (!draws_.set_bias(bias, stream_, err)) return fail(err);
    return {};
}

model::Result Session::copy_logits(int row, float* out) {
    if (!out || row < 0 || row >= head_rows_) return fail("no logits for that row");
    if (cudaMemcpy(out, head_rows().logits + (size_t) output_row_[row] * kVocab, kVocab * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
        return fail("logit copy failed");
    return {};
}

model::Result Session::resample_row(int row, const uint32_t* mask, const float* bias, int32_t& token) {
    if (row < 0 || row >= head_rows_) return fail("no logits for that row");
    std::string err;
    if (!draws_.redraw(head_rows(), row, sampling_, mask, bias, true, s_.pick, &token, err)) return fail(err);
    return {};
}

model::Result Session::row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) {
    if (!picks || !out || row0 < 0 || n < 1 || row0 > head_rows_ - n || top < 0 || top > bk::kLogprobMaxTop)
        return fail("invalid log probability request");
    float* device_out = s_.lp + bk::row_logprobs_scratch_floats(n, kVocab);
    if (draws_.logprobs(head_rows(), row0, n, picks, top, s_.lp, device_out, s_.pick, out) != core::HeadDraws::Logprobs::ok)
        return fail("cannot read log probabilities");
    return {};
}

model::Result Session::running_state(int64_t pos, bool save, core::RunningState& state) {
    if (pos < 0 || pos > context_ || (save && pos != next_)) return fail("invalid recurrent checkpoint position");
    if (auto r = kv_back(pos); !r.ok()) return r;
    state = {};
    state.stream = stream_;
    state.regions.push_back({slot_.state, recurrent_bytes()});
    return {};
}

model::Result Session::running_restored(int64_t pos, const uint8_t*) {
    if (pos < 0 || pos > context_) return fail("invalid recurrent checkpoint position");
    if (dflash2_on_ && g_.ubtree() && pos)
        return fail("UBTree requires a replayed prefix, cannot restore a target-only checkpoint");
    if (dflash2_on_) {
        // Checkpoints contain only the target state. No earlier sidecar cells are readable.
        if (auto r = df2_reset((int) pos); !r.ok()) return r;
        draft_graph_ = {};
        df2_graph_min_pos_ = df2_min_pos_;
    } else if (draft_on_) commit_history((int) pos);
    window_valid_ = false;
    window_is_tree_ = false;
    has_tree_ = false;
    window_T_ = 0;
    next_ = pos;
    head_rows_ = 0;
    return {};
}

// A compressed MLA row holds both the latent and the rotated key. KDA is saved by running_state.
model::Result Session::save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (positions < 0 || positions > next_) return fail("invalid cache checkpoint position");
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return fail("session stream failed before save");
    const size_t row = row_bytes(kv_mode_);
    auto save = [](core::ConversationBuffer& b, const void* src, size_t bytes) {
        b.resize_for_overwrite(bytes);
        return b.visit(0, bytes, [&](uint8_t* p, size_t n, size_t at) {
            return core::device_copy(p, static_cast<const uint8_t*>(src) + at, n, cudaMemcpyDeviceToHost) == cudaSuccess;
        });
    };
    kv.clear();
    for (int i = 0; i < kMlaLayers; ++i) {
        auto& k = kv.emplace_back();
        k.format = cell_format();
        k.page_size = k.heads = 1;
        k.head_dim = kCache;
        k.cells = positions;
        if (!save(k.k, slot_.kv[i], positions * row) ||
            (slot_.scales[i] && !save(k.k_scale, slot_.scales[i], positions * sizeof(float))))
            return fail("cannot save MLA cache");
    }
    return {};
}

model::Result Session::restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (positions < 0 || positions > context_ || kv.size() != kMlaLayers) return fail("invalid MLA cache extent");
    const size_t row = row_bytes(kv_mode_);
    const size_t scales = kv_mode_ == kKvModeFp8 ? positions * sizeof(float) : 0;
    for (const auto& k : kv)
        if (k.format != cell_format() || k.page_size != 1 || k.heads != 1 || k.head_dim != kCache ||
            k.cells != positions || k.k.size() < positions * row || k.k_scale.size() < scales)
            return fail("incompatible MLA cache");
    if (auto r = kv_back(positions); !r.ok()) return r;
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return fail("session stream failed before restore");
    auto restore = [](const core::ConversationBuffer& b, void* dst, size_t bytes) {
        return b.visit(0, bytes, [&](const uint8_t* p, size_t n, size_t at) {
            return core::device_copy(static_cast<uint8_t*>(dst) + at, p, n, cudaMemcpyHostToDevice) == cudaSuccess;
        });
    };
    for (int i = 0; i < kMlaLayers; ++i) {
        if (!restore(kv[i].k, slot_.kv[i], positions * row) ||
            (slot_.scales[i] && !restore(kv[i].k_scale, slot_.scales[i], scales)))
            return fail("cannot restore MLA cache");
    }
    return {};
}

model::Result Session::set_low_memory(bool, int64_t& slots) {
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return fail("session stream failed");
    slots = kRouted;
    return {};
}

std::string Session::info_words() const {
    const char* format = kv_mode_ == kKvModeNvfp4 ? "nvfp4" : kv_mode_ == kKvModeFp8 ? "fp8" : "fp16";
    return std::string("kv=") + format + " kv_bytes=" + std::to_string(cells_bytes(context_)) +
           " draft_vocab=" + std::to_string(m_.draft_vocab_size()) +
           " gpu_weight_bytes=" + std::to_string(m_.weight_bytes()) +
           " expert_bytes=" + std::to_string(kExpertBytes) + " host_weight_bytes=0 host_embedding_bytes=0 " +
           program::spill_words({0, kRouted, 0});
}

}  // namespace basalt::models::bailing_hybrid
