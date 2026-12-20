#include "models/bailing_hybrid/session.hpp"
#include "models/bailing_hybrid/kernels/kda.hpp"
#include "models/bailing_hybrid/kernels/router_noaux.hpp"

#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/fp8_gemm.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/moe_ffn.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/log.hpp"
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

wg::Matrix fp8_matrix(const Fp8Matrix& w, float* y) {
    wg::Matrix m{w.codes, w.rows, nullptr, y, w.rows};
    m.row_scales = w.row_scales;
    return m;
}

wg::Matrix bf16_matrix(const uint16_t* w, int n, float* y) {
    return {reinterpret_cast<const uint8_t*>(w), n, nullptr, y, n};
}

// Each decode product finishes before the next uses its split sums and tickets.
wg::Workspace window_workspace() {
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
    kProfCount
};

constexpr const char* kProfNames[kProfCount] = {
    "embed", "kda_proj", "kda_b", "kda_front", "kda_scan", "kda_norm", "kda_o",
    "mla_proj", "mla_prep", "mla_abs_q", "mla_unpack_kv", "mla_expand_kv", "mla_attend", "mla_proj_v", "mla_o",
    "ffn_l0", "ffn_shared", "moe_router", "moe_experts", "lm_head", "norm_add"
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

size_t Session::Scratch::layout(int context, core::DeviceArena* arena) {
    const int rows = std::min(context, kChunk), pairs = rows * kTop;
    size_t bytes = 0;
    auto take = [&]<class T>(T*& p, size_t count) {
        const size_t n = count * sizeof(T);
        bytes = ((bytes + 255) & ~size_t(255)) + n;
        p = arena ? static_cast<T*>(arena->alloc(n)) : nullptr;
    };
    take(h, rows * kHidden);
    take(xn, rows * kHidden);
    take(out, rows * kHidden);
    take(work, rows * kWork);
    // The expanded KV chunk fits after all prompt queries and accumulators. Size by context,
    // since even one query at the end of a prompt can attend to a full chunk.
    static_assert(kKvChunk <= kChunk);
    const int keys = std::min(context, kKvChunk);
    c_kv_bf16 = work ? reinterpret_cast<uint16_t*>(work + rows * kMlaPrompt) : nullptr;
    k_rope_f16 = work ? c_kv_bf16 + keys * kRank : nullptr;
    kv_expanded_bf16 = work ? k_rope_f16 + keys * kRope : nullptr;
    static_assert(kDense >= 2 * kInner);   // FP8 FFN rows or BF16 attention rows
    take(act, std::max(wg::act_bytes(kDense), (size_t) rows * kDense));
    ws = window_workspace();
    take(ws.partial, ws.partial_floats);
    take(ws.tickets, ws.tickets_n);
    take(scales, rows);
    take(attention, mla_decode_workspace_bytes(1, kHeads, kRank, kSplits));
    take(router, rows * kExperts);
    take(weights, pairs);
    take(ids, pairs);
    take(tok, pairs);
    take(dst, pairs);
    take(exp, pairs);
    take(bounds, kExperts + 1);
    take(tile, kExperts + 1);
    take(block, kExperts + 1);
    take(block_gate, kExperts + 1);
    take(groups, 1);
    take(ptr, kTop);
    take(xh, kHidden);
    take(intermediate, pairs * kFF);
    take(a4x, fp4::token_bytes(rows, kHidden));
    take(a4h, fp4::a4_bytes(pairs, kFF, kExperts));
    take(gsx, rows);
    take(gsh, fp4::scale_count(pairs, kExperts));
    take(logits, (kWindow + 1) * kVocab);
    take(lp, bk::row_logprobs_scratch_floats(kWindow, kVocab) + kWindow * bk::kLogprobStride);
    take(pick, kWindow);
    take(tokens, std::max(rows, 2));
    position = tokens ? tokens + 1 : nullptr;   // decode stages one token and its position together
    return bytes;
}

size_t Session::workspace_bytes(int context) { return Scratch{}.layout(context, nullptr); }

model::Result Session::init() {
    layout_ = bk::native_expert_layout(kNvfp4, kNvfp4, kHidden, kFF);
    if (layout_.bytes != kBlob || !moe::tile_layout_ok(layout_) || !fp4::tma_fits(kHidden, kFF))
        return fail("unsupported NVFP4 expert layout");
    if (cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking) != cudaSuccess ||
        cudaMallocHost(&stage_, 3 * kWindow * sizeof(int32_t)) != cudaSuccess)
        return fail("cannot create the decode stream or staging buffer");
    if (cublasCreate(&blas_) != CUBLAS_STATUS_SUCCESS || cublasSetStream(blas_, stream_) != CUBLAS_STATUS_SUCCESS)
        return fail("cannot initialize cuBLAS for prefill");
    try {
        const size_t cells = (size_t) kMlaLayers * context_;
        cache_ = std::make_unique<core::DeviceArena>(recurrent_bytes() + cells_bytes(context_), m_.device());
        state_ = static_cast<float*>(cache_->alloc(recurrent_bytes()));
        rings_ = state_ + kKdaLayers * kState;
        kv_ = static_cast<uint8_t*>(cache_->alloc(cells * row_bytes(kv_mode_)));
        if (kv_mode_ == kKvModeFp8) kv_scales_ = static_cast<float*>(cache_->alloc(cells * sizeof(float), alignof(float)));
        work_ = std::make_unique<core::DeviceArena>(workspace_bytes(context_), m_.device());
        s_.layout(context_, work_.get());
        if (s_.ws.tickets_n && cudaMemsetAsync(s_.ws.tickets, 0, s_.ws.tickets_n * sizeof(int32_t), stream_) != cudaSuccess)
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
    if (blas_) cublasDestroy(blas_);
    for (auto* p : draw_buffers_) cudaFree(p);
    if (stage_) cudaFreeHost(stage_);
    if (stream_) cudaStreamDestroy(stream_);
}

void Session::prompt_pack(const float* input, int rows, int k) {
    bk::fp8_a8_quantize_f32(input, k, rows, s_.act, s_.scales, stream_);
}

void Session::prompt_project(const Fp8Matrix& w, float* out, int rows) {
    bk::fp8_a8_gemm_f32({s_.act, s_.scales, w.codes, w.w_scales_bf16, w.rows, w.k, rows}, out, stream_);
}

void Session::decode_product(wg::Format fmt, int k, std::initializer_list<wg::Matrix> matrices, wg::Epilogue epi) {
    wg::Call c;
    c.fmt = fmt;
    c.K = k;
    c.n = (int) matrices.size();
    std::copy(matrices.begin(), matrices.end(), c.m);
    c.epi = epi;
    wg::gemm(c, s_.act, 1, s_.ws, stream_);
}

void Session::kda(const KdaWeights& w, int index, int rows, bool prompt) {
    const int n = rows * kInner;
    float *q = s_.work, *k = q + n, *v = k + n, *f = v + n, *z = f + n;
    float *qt = z + n, *kt = qt + n, *vt = kt + n, *decay = vt + n;
    float *scan = decay + n, *norm = scan + n, *b = norm + n, *beta = b + rows * kHeads;
    float* conv = rings_ + index * 3 * kRing;
    {
        ScopedProf _p(kProfKdaProj, prompt, stream_);
        if (prompt) {
            prompt_pack(s_.xn, rows, kHidden);
            prompt_project(w.q, q, rows);
            prompt_project(w.k, k, rows);
            prompt_project(w.v, v, rows);
            prompt_project(w.f, f, rows);
            prompt_project(w.g, z, rows);
        } else {
            decode_product(wg::Format::F8, kHidden, {fp8_matrix(w.q, q), fp8_matrix(w.k, k), fp8_matrix(w.v, v)});
            decode_product(wg::Format::F8, kHidden, {fp8_matrix(w.f, f), fp8_matrix(w.g, z)});
        }
    }
    {
        ScopedProf _p(kProfKdaB, prompt, stream_);
        if (prompt) {
            bk::to_bf16(s_.xn, s_.act_bf16(), rows * kHidden, stream_);
            prompt_gemm(blas_, s_.act_bf16(), w.b, b, rows, kHeads, kHidden);
        } else {
            bk::bf16_gemv_fp32_mmvf(s_.xn, w.b, b, kHidden, kHeads, stream_);
        }
    }
    {
        ScopedProf _p(kProfKdaFront, prompt, stream_);
        kda_front(q, k, v, f, b, w.q_conv, w.k_conv, w.v_conv, w.a_neg, w.dt_bias,
                  conv, conv + kRing, conv + 2 * kRing, qt, kt, vt, decay, beta, rows, kHeads, kDim, 1, stream_);
    }
    {
        ScopedProf _p(kProfKdaScan, prompt, stream_);
        kda_scan(state_ + index * kState, qt, kt, vt, decay, beta, scan, rows, kHeads, kDim, kDim, stream_);
    }
    {
        ScopedProf _p(kProfKdaNorm, prompt, stream_);
        kda_norm(scan, z, w.o_norm, norm, rows * kHeads, kDim, kEps, stream_);
    }
    {
        ScopedProf _p(kProfKdaO, prompt, stream_);
        if (prompt) {
            prompt_pack(norm, rows, kInner);
            prompt_project(w.o, s_.out, rows);
        } else {
            wg::pack(norm, kInner, kInner, 1, s_.act, stream_);
            decode_product(wg::Format::F8, kInner, {fp8_matrix(w.o, s_.h)}, wg::Epilogue::Add);
        }
    }
}

void Session::mla(const MlaWeights& w, int index, int rows, int pos, bool prompt) {
    const float scale = 1.f / std::sqrt(float(kDim + kRope));
    const size_t start = (size_t) index * context_;
    uint8_t* cache = kv_ + start * row_bytes(kv_mode_);
    float* scales = kv_scales_ ? kv_scales_ + start : nullptr;
    float *qa = s_.work, *q = qa + rows * kQuery;
    float *kv = q + rows * kQWidth, *gate = kv + rows * kCache, *nope = gate + rows * kHeads;
    float *rope = nope + rows * kInner, *scratch = rope + rows * kHeads * kRope;
    {
        ScopedProf _p(kProfMlaProj, prompt, stream_);
        if (prompt) {
            prompt_gemm(blas_, s_.act_bf16(), w.q_a, qa, rows, kQuery, kHidden);
            prompt_gemm(blas_, s_.act_bf16(), w.kv_a, kv, rows, kCache, kHidden);
            prompt_gemm(blas_, s_.act_bf16(), w.gate, gate, rows, kHeads, kHidden);
        } else {
            decode_product(wg::Format::Bf16, kHidden, {bf16_matrix(w.q_a, kQuery, qa), bf16_matrix(w.kv_a, kCache, kv)});
            bk::bf16_gemv_fp32_mmvf(s_.xn, w.gate, gate, kHidden, kHeads, stream_);
        }
        wg::norm_pack(qa, w.q_norm, kEps, kQuery, rows, s_.act, nullptr, stream_);
        if (prompt) prompt_gemm(blas_, s_.act_bf16(), w.q_b, q, rows, kQWidth, kQuery);
        else decode_product(wg::Format::Bf16, kQuery, {bf16_matrix(w.q_b, kQWidth, q)});
    }
    {
        ScopedProf _p(kProfMlaPrep, prompt, stream_);
        mla_prepare_kv_and_rope(q, kv, w.kv_norm, cache, scales, nope, rope, prompt ? nullptr : s_.position,
                                pos, context_, rows, kHeads, kRank, kDim, kRope, kEps, kTheta, kv_mode_, stream_);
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
    } else {
        float *abs = scratch, *latent = abs + rows * kHeads * kRank;
        {
            ScopedProf _p(kProfMlaAbsQ, false, stream_);
            mla_absorb_q(nope, w.uk, abs, rows, kHeads, kDim, kRank, stream_);
        }
        {
            ScopedProf _p(kProfMlaAttend, false, stream_);
            mla_decode_attend(abs, rope, cache, scales, s_.position, 0, context_, rows, kHeads, kRank, kRope,
                              scale, kv_mode_, s_.attention, kSplits, latent, stream_);
        }
        {
            ScopedProf _p(kProfMlaProjV, false, stream_);
            mla_project_v(latent, w.uv, value, rows, kHeads, kDim, kRank, stream_);
        }
    }
    {
        ScopedProf _p(kProfMlaO, prompt, stream_);
        mla_head_gate(value, gate, rows, kHeads, kDim, stream_);
        wg::pack(value, kInner, kInner, rows, s_.act, stream_);
        if (prompt) prompt_gemm(blas_, s_.act_bf16(), w.o, s_.out, rows, kHidden, kInner);
        else decode_product(wg::Format::Bf16, kInner, {bf16_matrix(w.o, kHidden, s_.h)}, wg::Epilogue::Add);
    }
}

void Session::experts(const Layer& w, int rows, bool prompt) {
    const int pairs = rows * kTop;
    {
        ScopedProf _p(kProfMoeRouter, prompt, stream_);
        if (prompt) {
            prompt_gemm(blas_, s_.xn, w.router, s_.router, rows, kExperts, kHidden);
        } else {
            bk::RouterArgs args;
            args.n_expert = kExperts;
            args.n_embd = kHidden;
            args.k = kTop;
            bk::router_logits(s_.xn, w.router, rows, args, s_.router, stream_);
        }
        router_noaux_tc(s_.router, w.bias, s_.ids, s_.weights, rows, kExperts, kGroups, kTopGroups, kTop, true,
                        kRouteScale, stream_);
    }
    float* routed = s_.work;
    {
        ScopedProf _p(kProfMoeExperts, prompt, stream_);
        if (prompt) {
            static_assert(kExperts <= fp4::kMaxBatch);
            moe::group(s_.ids, rows, kTop, kExperts, s_.bounds, s_.tok, s_.dst, s_.exp, stream_);
            fp4::plan_blocks(s_.bounds, kExperts, s_.tile, s_.block, stream_, s_.block_gate);
            fp4::quantize_tokens(s_.xn, rows, kHidden, kHidden, s_.a4x, s_.gsx, stream_);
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
            bk::moe_plan(s_.ids, rows, kTop, kExperts, w.expert_ptrs, s_.ptr, s_.bounds, s_.groups, s_.dst, s_.tok, stream_);
            const moe::TilePlan plan{s_.ptr, s_.bounds, s_.groups, s_.dst, s_.tok, pairs};
            moe::rows_xh(layout_, s_.xn, rows, s_.xh, nullptr, nullptr, 0, stream_);
            moe::gate_up_layout(layout_, kExperts, plan, s_.xh, s_.intermediate, stream_);
            moe::down_layout(layout_, kExperts, plan, s_.intermediate, routed, stream_);
        }
        moe_combine_unweighted_shared_f32(s_.h, routed, s_.weights, s_.out, rows, kTop, kHidden, stream_);
    }
}

void Session::ffn(const Layer& w, int rows, bool prompt) {
    const int width = w.gate.rows;
    float *gate = s_.work, *up = gate + rows * width;
    {
        ScopedProf _p(w.experts ? kProfFfnShared : kProfFfnL0, prompt, stream_);
        if (prompt) {
            prompt_pack(s_.xn, rows, kHidden);
            prompt_project(w.gate, gate, rows);
            prompt_project(w.up, up, rows);
            bk::swiglu_scaled(gate, up, nullptr, nullptr, gate, rows, width, width, stream_);
            prompt_pack(gate, rows, width);
            prompt_project(w.down, s_.out, rows);
        } else {
            // The window SwiGLU epilogue requires NVFP4. Pack the two scaled FP8 products in one pass.
            decode_product(wg::Format::F8, kHidden, {fp8_matrix(w.gate, gate), fp8_matrix(w.up, up)});
            bk::swiglu_bf16(gate, up, s_.act, 1, width, width, stream_);
            decode_product(wg::Format::F8, width, {fp8_matrix(w.down, w.experts ? s_.out : s_.h)},
                           w.experts ? wg::Epilogue::Store : wg::Epilogue::Add);
        }
    }
    if (w.experts) experts(w, rows, prompt);
    else if (prompt) {
        ScopedProf _p(kProfNormAdd, prompt, stream_);
        bk::add_inplace(s_.h, s_.out, rows * kHidden, stream_);
    }
}

void Session::forward(int rows, int pos, bool prompt, bool head) {
    // Both the warm step and graph capture start after the token upload.
    const bk::PdlScope pdl(!prompt, /*first_plain=*/true);
    g_prof.active = g_prof.enabled && (prompt || !m_.capture());
    const auto& w = m_.weights();
    {
        ScopedProf _p(kProfEmbed, prompt, stream_);
        bk::iq_embed_rows(kBf16, w.embedding, kHidden * sizeof(uint16_t), s_.tokens, rows, kHidden, s_.h, stream_);
    }
    for (int i = 0; i < kLayers; ++i) {
        const auto& l = w.layers[i];
        {
            ScopedProf _p(kProfNormAdd, prompt, stream_);
            if (prompt && !is_mla(i)) bk::rms_norm_rows(s_.h, l.attn_norm, rows, kHidden, kEps, s_.xn, stream_);
            else wg::norm_pack(s_.h, l.attn_norm, kEps, kHidden, rows, s_.act, prompt ? nullptr : s_.xn, stream_);
        }
        if (is_mla(i)) mla(l.mla, i / kPeriod, rows, pos, prompt);
        else kda(l.kda, i - i / kPeriod, rows, prompt);
        {
            ScopedProf _p(kProfNormAdd, prompt, stream_);
            if (prompt) {
                bk::add_inplace(s_.h, s_.out, rows * kHidden, stream_);
                bk::rms_norm_rows(s_.h, l.ffn_norm, rows, kHidden, kEps, s_.xn, stream_);
            } else {
                wg::norm_pack(s_.h, l.ffn_norm, kEps, kHidden, 1, s_.act, s_.xn, stream_);
            }
        }
        ffn(l, rows, prompt);
    }
    if (head) {
        ScopedProf _p(kProfLmHead, prompt, stream_);
        wg::norm_pack(s_.h, w.output_norm, kEps, kHidden, 1, s_.act, nullptr, stream_);
        decode_product(wg::Format::F8, kHidden, {fp8_matrix(w.output, s_.logits)});
    }
    if (g_prof.active) {
        if (prompt) g_prof.report_and_reset(pos, rows);
        else {
            g_prof.dec_calls++;
            g_prof.last_pos = (int) next_;
        }
    }
}

model::Result Session::begin(const int32_t* tokens, int n, int64_t pos) {
    if (!tokens || n < 1) return fail("empty token window");
    if (pos < 0 || pos > context_ - n) return {model::Status::Refused, "bailing_hybrid: window outside the context"};
    if (pos && pos != next_) return fail("position does not match the recurrent state");
    for (int i = 0; i < n; ++i)
        if (tokens[i] < 0 || tokens[i] >= kVocab) return fail("token outside the vocabulary");
    if (!pos && cudaMemsetAsync(state_, 0, recurrent_bytes(), stream_) != cudaSuccess)
        return fail("cannot reset KDA state and convolution rings");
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
        done += rows;
        next_ += rows;
        if (r.progress) r.progress(done);
    }
    return {};
}

model::Result Session::step(bool head) {
    auto& s = steps_[head ? 1 : 0];
    std::string err;
    const bool graph = m_.capture() && s.warm;
    if (!graph || !s.graph.valid()) {
        cold_ = cold_ || !s.warm || graph;
        if (graph && !s.graph.begin(stream_, err)) return fail(err);
        try {
            forward(1, 0, false, head);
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
    return {s_.logits + (head_rows_ > 1 ? kVocab : 0), stream_, history, history_len_};
}

model::Result Session::decode_window(const model::DecodeRequest& r) {
    if (r.history_len < 0) return fail("negative sampling history length");
    if (auto result = begin(r.tokens, r.n_tokens, r.pos); !result.ok()) return result;
    cold_ = false;
    history_len_ = r.history ? r.history_len : 0;
    if (history_len_) {
        const size_t bytes = (size_t) history_len_ * (r.row_tokens ? std::min(kWindow, r.n_tokens) : 1) * sizeof(int32_t);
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

    // Retain up to max_verify_window() logits. Each graph writes the same single row, so only
    // an all-row draw needs a device copy. The pinned input words remain live until the group finishes.
    for (int first = 0; first < r.n_tokens; first += kWindow) {
        const int n = std::min(kWindow, r.n_tokens - first);
        const bool last = first + n == r.n_tokens;
        head_rows_ = r.row_tokens ? n : (last && (r.next_token || r.logits)) ? 1 : 0;
        for (int i = 0; i < n; ++i) {
            int32_t* pair = stage_ + 2 * i;
            pair[0] = r.tokens[first + i];
            pair[1] = (int32_t) r.pos + first + i;
            if (cudaMemcpyAsync(s_.tokens, pair, 2 * sizeof(int32_t), cudaMemcpyHostToDevice, stream_) != cudaSuccess)
                return fail("decode input upload failed");
            if (auto result = step(i >= n - head_rows_); !result.ok()) return result;
            if (head_rows_ > 1 && cudaMemcpyAsync(s_.logits + (i + 1) * kVocab, s_.logits, kVocab * sizeof(float),
                                                  cudaMemcpyDeviceToDevice, stream_) != cudaSuccess)
                return fail("cannot retain window logits");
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
            if (last && r.logits && cudaMemcpyAsync(r.logits, s_.logits, kVocab * sizeof(float),
                                                    cudaMemcpyDeviceToHost, stream_) != cudaSuccess)
                return fail("cannot read the last logits");
        }
        if (core::window_sync::host_sync(stream_) != cudaSuccess) return fail("decode window failed");
        next_ += n;
        if (r.row_tokens) std::copy_n(picks, n, r.row_tokens + first);
        if (last && r.next_token) *r.next_token = picks[head_rows_ - 1];
    }
    return {};
}

model::Result Session::set_logit_bias(const float* bias) {
    std::string err;
    if (!draws_.set_bias(bias, stream_, err)) return fail(err);
    return {};
}

model::Result Session::copy_logits(int row, float* out) {
    if (!out || row < 0 || row >= head_rows_) return fail("no logits for that row");
    if (cudaMemcpy(out, head_rows().logits + row * kVocab, kVocab * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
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
    state = {};
    state.stream = stream_;
    state.regions.push_back({state_, recurrent_bytes()});
    return {};
}

model::Result Session::running_restored(int64_t pos, const uint8_t*) {
    if (pos < 0 || pos > context_) return fail("invalid recurrent checkpoint position");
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
        const size_t off = (size_t) i * context_;
        if (!save(k.k, kv_ + off * row, positions * row) ||
            (kv_scales_ && !save(k.k_scale, kv_scales_ + off, positions * sizeof(float))))
            return fail("cannot save MLA cache");
    }
    return {};
}

model::Result Session::restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (positions < 0 || positions > context_ || kv.size() != kMlaLayers) return fail("invalid MLA cache extent");
    const size_t row = row_bytes(kv_mode_);
    const size_t scales = kv_scales_ ? positions * sizeof(float) : 0;
    for (const auto& k : kv)
        if (k.format != cell_format() || k.page_size != 1 || k.heads != 1 || k.head_dim != kCache ||
            k.cells != positions || k.k.size() < positions * row || k.k_scale.size() < scales)
            return fail("incompatible MLA cache");
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return fail("session stream failed before restore");
    auto restore = [](const core::ConversationBuffer& b, void* dst, size_t bytes) {
        return b.visit(0, bytes, [&](const uint8_t* p, size_t n, size_t at) {
            return core::device_copy(static_cast<uint8_t*>(dst) + at, p, n, cudaMemcpyHostToDevice) == cudaSuccess;
        });
    };
    for (int i = 0; i < kMlaLayers; ++i) {
        const size_t off = (size_t) i * context_;
        if (!restore(kv[i].k, kv_ + off * row, positions * row) ||
            (kv_scales_ && !restore(kv[i].k_scale, kv_scales_ + off, scales)))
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
           " gpu_weight_bytes=" + std::to_string(m_.weight_bytes()) +
           " expert_bytes=" + std::to_string(kExpertBytes) + " host_weight_bytes=0 host_embedding_bytes=0 " +
           program::spill_words({0, kRouted, 0});
}

}  // namespace basalt::models::bailing_hybrid
