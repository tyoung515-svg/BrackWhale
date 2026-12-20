#pragma once

#include "models/bailing_hybrid/kernels/mla.hpp"
#include "models/bailing_hybrid/model.hpp"
#include "basalt/core/graph.hpp"
#include "basalt/core/head_draws.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/window_gemm.hpp"

#include <cublas_v2.h>
#include <initializer_list>
#include <string_view>

namespace basalt::models::bailing_hybrid {

class Session final : public model::ModelSession {
public:
    Session(const Model& m, int kv_mode) : m_(m), context_((int) m.context()), kv_mode_(kv_mode) {}
    ~Session() override;
    model::Result init();
    static size_t workspace_bytes(int context);
    static constexpr size_t recurrent_bytes() { return (kInner * kDim + 9 * kInner) * kKdaLayers * sizeof(float); }
    static constexpr int kv_mode(std::string_view kv) {
        if (kv.empty() || kv == "fp16") return kKvModeFp16;
        if (kv == "fp8") return kKvModeFp8;
        if (kv == "nvfp4") return kKvModeNvfp4;
        return -1;
    }
    static constexpr size_t row_bytes(int mode) {
        return mode == kKvModeNvfp4 ? kKvNvfp4RowBytes : mode == kKvModeFp8 ? kCache : 2 * kCache;
    }
    static constexpr size_t kv_per_token(int mode) {
        return kMlaLayers * (row_bytes(mode) + (mode == kKvModeFp8 ? sizeof(float) : 0));
    }

    model::Result decode_window(const model::DecodeRequest&) override;
    model::Result prefill_chunk(const model::PrefillRequest&) override;
    model::Result set_logit_bias(const float* bias) override;
    model::Result copy_logits(int row, float* out) override;
    model::Result resample_row(int row, const uint32_t* mask, const float* bias, int32_t& token) override;
    model::Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) override;
    model::Result set_low_memory(bool low, int64_t& slots) override;
    std::string info_words() const override;
    int max_verify_window() const override { return kWindow; }
    bool window_cold() const override { return cold_; }
    size_t running_bytes() const override { return recurrent_bytes(); }
    model::Result running_state(int64_t pos, bool save, core::RunningState& s) override;
    model::Result running_restored(int64_t pos, const uint8_t*) override;
    size_t cells_bytes(int64_t positions) const override { return positions * kv_per_token(kv_mode_); }
    model::Result save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) override;
    model::Result restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) override;
    std::vector<CardExperts> experts_by_card() const override { return {{m_.device(), kRouted, kExpertBytes}}; }
    std::vector<CardKv> kv_by_card() const override { return {{m_.device(), cache_->capacity()}}; }

private:
    static constexpr int kChunk = 2048, kKvChunk = 1024, kWindow = 16, kSplits = 96;
    struct Scratch {
        float *h, *xn, *out, *work;
        uint8_t* act;
        uint16_t* act_bf16() const { return reinterpret_cast<uint16_t*>(act); }
        kernels::wgemm::Workspace ws;
        float* scales;
        uint8_t* attention;
        uint16_t *c_kv_bf16, *k_rope_f16, *kv_expanded_bf16;
        float *router, *weights;
        int32_t *ids, *tok, *dst, *exp, *bounds, *tile, *block, *block_gate, *groups;
        unsigned long long* ptr;
        uint16_t *xh, *intermediate;
        uint8_t *a4x, *a4h;
        float *gsx, *gsh;
        float *logits, *lp;
        int32_t *pick, *tokens, *position;

        size_t layout(int context, core::DeviceArena* arena);
    } s_{};

    model::Result begin(const int32_t* tokens, int n, int64_t pos);
    model::Result step(bool head);
    void forward(int rows, int pos, bool prompt, bool head);
    void kda(const KdaWeights& w, int index, int rows, bool prompt);
    void mla(const MlaWeights& w, int index, int rows, int pos, bool prompt);
    void ffn(const Layer& w, int rows, bool prompt);
    void experts(const Layer& w, int rows, bool prompt);
    void prompt_pack(const float* input, int rows, int k);
    void prompt_project(const Fp8Matrix& w, float* out, int rows);
    void decode_product(kernels::wgemm::Format fmt, int k, std::initializer_list<kernels::wgemm::Matrix> matrices,
                        kernels::wgemm::Epilogue epi = kernels::wgemm::Epilogue::Store);
    core::HeadRows head_rows() const;
    int cell_format() const { return kv_mode_ == kKvModeNvfp4 ? 5 : kv_mode_ == kKvModeFp8 ? 1 : 3; }

    const Model& m_;
    const int context_, kv_mode_;
    int64_t next_ = 0;
    cudaStream_t stream_ = nullptr;
    cublasHandle_t blas_ = nullptr;
    std::unique_ptr<core::DeviceArena> cache_, work_;
    float *state_ = nullptr, *rings_ = nullptr, *kv_scales_ = nullptr;
    uint8_t* kv_ = nullptr;
    kernels::NativeExpertLayout layout_;
    // Every decode window runs one row at a time. Only its output requirements change the captured body.
    struct Step {
        bool warm = false;
        core::CapturedGraph graph;
    } steps_[2];
    bool cold_ = false;
    int32_t* stage_ = nullptr;
    core::HeadDraws draws_;
    kernels::SamplerParams sampling_;
    int head_rows_ = 0, history_len_ = 0;
    std::unique_ptr<core::DeviceArena> history_;
    std::vector<void*> draw_buffers_;
};

}  // namespace basalt::models::bailing_hybrid
