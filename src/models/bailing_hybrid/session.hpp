#pragma once

#include "models/bailing_hybrid/kernels/kda.hpp"
#include "models/bailing_hybrid/kernels/mla.hpp"
#include "models/bailing_hybrid/model.hpp"
#include "basalt/core/graph.hpp"
#include "basalt/core/head_draws.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/window_gemm.hpp"

#include <cublas_v2.h>
#include <initializer_list>
#include <string_view>
#include <unordered_map>

namespace basalt::models::bailing_hybrid {

class Session final : public model::BatchSession {
public:
    Session(Model& m, int kv_mode, const std::string& dump = {})
        : m_(m), context_((int) m.context()), kv_mode_(kv_mode), draft_on_(m.draft_on()),
          dflash2_on_(m.draft_kind() == DraftKind::DFlash2), spec_window_(m.spec_window()), g_(m.df2_geometry()),
          df2_dump_(dflash2_on_ && g_.ubtree() ? dump : "") {}
    ~Session() override;
    model::Result init(const Session* first, int slot);
    static size_t target_workspace_bytes(int context, DraftKind kind, const Df2Geometry& g, int slots);
    // Includes the draft ring. selector_vocab is zero without a selector.
    static size_t draft_workspace_bytes(DraftKind kind, const Df2Geometry& g, int selector_vocab);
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

    int batch_rows() const override { return m_.slots() > 1 ? m_.slots() : 0; }
    bool slot_logit_bias() const override { return true; }
    model::Result kv_back(int64_t positions) override;
    void kv_trim(int64_t positions) override;
    std::string kv_pool_line() const override;
    model::Result decode_window(const model::DecodeRequest&) override;
    model::Result decode_kept(ModelSession* const* sessions, const int* kept, int n) override;
    model::Result set_history(const int32_t* tokens, int64_t n) override;
    void set_draft_launch_hook(const std::function<void()>* hook) override { draft_launch_hook_ = hook; }
    model::Result draft_begin(int32_t anchor, int64_t pos, int n) override;
    model::Result draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed&) override;
    model::Result prefill_chunk(const model::PrefillRequest&) override;
    model::Result set_logit_bias(const float* bias) override;
    model::Result copy_logits(int row, float* out) override;
    model::Result resample_row(int row, const uint32_t* mask, const float* bias, int32_t& token) override;
    model::Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) override;
    model::Result set_low_memory(bool low, int64_t& slots) override;
    std::string info_words() const override;
    int max_window() const override { return draft_on_ ? spec_window_ : 1; }
    bool copy_drafts() const override { return draft_on_; }
    bool preserve_draft_tree() const override { return tree_on_; }
    int max_verify_window() const override { return kWindow; }
    bool window_cold() const override { return cold_; }
    size_t running_bytes() const override { return recurrent_bytes(); }
    model::Result running_state(int64_t pos, bool save, core::RunningState& s) override;
    model::Result running_restored(int64_t pos, const uint8_t*) override;
    size_t cells_bytes(int64_t positions) const override { return positions * kv_per_token(kv_mode_); }
    model::Result save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) override;
    model::Result restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) override;
    std::vector<CardExperts> experts_by_card() const override { return {{m_.device(), kRouted, kExpertBytes}}; }
    std::vector<CardKv> kv_by_card() const override { return {{m_.device(), cache_ ? cache_->capacity() : pooled_.backing()}}; }

private:
    const char* batch_name() const override { return kArch; }
    int64_t batch_context() const override { return context_; }
    model::BatchShared& batch_shared() override { return m_.batch(); }
    cudaStream_t batch_stream() const override { return stream_; }
    bool batch_captured() const override { return m_.capture(); }
    bool batch_key_per_seg() const override { return false; }
    bool batch_key_sessions() const override { return false; }
    bool batch_reserve(const model::DecodeRequest&, std::string&) override;
    bool batch_stage(const model::BatchView&, model::GraphLru<core::CapturedGraph>::Key&, std::string&) override;
    bool batch_forward(const model::BatchView&, std::string&) override;
    void batch_take(const model::BatchView&, int) override;
    const int32_t* batch_draw(const model::BatchView&, int, std::string&) override;
    bool batch_draw_together(const model::BatchView&) override;
    bool batch_draw_all(const model::BatchView&, const int32_t**, std::string&) override;
    bool batch_logits(const model::BatchView&, int, std::string&);
    model::Result prepare_decode(const model::DecodeRequest&);

    static constexpr int kChunk = 2048, kKvChunk = 1024, kWindow = 16, kSplits = 96;
    struct BatchInput {
        SlotRow rows[kMaxSlots];
        uint64_t seeds[kMaxSlots], counters[kMaxSlots];
    };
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
        float *logits, *lp, *batch_logits;
        BatchInput* batch;
        int32_t *pick, *tokens, *position;

        size_t layout(int context, DraftKind kind, const Df2Geometry& g, int slots, core::DeviceArena* arena);
    } s_{};

    struct DraftControl {
        int32_t anchor, pos;
        int32_t ids[kDraftBlock][kDraftDonorK];
        float probs[kDraftBlock][kDraftDonorK];
        int32_t hit[kDraftBlock], hint[kDraftBlock];
    };
    struct DraftOutput {
        int32_t ids[kDecodeMax - 1];
        float conf[kDecodeMax - 1];
    };
    struct Df2Control {
        int32_t anchor, pos;
        int32_t pos3[kDecodeMax * 3];
    };
    struct Df2Scratch {
        size_t ring_values;
        struct Ring {
            uint16_t *k, *v;
        };
        Ring ring[kDf2Layers];
        uint16_t *kv, *taps_bf16;
        int32_t* commit_pos3;
        float *ctx, *kb, *vb;  // reuse target scratch once all taps are captured
        float *x, *q, *qo, *gate, *up, *att_scr, *argmax_work;
        float *sel_h, *lp, *lp_scr, *sel_pairs;
        int32_t* dummy_picks;
        Df2Control* ctrl;
        DraftOutput* result;
    } df2_{};
    struct DraftScratch {
        float* state_snap;
        KdaReplay* kda_replay;
        float *h, *xn, *out, *work, *init_work, *lora_tmp;
        DraftControl* ctrl;
        DraftOutput* result;
        float* route_weights;
        float* logits;  // disjoint from all target rows, including retained scoring windows
        float* tree_kda_states;
        uint32_t* tree_save_mask;
        basalt::kernels::DraftTree* d_tree;
        basalt::kernels::TreeVerifyOut* d_tree_out;
        size_t layout(core::DeviceArena* arena, Df2Scratch* df2, const Df2Geometry& g, int selector_vocab);
    } d_{};

    // Layer kernels share the packed activation and expert plan on the session stream.
    // Draft passes read the committed KDA state without advancing it.
    struct Pass {
        float *h, *xn, *out, *work;
        const int32_t* position;
        bool prompt, drafting;
        const DraftLayer* lora = nullptr;
        const SlotRow* slots = nullptr;
        bool tree = false;
    };
    struct Step {
        bool warm = false;
        core::CapturedGraph graph;
    };
    model::Result begin(const int32_t* tokens, int n, int64_t pos);
    model::Result launch(Step& step, const std::function<void()>& body);
    void forward(int rows, int pos, bool prompt, bool head, bool batch = false, bool tree = false);
    void layers(Pass p, int first, int end, int rows, int pos, const DraftWeights* draft = nullptr);
    void kda(const Pass& p, const KdaWeights& w, int index, int rows);
    void mla(const Pass& p, const MlaWeights& w, int index, int rows, int pos);
    void ffn(const Pass& p, const Layer& w, int rows, int skip);
    void experts(const Pass& p, const Layer& w, int rows, int skip);
    void head(const Fp8Matrix& output, const float* h, int rows, float* logits);
    void draft_step();
    void draft_result(int rows, DraftOutput* result, float* work);
    void copy_draft_result(const DraftOutput* result);
    model::Result df2_reset(int pos);
    void df2_commit_prompt(int rows, int pos);
    void df2_commit_decode(int rows);
    void df2_draft_step();
    void lora(const LoraPair& pair, const float* x, float* y, int in, int out);
    void prompt_pack(const float* input, int rows, int k);
    void prompt_project(const Fp8Matrix& w, float* out, int rows);
    void decode_product(kernels::wgemm::Format fmt, int k, std::initializer_list<kernels::wgemm::Matrix> matrices,
                        int rows, kernels::wgemm::Epilogue epi = kernels::wgemm::Epilogue::Store);
    int verify_width() const {
        if (!draft_on_) return 1;
        return dflash2_on_ && g_.ubtree() ? kDecodeMax : kSelfRows;
    }
    int graph_logits_offset() const { return kWindow + 1 - verify_width(); }
    core::HeadRows head_rows() const;
    int cell_format() const { return kv_mode_ == kKvModeNvfp4 ? 5 : kv_mode_ == kKvModeFp8 ? 1 : 3; }

    Model& m_;
    const int context_, kv_mode_;
    const bool draft_on_, dflash2_on_;
    const int spec_window_;
    const Df2Geometry g_;
    std::string df2_dump_;   // first UBTree block only, before capture
    int64_t next_ = 0;
    cudaStream_t stream_ = nullptr;
    cublasHandle_t blas_ = nullptr;
    std::unique_ptr<core::DeviceArena> cache_, draft_arena_;
    std::shared_ptr<core::DeviceArena> work_;
    core::PooledKv pooled_;
    SlotRow slot_{};
    BatchInput* slot_stage_ = nullptr;
    kernels::NativeExpertLayout layout_;
    Step steps_[kDecodeMax + 1], tree_steps_[kDecodeMax + 1], df2_commit_steps_[kDecodeMax + 1], draft_graph_;
    bool cold_ = false;
    int32_t* stage_ = nullptr;
    core::HeadDraws draws_;
    kernels::SamplerParams sampling_;
    int head_rows_ = 0, head_offset_ = 0, history_len_ = 0;
    std::unique_ptr<core::DeviceArena> history_;
    std::vector<void*> draw_buffers_;

    const std::function<void()>* draft_launch_hook_ = nullptr;
    DraftControl* draft_ctrl_host_ = nullptr;
    Df2Control* df2_ctrl_host_ = nullptr;
    int df2_min_pos_ = 0, df2_graph_min_pos_ = 0;
    DraftOutput* draft_output_host_ = nullptr;
    basalt::kernels::DraftTree* h_dtree_ = nullptr;
    basalt::kernels::TreeVerifyOut* h_tree_out_ = nullptr;
    bool tree_on_ = false, has_tree_ = false;
    bool draft_pending_ = false, window_valid_ = false, window_is_tree_ = false;
    int window_pos_ = 0, window_T_ = 0, last_tree_T_ = 0, committed_len_ = 0;
    int output_row_[kWindow]{};
    basalt::kernels::TreePath last_tree_path_{};
    std::vector<int32_t> token_hist_;
    using Ngram = std::array<int32_t, 4>;
    struct NgramHash {
        size_t operator()(const Ngram& key) const {
            size_t hash = 0;
            for (int id : key) hash = hash * (kVocab + 1) + (id + 1);
            return hash;
        }
    };
    std::unordered_map<Ngram, int, NgramHash> last_ngram_;
    void commit_history(int len);
    void lookup_hints(DraftControl& ctrl) const;
    model::Result settle(int keep);
};

}  // namespace basalt::models::bailing_hybrid
