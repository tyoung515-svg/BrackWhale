#pragma once

#include "models/bailing_hybrid/pack.hpp"
#include "basalt/core/device.hpp"
#include "basalt/core/pooled_kv.hpp"
#include "basalt/model/batch_driver.hpp"
#include "basalt/model/memory_plan.hpp"

#include <utility>

namespace basalt::models::bailing_hybrid {

enum class DraftKind { None, Self, DFlash2 };

class Model final : public model::LoadedModel {
public:
    explicit Model(bool capture, std::string draft_vocab = {})
        : draft_vocab_file_(std::move(draft_vocab)), capture_(capture) {}
    const model::ModelDesc& desc() const override { return pack_.desc; }
    int64_t context() const override { return context_; }
    const Weights& weights() const { return weights_; }
    static constexpr size_t kMlaSplitBytes = kMlaLayers * 2 * kInner * kRank * sizeof(uint16_t);
    uint64_t weight_bytes() const;
    bool draft_on() const { return spec_window_ > 1; }
    DraftKind draft_kind() const { return draft_kind_; }
    int spec_window() const { return spec_window_; }
    const DraftWeights& draft_weights() const { return draft_weights_; }
    Df2Geometry df2_geometry() const { return pack_.df2.runtime(context_, spec_window_); }
    const Df2Weights& dflash2_weights() const { return dflash2_weights_; }
    const Fp8Matrix& draft_output() const { return output_draft_.rows ? output_draft_ : weights_.output; }
    const int32_t* draft_vocab_ids() const { return draft_vocab_ids_; }
    int draft_vocab_size() const { return output_draft_.rows ? output_draft_.rows : kVocab; }
    const DonorTable& donor_table() const { return donor_table_; }
    const uint16_t* kv_b(int index) const { return kv_b_[index]; }
    bool fp8() const { return fp8_; }
    bool capture() const { return capture_; }
    int slots() const { return slots_; }
    model::BatchShared& batch() { return batch_; }
    core::SharedKvPool& pool() { return pool_; }
    int device() const { return arena_->ordinal(); }

    model::Result plan(const model::LoadRequest&, core::LoadPlan&, std::vector<std::unique_ptr<model::ModelSession>>&) override;
    model::Result attach(const model::LoadRequest&, std::vector<std::unique_ptr<model::ModelSession>>&) override;

private:
    Pack pack_;
    Weights weights_;
    DraftWeights draft_weights_;
    Df2Weights dflash2_weights_;
    std::string draft_vocab_file_;
    std::vector<int32_t> draft_ids_host_;
    Fp8Matrix output_draft_;
    const int32_t* draft_vocab_ids_ = nullptr;
    DonorTable donor_table_;
    DraftKind draft_kind_ = DraftKind::None;
    int spec_window_ = 1;
    std::array<const uint16_t*, kMlaLayers> kv_b_{};   // interleaved [head][K then V][rank] for prefill
    std::unique_ptr<core::DeviceArena> arena_;
    int context_ = 0, slots_ = 1;
    core::SharedKvPool pool_;
    model::BatchShared batch_;
    bool fp8_ = false, capture_;
};

// Device-independent admission given the pool page size and the target arena size.
std::string plan_card(const Pack& pack, const model::LoadRequest& req, int context, int kv_mode, int draft_vocab,
                      uint64_t granule, size_t target_workspace, model::CardMemory& card);

void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& out, const std::string& draft_vocab);

}  // namespace basalt::models::bailing_hybrid
