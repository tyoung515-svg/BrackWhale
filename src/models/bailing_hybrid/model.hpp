#pragma once

#include "models/bailing_hybrid/pack.hpp"
#include "basalt/core/device.hpp"

namespace basalt::models::bailing_hybrid {

class Model final : public model::LoadedModel {
public:
    explicit Model(bool capture) : capture_(capture) {}
    const model::ModelDesc& desc() const override { return pack_.desc; }
    int64_t context() const override { return context_; }
    const Weights& weights() const { return weights_; }
    static constexpr size_t kMlaSplitBytes = kMlaLayers * 2 * kInner * kRank * sizeof(uint16_t);
    uint64_t weight_bytes() const { return pack_.weight_bytes() + kMlaSplitBytes; }
    const uint16_t* kv_b(int index) const { return kv_b_[index]; }
    bool fp8() const { return fp8_; }
    bool capture() const { return capture_; }
    int device() const { return arena_->ordinal(); }

    model::Result plan(const model::LoadRequest&, core::LoadPlan&, std::vector<std::unique_ptr<model::ModelSession>>&) override;
    model::Result attach(const model::LoadRequest&, std::vector<std::unique_ptr<model::ModelSession>>&) override;

private:
    Pack pack_;
    Weights weights_;
    std::array<const uint16_t*, kMlaLayers> kv_b_{};   // interleaved [head][K then V][rank] for prefill
    std::unique_ptr<core::DeviceArena> arena_;
    int context_ = 0;
    bool fp8_ = false, capture_;
};

void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& out);

}  // namespace basalt::models::bailing_hybrid
