#include "models/bailing_hybrid/session.hpp"

#include <algorithm>
#include <exception>

namespace basalt::models::bailing_hybrid {

model::Result Session::kv_back(int64_t positions) {
    if (pooled_.empty()) return {};
    bool refused = false;
    std::string err;
    if (pooled_.back(std::min<int64_t>(positions, context_), m_.pool(), stream_, refused, err)) return {};
    return {refused ? model::Status::Refused : model::Status::Error, "bailing_hybrid: " + err};
}

void Session::kv_trim(int64_t positions) {
    if (pooled_.empty()) return;
    pooled_.trim(positions, m_.pool());
    if (positions <= 0) {
        next_ = 0;
        head_rows_ = 0;
        window_T_ = 0;
    }
}

std::string Session::kv_pool_line() const {
    if (pooled_.empty()) return {};
    const auto& pool = m_.pool().pool;
    return "KV pool " + std::to_string(pool.free() >> 20) + " of " + std::to_string(pool.budget() >> 20) +
           " MiB free, this slot backs " + std::to_string(pooled_.backed()) + " positions";
}

bool Session::batch_reserve(const model::DecodeRequest& r, std::string& err) {
    if (r.n_tokens != 1) {
        err = "expected one token per slot";
        return false;
    }
    if (auto result = prepare_decode(r); !result.ok()) {
        err = result.message;
        return false;
    }
    if (history_len_ && cudaMemcpyAsync(history_->base(), r.history, history_len_ * sizeof(int32_t),
                                        cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
        err = "cannot upload slot history";
        return false;
    }
    return true;
}

bool Session::batch_stage(const model::BatchView& v, model::GraphLru<core::CapturedGraph>::Key&, std::string& err) {
    for (int i = 0; i < v.n; ++i) {
        stage_[i] = v.w.tokens[i];
        const auto& slot = *static_cast<Session*>(v.ss[i]);
        slot_stage_->rows[i] = slot.slot_;
        slot_stage_->rows[i].pos = v.w.positions[i];
        slot_stage_->seeds[i] = slot.sampling_.seed;
        slot_stage_->counters[i] = slot.sampling_.counter;
    }
    if (cudaMemcpyAsync(s_.tokens, stage_, v.n * sizeof(int32_t), cudaMemcpyHostToDevice, v.stream) != cudaSuccess ||
        cudaMemcpyAsync(s_.batch, slot_stage_, sizeof(BatchInput), cudaMemcpyHostToDevice, v.stream) != cudaSuccess) {
        err = "cannot upload batch inputs";
        return false;
    }
    return true;
}

bool Session::batch_forward(const model::BatchView& v, std::string& err) {
    try {
        cold_ = true;
        forward(v.n, 0, false, true, true);
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    return true;
}

void Session::batch_take(const model::BatchView& v, int i) {
    window_pos_ = (int) v.reqs[i].pos;
    window_T_ = 1;
    next_ = window_pos_ + 1;
    head_offset_ = 0;
    head_rows_ = v.head[i];
}

// The graph ends at the shared head. Each slot keeps its own logits after
// the batch, and draws row zero at its own counter, regardless of row order.
bool Session::batch_logits(const model::BatchView& v, int i, std::string& err) {
    const auto& r = v.reqs[i];
    if (cudaMemcpyAsync(s_.logits, s_.batch_logits + i * kVocab, kVocab * sizeof(float),
                        cudaMemcpyDeviceToDevice, v.stream) != cudaSuccess ||
        (r.logits && cudaMemcpyAsync(r.logits, s_.logits, kVocab * sizeof(float),
                                     cudaMemcpyDeviceToHost, v.stream) != cudaSuccess)) {
        err = "cannot retain slot logits";
        return false;
    }
    return true;
}

const int32_t* Session::batch_draw(const model::BatchView& v, int i, std::string& err) {
    if (!batch_logits(v, i, err)) return nullptr;
    const auto& r = v.reqs[i];
    int32_t* pick = stage_ + 2 * kWindow;
    if (r.row_tokens || r.next_token) {
        const auto h = head_rows();
        kernels::sample_tokens(h.logits, 1, kVocab, h.history, history_len_, sampling_, s_.pick, v.stream);
        if (cudaMemcpyAsync(pick, s_.pick, sizeof(int32_t), cudaMemcpyDeviceToHost, v.stream) != cudaSuccess) {
            err = "cannot read slot draw";
            return nullptr;
        }
    }
    return pick;
}

// The wide sampler accepts one seed and absolute counter per row. Mixed
// settings, masks and histories use each session's ordinary single draw.
bool Session::batch_draw_together(const model::BatchView& v) {
    const bool greedy = sampling_.greedy || sampling_.temperature <= 0;
    for (int i = 0; i < v.n; ++i) {
        const auto& slot = *static_cast<Session*>(v.ss[i]);
        const auto& p = slot.sampling_;
        if (!v.head[i] || slot.history_len_) return false;
        if (greedy) {
            if ((!p.greedy && p.temperature > 0) || p.allow_mask || p.logit_bias) return false;
        } else if (!kernels::sampler_rows_batchable(p) || !kernels::sampler_rows_share(sampling_, p) ||
                   kernels::sampler_list_len(p.top_k, kVocab) <= kernels::kSamplerNarrowMax) return false;
    }
    return true;
}

bool Session::batch_draw_all(const model::BatchView& v, const int32_t** picks, std::string& err) {
    auto params = sampling_;
    if (!params.greedy && params.temperature > 0) {
        params.row_seeds = s_.batch->seeds;
        params.row_counters = s_.batch->counters;
    }
    kernels::sample_tokens(s_.batch_logits, v.n, kVocab, nullptr, 0, params, s_.pick, v.stream);
    auto* host = stage_ + 2 * kWindow;
    for (int i = 0; i < v.n; ++i) {
        if (!static_cast<Session*>(v.ss[i])->batch_logits(v, i, err)) return false;
        picks[i] = host + i;
    }
    if (cudaMemcpyAsync(host, s_.pick, v.n * sizeof(int32_t), cudaMemcpyDeviceToHost, v.stream) != cudaSuccess) {
        err = "cannot read batch draws";
        return false;
    }
    return true;
}

}  // namespace basalt::models::bailing_hybrid
