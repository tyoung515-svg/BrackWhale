#pragma once

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/model/adapter.hpp"

#include <algorithm>

namespace basalt::models::bailing_hybrid {

inline constexpr char kArch[] = "bailing_hybrid";
inline constexpr int kLayers = 24, kPeriod = 4, kMlaLayers = kLayers / kPeriod, kKdaLayers = kLayers - kMlaLayers;
inline constexpr int kMaxSlots = 16;
inline constexpr int kHidden = 1536, kVocab = 157184, kContext = 131072;
inline constexpr int kEos = 156895, kPad = 156892;
inline constexpr int kHeads = 16, kDim = 128, kInner = kHeads * kDim;
inline constexpr int kQuery = 256, kRank = 512, kRope = 64, kCache = kRank + kRope;
inline constexpr int kDraftBlock = 8, kDraftCoreStart = 4, kDraftRank = 64, kDraftDonorK = 16;
inline constexpr int kSelfRows = 1 + kDraftBlock, kDecodeMax = 16;
inline constexpr int kDf2Layers = 5, kDf2HeadDim = 128, kDf2SelRank = 256;

struct Df2Geometry {
    int version, heads, kv_heads, ff, block, top_k, window, mask_id;
    float theta;
    int taps, tap_layers[5];
    int q_width() const { return heads * kDf2HeadDim; }
    int kv_width() const { return kv_heads * kDf2HeadDim; }
    int tap_width() const { return taps * kHidden; }
    int drafts() const { return block - 1; }
    bool ubtree() const { return version == 2; }
    // GQA counts the anchor. UBTree counts only committed rows, Lite already includes the anchor.
    int attention_window() const { return window + int(ubtree()); }
    // A rejected tail and the new bidirectional block must never alias a live prefix cell.
    int capacity() const { return (window + kDecodeMax + 31) & ~31; }
    Df2Geometry runtime(int context, int spec) const {
        auto g = *this;
        if (ubtree()) {
            g.window = std::min(window, context);
            if (spec <= 8) g.block = 8;
        }
        return g;
    }
};
inline constexpr Df2Geometry kLite{1, 12, 4, 3072, 8, 16, 2048, -1, 10000.f, 4, {3, 9, 15, 23}};
inline constexpr Df2Geometry kUbTree{2, 16, 16, 4608, 16, 64, kContext, kPad, 6000000.f, 5, {4, 8, 12, 16, 22}};
inline constexpr int kDense = 4608, kFF = 512, kExperts = 128, kTop = 8;
inline constexpr int kGroups = 8, kTopGroups = 4, kRouted = (kLayers - 1) * kExperts;
inline constexpr float kRouteScale = 2.5f, kTheta = 6000000.f, kEps = 1e-6f;
inline constexpr int kF32 = 0, kBf16 = 30, kNvfp4 = 40, kFp8 = 47;
inline constexpr size_t kBlob = 3 * kHidden * kFF / 64 * 36 + 16;
inline constexpr size_t kExpertBytes = kRouted * kBlob;
inline constexpr bool is_mla(int layer) { return (layer + 1) % kPeriod == 0; }

// Both the CLI's GGUF view and a direct start from meta.gguf_kv use the same checks.
template<class KV>
std::string validate_meta(const KV& kv) {
    const auto* arch = kv.get("general.architecture");
    if (!arch || arch->s != kArch) return "expected general.architecture=bailing_hybrid";
    constexpr std::pair<const char*, double> shape[] = {
        {"block_count", kLayers}, {"embedding_length", kHidden}, {"vocab_size", kVocab},
        {"context_length", kContext}, {"attention.head_count", kHeads}, {"attention.head_count_kv", kHeads},
        {"feed_forward_length", kDense}, {"expert_feed_forward_length", kFF}, {"expert_count", kExperts},
        {"expert_used_count", kTop}, {"expert_shared_count", 1}, {"rope.freq_base", kTheta},
        {"attention.layer_norm_rms_epsilon", kEps}};
    for (const auto& [suffix, expected] : shape) {
        const std::string key = std::string(kArch) + "." + suffix;
        const auto* v = kv.get(key);
        if (!v || (float) v->num() != (float) expected) return "missing or unsupported " + key;
    }
    const auto* pre = kv.get("tokenizer.ggml.pre");
    const auto* eos = kv.get("tokenizer.ggml.eos_token_id");
    const auto* pad = kv.get("tokenizer.ggml.padding_token_id");
    if (!pre || pre->s != kArch || !eos || eos->num() != kEos || !pad || pad->num() != kPad)
        return "expected the Ling-3.0-tiny tokenizer";
    return {};
}

template<class KV>
model::ModelDesc describe_meta(const KV& kv) {
    auto get = [&](const char* key) -> int64_t {
        const auto* v = kv.get(std::string(kArch) + "." + key);
        return v ? (int64_t) v->num() : 0;
    };
    model::ModelDesc d;
    d.arch = kArch;
    d.n_layers = get("block_count");
    d.n_embd = get("embedding_length");
    d.n_vocab = get("vocab_size");
    d.context_length = get("context_length");
    d.n_expert = get("expert_count");
    d.n_expert_used = get("expert_used_count");
    d.n_expert_shared = get("expert_shared_count");
    d.n_ff_exp = get("expert_feed_forward_length");
    d.expert_gate_up_type.assign(kLayers, kNvfp4);
    d.expert_gate_up_type[0] = -1;
    d.expert_down_type = d.expert_gate_up_type;
    return d;
}

}  // namespace basalt::models::bailing_hybrid
