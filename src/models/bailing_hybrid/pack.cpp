#include "models/bailing_hybrid/pack.hpp"

#include <algorithm>
#include <sstream>

namespace basalt::models::bailing_hybrid {
namespace {

using core::Json;

bool equals(const Json* j, uint64_t n) { return j && j->type == Json::Type::Int && !j->neg && j->u64() == n; }

bool check_experts(const core::ModelFile& file, std::string& err) {
    const auto* experts = file.find("experts");
    const auto* layout = file.find("experts.layout");
    if (!experts || experts->bytes != kExpertBytes || !layout || layout->bytes > 65536) {
        err = "missing or invalid experts or experts.layout";
        return false;
    }
    std::vector<uint8_t> raw;
    if (!file.read("experts.layout", raw, err)) return false;
    std::istringstream lines(std::string(raw.begin(), raw.end()));
    std::string line;
    int layer = 1;
    while (std::getline(lines, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream row(line);
        int il, gu, down;
        uint64_t off, bytes;
        std::string extra;
        if (!(row >> il >> gu >> down >> off >> bytes) || row >> extra || il != layer || il >= kLayers ||
            gu != kNvfp4 || down != kNvfp4 || bytes != kBlob || off != (layer - 1) * kExperts * kBlob) {
            err = "invalid NVFP4 layout at layer " + std::to_string(layer);
            return false;
        }
        ++layer;
    }
    if (layer == kLayers) return true;
    err = "incomplete experts.layout";
    return false;
}

}  // namespace

bool Pack::open(const std::string& path, std::string& err) {
    if (!file.open(path, err) || !file.load_meta(err)) return false;
    const auto& meta = file.meta();
    const auto* kv = meta.get("gguf_kv");
    const auto* geo = meta.get("geometry");
    const auto* gguf = file.find("gguf");
    if (!meta.get("format") || meta.get("format")->s != "basalt" || !equals(meta.get("version"), 2) ||
        !meta.get("arch") || meta.get("arch")->s != kArch || !kv || !geo || !gguf ||
        !meta.get("tensors") || !meta.get("tensors")->is_object()) {
        err = "expected a bailing_hybrid v2 pack with a gguf section and tensor index";
        return false;
    }
    err = validate_meta(*kv);
    if (!err.empty()) return false;
    desc = describe_meta(*kv);
    constexpr std::pair<const char*, double> geometry[] = {
        {"q_lora_rank", kQuery}, {"kv_lora_rank", kRank}, {"qk_nope_head_dim", kDim}, {"qk_rope_head_dim", kRope},
        {"v_head_dim", kDim}, {"head_dim", kDim}, {"layer_group_size", kPeriod}, {"first_k_dense_replace", 1},
        {"n_group", kGroups}, {"topk_group", kTopGroups}, {"routed_scaling_factor", kRouteScale}, {"kda_lower_bound", -5},
        {"eos_token_id", kEos}, {"pad_token_id", kPad}};
    for (auto [key, value] : geometry) {
        if (!geo->get(key) || geo->get(key)->num() != value) {
            err = std::string("missing or unsupported geometry.") + key;
            return false;
        }
    }
    if (!check_experts(file, err)) return false;
    dense_bytes = gguf->bytes;
    Weights check;
    return bind(check, nullptr, err);
}

// Validate before allocating, then bind the same shapes to the bulk load's addresses.
// Shape dimensions in the pack are innermost first.
bool Pack::bind(Weights& w, uint8_t* dense, std::string& err) {
    const Json& tensors = *file.meta().get("tensors");
    scale_count = 0;
    std::vector<std::pair<uint64_t, uint64_t>> ranges;
    auto tensor = [&](const std::string& name, int type, int cols, int rows = 0) -> uint8_t* {
        if (!err.empty()) return nullptr;
        const Json* t = tensors.get(name);
        const Json* shape = t ? t->get("shape") : nullptr;
        const Json* off = t ? t->get("offset") : nullptr;
        const uint64_t bytes = (uint64_t) cols * std::max(rows, 1) * (type == kF32 ? 4 : type == kBf16 ? 2 : 1);
        const char* dtype = type == kF32 ? "f32" : type == kBf16 ? "bf16" : "fp8_e4m3";
        if (!t || !t->get("type") || t->get("type")->s != dtype ||
            !equals(t->get("type_id"), type) || !equals(t->get("bytes"), bytes) ||
            (t->get("section") && t->get("section")->s != "gguf") ||
            !shape || !shape->is_array() || shape->items.size() != (rows ? 2u : 1u) ||
            !equals(&shape->items[0], cols) || (rows && !equals(&shape->items[1], rows)) ||
            !off || off->type != Json::Type::Int || off->neg || off->u64() % 16 || bytes > dense_bytes ||
            off->u64() > dense_bytes - bytes) {
            err = "missing or malformed tensor " + name;
            return nullptr;
        }
        ranges.emplace_back(off->u64(), off->u64() + bytes);
        return dense ? dense + off->u64() : nullptr;
    };
    auto f32 = [&](const std::string& name, int cols, int rows = 0) {
        return reinterpret_cast<float*>(tensor(name, kF32, cols, rows));
    };
    auto bf16 = [&](const std::string& name, int rows, int k) {
        return reinterpret_cast<uint16_t*>(tensor(name, kBf16, k, rows));
    };
    auto fp8 = [&](const std::string& name, int rows, int k) {
        auto* scales = dense ? reinterpret_cast<uint16_t*>(dense + dense_bytes) + scale_count : nullptr;
        scale_count += rows;
        return Fp8Matrix{tensor(name, kFp8, k, rows), f32(name + ".scale", rows), scales, rows, k};
    };
    w.embedding = bf16("token_embd", kVocab, kHidden);
    w.output_norm = f32("output_norm", kHidden);
    w.output = fp8("output", kVocab, kHidden);
    for (int i = 0; i < kLayers; ++i) {
        auto& l = w.layers[i];
        const std::string b = "blk." + std::to_string(i) + ".";
        l.attn_norm = f32(b + "attn_norm", kHidden);
        l.ffn_norm = f32(b + "ffn_norm", kHidden);
        if (is_mla(i)) {
            auto& a = l.mla;
            a.q_a = bf16(b + "mla_q_a", kQuery, kHidden);
            a.q_b = bf16(b + "mla_q_b", kHeads * (kDim + kRope), kQuery);
            a.kv_a = bf16(b + "mla_kv_a", kCache, kHidden);
            a.uk = bf16(b + "mla_kv_b", 2 * kInner, kRank);
            a.uv = a.uk ? a.uk + kInner * kRank : nullptr;
            a.gate = bf16(b + "mla_g", kHeads, kHidden);
            a.o = bf16(b + "mla_o", kHidden, kInner);
            a.q_norm = f32(b + "mla_q_norm", kQuery);
            a.kv_norm = f32(b + "mla_kv_norm", kRank);
        } else {
            auto& a = l.kda;
            a.q = fp8(b + "kda_q", kInner, kHidden);
            a.k = fp8(b + "kda_k", kInner, kHidden);
            a.v = fp8(b + "kda_v", kInner, kHidden);
            a.f = fp8(b + "kda_f", kInner, kHidden);
            a.g = fp8(b + "kda_g", kInner, kHidden);
            a.o = fp8(b + "kda_o", kHidden, kInner);
            a.b = bf16(b + "kda_b", kHeads, kHidden);
            a.q_conv = f32(b + "kda_q_conv", 4, kInner);
            a.k_conv = f32(b + "kda_k_conv", 4, kInner);
            a.v_conv = f32(b + "kda_v_conv", 4, kInner);
            a.a_neg = f32(b + "kda_a_neg", kHeads);
            a.dt_bias = f32(b + "kda_dt_bias", kInner);
            a.o_norm = f32(b + "kda_o_norm", kDim);
        }
        const int width = i ? kFF : kDense;
        const std::string suffix = i ? "_shexp" : "";
        l.gate = fp8(b + "ffn_gate" + suffix, width, kHidden);
        l.up = fp8(b + "ffn_up" + suffix, width, kHidden);
        l.down = fp8(b + "ffn_down" + suffix, kHidden, width);
        if (i) {
            l.router = f32(b + "ffn_gate_inp", kHidden, kExperts);
            l.bias = f32(b + "ffn_gate_bias", kExperts);
        }
    }
    if (!err.empty()) return false;
    std::sort(ranges.begin(), ranges.end());
    for (size_t i = 1; i < ranges.size(); ++i)
        if (ranges[i].first < ranges[i - 1].second) {
            err = "overlapping gguf tensors";
            return false;
        }
    if (dense_bytes % 16 || ranges.size() != tensors.members.size()) {
        err = "unaligned gguf section or unexpected tensors";
        return false;
    }
    return true;
}

}  // namespace basalt::models::bailing_hybrid
