#include "models/bailing_hybrid/pack.hpp"

#include "basalt/artifact/dequant.hpp"

#include <algorithm>
#include <cstring>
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

bool check_dflash2(const Json& geo, const Df2Geometry& g, bool& has_selector, std::string& err) {
    const std::pair<const char*, int> fields[] = {
        {"version", g.version}, {"layers", kDf2Layers}, {"n_head", g.heads}, {"n_kv", g.kv_heads},
        {"head_dim", kDf2HeadDim}, {"ff", g.ff}, {"block_size", g.block},
        {"window", g.window}};
    for (const auto& [key, value] : fields) {
        if (!equals(geo.get(key), value)) {
            err = std::string("missing or unsupported dflash2.") + key;
            return false;
        }
    }
    const auto* mask = geo.get("mask_token_id");
    const auto* ring = geo.get("ring_cap");
    if (g.ubtree() ? !equals(mask, g.mask_id) || ring : !equals(ring, g.capacity()) || mask) {
        err = "invalid dflash2 mask or ring geometry";
        return false;
    }
    const auto* rank = geo.get("selector_rank");
    const auto* top_k = geo.get("selector_top_k");
    has_selector = g.ubtree() || rank || top_k;
    if (has_selector && (!equals(rank, kDf2SelRank) || !equals(top_k, g.top_k))) {
        err = "missing or unsupported dflash2.selector_rank or dflash2.selector_top_k";
        return false;
    }
    const auto* theta = geo.get("rope_theta");
    const auto* eps = geo.get("rms_norm_eps");
    if (!theta || !theta->is_number() || theta->num() != g.theta ||
        !eps || !eps->is_number() || eps->num() != 1e-6) {
        err = "missing or unsupported dflash2.rope_theta or dflash2.rms_norm_eps";
        return false;
    }
    const auto* taps = geo.get("tap_layers");
    for (int i = 0; i < g.taps; ++i) {
        if (!taps || !taps->is_array() || taps->items.size() != (size_t) g.taps || !equals(&taps->items[i], g.tap_layers[i])) {
            err = "missing or unsupported dflash2.tap_layers";
            return false;
        }
    }
    return true;
}

// The weight sections share the same innermost-first shape and offset convention.
struct TensorIndex {
    const Json& tensors;
    std::string section;
    uint64_t section_bytes;
    uint8_t* base;
    std::string& err;
    std::vector<std::pair<uint64_t, uint64_t>> ranges;
    uint8_t* operator()(const std::string& name, int type, int cols, int rows = 0) {
        if (!err.empty()) return nullptr;
        const Json* t = tensors.get(name);
        const Json* shape = t ? t->get("shape") : nullptr;
        const Json* off = t ? t->get("offset") : nullptr;
        const uint64_t bytes = (uint64_t) cols * std::max(rows, 1) * (type == kF32 ? 4 : type == kBf16 ? 2 : 1);
        const char* dtype = type == kF32 ? "f32" : type == kBf16 ? "bf16" : "fp8_e4m3";
        if (!t || !t->get("type") || t->get("type")->s != dtype ||
            !equals(t->get("type_id"), type) || !equals(t->get("bytes"), bytes) ||
            (t->get("section") ? t->get("section")->s != section : section != "gguf") ||
            !shape || !shape->is_array() || shape->items.size() != (rows ? 2u : 1u) ||
            !equals(&shape->items[0], cols) || (rows && !equals(&shape->items[1], rows)) ||
            !off || off->type != Json::Type::Int || off->neg || off->u64() % 16 || bytes > section_bytes ||
            off->u64() > section_bytes - bytes) {
            err = "missing or malformed tensor " + name;
            return nullptr;
        }
        ranges.emplace_back(off->u64(), off->u64() + bytes);
        return base ? base + off->u64() : nullptr;
    }

    Fp8Matrix fp8(const std::string& name, int rows, int k, uint64_t& scale_count) {
        auto* scales = base ? reinterpret_cast<uint16_t*>(base + section_bytes) + scale_count : nullptr;
        scale_count += rows;
        return {(*this)(name, kFp8, k, rows), reinterpret_cast<const float*>((*this)(name + ".scale", kF32, rows)),
                scales, rows, k};
    }

    bool finish() {
        if (!err.empty()) return false;
        std::sort(ranges.begin(), ranges.end());
        for (size_t i = 1; i < ranges.size(); ++i)
            if (ranges[i].first < ranges[i - 1].second) {
                err = "overlapping " + section + " tensors";
                return false;
            }
        if (section_bytes % 16 || ranges.size() != tensors.members.size()) {
            err = "unaligned " + section + " section or unexpected tensors";
            return false;
        }
        return true;
    }
};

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
    if (!bind(check, nullptr, err)) return false;
    const auto* draft = meta.get("draft");
    has_draft = draft && file.find("draft/weights");
    // UBTree keeps the target metadata byte-identical, with a separate sidecar index.
    const auto* extra = file.find("dflash2/meta");
    if (extra) {
        if (extra->bytes > 65536 || meta.get("dflash2") || meta.get("dflash2_tensors") || draft) {
            err = "oversized or conflicting dflash2 metadata";
            return false;
        }
        std::vector<uint8_t> raw;
        if (!file.read(extra->name, raw, err) ||
            !core::parse_json(reinterpret_cast<const char*>(raw.data()), raw.size(), sidecar, err)) return false;
    }
    df2 = extra ? kUbTree : kLite;
    df2_default_block = df2.block;
    const auto& info = extra ? sidecar : meta;
    const auto* geometry_df2 = info.get("dflash2");
    const auto* index = info.get("dflash2_tensors");
    const auto* section = file.find("dflash2/weights");
    has_dflash2 = geometry_df2 && index && section;
    dflash2_has_selector = false;
    if (extra || geometry_df2 || index || section) {
        if (!has_dflash2 || !geometry_df2->is_object() || !index->is_object()) {
            err = "missing or malformed dflash2 geometry, tensor index or weights section";
            return false;
        }
        if (df2.ubtree()) {
            const auto* window = geometry_df2->get("window");
            if (equals(window, 2048) || equals(window, 4096)) df2.window = (int) window->u64();
            // The selector always stores the full set of depth scales, even for a shorter default.
            if (const auto* block = geometry_df2->get("default_block")) {
                if (!equals(block, 8) && !equals(block, df2.block)) {
                    err = "unsupported dflash2.default_block";
                    return false;
                }
                df2_default_block = (int) block->u64();
            }
        }
        Df2Weights df2_check;
        if (!check_dflash2(*geometry_df2, df2, dflash2_has_selector, err) || !bind_dflash2(df2_check, nullptr, err)) return false;
    }
    if (!has_draft) return true;
    if (!equals(draft->get("block_size"), kDraftBlock) || !equals(draft->get("core_start"), kDraftCoreStart) ||
        !equals(draft->get("p0_rank"), kDraftRank) || draft_weight_bytes() != 77977600 ||
        !meta.get("draft_tensors") || !meta.get("draft_tensors")->is_object()) {
        err = "invalid draft geometry, section size or tensor index";
        return false;
    }
    DraftWeights draft_check;
    return bind_draft(draft_check, nullptr, err);
}

// Validate before allocating, then bind the same shapes to the bulk load's addresses.
// Shape dimensions in the pack are innermost first.
bool Pack::bind(Weights& w, uint8_t* dense, std::string& err) {
    const Json& tensors = *file.meta().get("tensors");
    scale_count = 0;
    TensorIndex tensor{tensors, "gguf", dense_bytes, dense, err, {}};
    auto f32 = [&](const std::string& name, int cols, int rows = 0) {
        return reinterpret_cast<float*>(tensor(name, kF32, cols, rows));
    };
    auto bf16 = [&](const std::string& name, int rows, int k) {
        return reinterpret_cast<uint16_t*>(tensor(name, kBf16, k, rows));
    };
    auto fp8 = [&](const std::string& name, int rows, int k) {
        return tensor.fp8(name, rows, k, scale_count);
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
    return tensor.finish();
}

bool Pack::bind_dflash2(Df2Weights& w, uint8_t* base, std::string& err) {
    if (!has_dflash2) {
        err = "pack has no dflash2 weights";
        return false;
    }
    dflash2_scale_count = 0;
    const auto& g = df2;
    const auto& info = g.ubtree() ? sidecar : file.meta();
    TensorIndex tensor{*info.get("dflash2_tensors"), "dflash2/weights", file.find("dflash2/weights")->bytes,
                       base, err, {}};
    auto f32 = [&](const std::string& name, int cols, int rows = 0) {
        return reinterpret_cast<const float*>(tensor(name, kF32, cols, rows));
    };
    auto fp8 = [&](const std::string& name, int rows, int k) {
        return tensor.fp8(name, rows, k, dflash2_scale_count);
    };
    w.fc = fp8("dflash2.fc", kHidden, g.tap_width());
    w.hidden_norm = f32("dflash2.hidden_norm", kHidden);
    w.norm = f32("dflash2.norm", kHidden);
    w.unary_scale = w.correction_scale = nullptr;
    w.mask_rows = g.ubtree() ? nullptr : f32("dflash2.mask_rows", kHidden, g.drafts());
    for (int i = 0; i < kDf2Layers; ++i) {
        auto& l = w.layers[i];
        const std::string b = "dflash2.blk." + std::to_string(i) + ".";
        l.attn_norm = f32(b + "attn_norm", kHidden);
        l.ffn_norm = f32(b + "ffn_norm", kHidden);
        l.q_norm = f32(b + "q_norm", kDf2HeadDim);
        l.k_norm = f32(b + "k_norm", kDf2HeadDim);
        l.q = fp8(b + "attn_q", g.q_width(), kHidden);
        l.k = fp8(b + "attn_k", g.kv_width(), kHidden);
        l.v = fp8(b + "attn_v", g.kv_width(), kHidden);
        l.o = fp8(b + "attn_o", kHidden, g.q_width());
        l.gate = fp8(b + "ffn_gate", g.ff, kHidden);
        l.up = fp8(b + "ffn_up", g.ff, kHidden);
        l.down = fp8(b + "ffn_down", kHidden, g.ff);
    }
    if (g.ubtree()) {
        w.unary_scale = f32("dflash2.selector.unary_scale", g.drafts());
        w.correction_scale = f32("dflash2.selector.correction_scale", g.drafts());
    }
    w.has_selector = dflash2_has_selector;
    if (w.has_selector) {
        w.sel_h = fp8("dflash2.sel_h", kDf2SelRank, kHidden);
        w.pred = reinterpret_cast<const uint16_t*>(tensor("dflash2.selector.pred", kBf16, kDf2SelRank, kVocab));
        w.succ = reinterpret_cast<const uint16_t*>(tensor("dflash2.selector.succ", kBf16, kDf2SelRank, kVocab));
    }
    return tensor.finish();
}

bool Pack::bind_draft(DraftWeights& w, uint8_t* base, std::string& err) const {
    if (!has_draft) {
        err = "pack has no draft weights";
        return false;
    }
    TensorIndex tensor{*file.meta().get("draft_tensors"), "draft/weights", draft_weight_bytes(), base, err, {}};
    auto f32 = [&](const char* name, int cols, int rows = 0) {
        return reinterpret_cast<const float*>(tensor(name, kF32, cols, rows));
    };
    auto pair = [&](const std::string& name, int in, int out) {
        return LoraPair{reinterpret_cast<const uint16_t*>(tensor(name + ".A", kBf16, in, kDraftRank)),
                        reinterpret_cast<const uint16_t*>(tensor(name + ".B", kBf16, kDraftRank, out))};
    };
    w.mask_embed = f32("mask_embed", kHidden);
    w.slot_embed = f32("slot_embed", kHidden, kDraftBlock);
    w.dmtp_down = f32("dmtp_anchor.down.weight", kHidden, 256);
    w.dmtp_up = f32("dmtp_anchor.up.weight", 256, kHidden);
    w.dmtp_g = f32("dmtp_anchor.g", kHidden);
    w.bnd_down = f32("bnd_proj.down.weight", kHidden, 256);
    w.bnd_up = f32("bnd_proj.up.weight", 256, kHidden);
    w.bnd_g = f32("bnd_proj.g", kHidden);
    w.mixer_v = f32("lookup_mixer.v.weight", kHidden, 128);
    w.mixer_u = f32("lookup_mixer.u.weight", 128, kHidden);
    w.mixer_g = f32("lookup_mixer.g", kHidden);
    w.donor_up = f32("donor_up.weight", 256, kHidden);
    w.donor_g = f32("donor_g", kHidden);
    w.p_256 = f32("p_256", 256, kHidden);
    for (int i = kDraftCoreStart; i < kLayers; ++i) {
        auto& l = w.layers[i];
        const std::string layer = "layers." + std::to_string(i);
        const auto attn = layer + ".attn.p0_lora.";
        if (is_mla(i)) {
            l.mla_q_a = pair(attn + "q_a", kHidden, kQuery);
            l.mla_q_b = pair(attn + "q_b", kQuery, kHeads * (kDim + kRope));
            l.mla_kv_a = pair(attn + "kv_a", kHidden, kCache);
            l.mla_kv_b = pair(attn + "kv_b", kRank, 2 * kInner);
            l.mla_dense = pair(attn + "dense", kInner, kHidden);
        } else {
            l.kda_q = pair(attn + "q_proj", kHidden, kInner);
            l.kda_k = pair(attn + "k_proj", kHidden, kInner);
            l.kda_v = pair(attn + "v_proj", kHidden, kInner);
            l.kda_f = pair(attn + "f_proj", kHidden, kInner);
            l.kda_g = pair(attn + "g_proj", kHidden, kInner);
            l.kda_o = pair(attn + "o_proj", kInner, kHidden);
        }
        const auto mlp = layer + ".mlp.p0_lora.";
        l.sh_gate = pair(mlp + "sh_gate", kHidden, kFF);
        l.sh_up = pair(mlp + "sh_up", kHidden, kFF);
        l.sh_down = pair(mlp + "sh_down", kFF, kHidden);
    }
    return tensor.finish();
}

bool DonorTable::open(const core::ModelFile& file, std::string& err) {
    struct Header {
        char magic[4];
        uint32_t version, vocab, steps, topk, n_tables;
        uint8_t reserved[40];
    };
    static_assert(sizeof(Header) == 64 && sizeof(Entry) == 40);
    constexpr Header expected{{'B', 'W', 'D', 'N'}, 1, kVocab, kDraftBlock, kDraftDonorK, 2 * kDraftBlock, {}};
    const auto range = file.range("draft/donor");
    uint64_t pos = sizeof(Header) + sizeof(tables_);
    if (range.bytes < pos || range.offset % 16) {
        err = "truncated or unaligned draft/donor";
        return false;
    }
    auto view = platform::MappedFile::open_ro(range.path, &err, {range.offset, range.bytes});
    if (!view) return false;
    if (std::memcmp(view->data(), &expected, sizeof(expected))) {
        err = "invalid draft/donor header";
        return false;
    }
    decltype(tables_) directory;
    std::memcpy(directory.data(), view->data() + sizeof(Header), sizeof(directory));
    // BWDN v1 stores each array in directory order with 16-byte padding. Bound the
    // count before multiplying, without faulting in the donor payload at startup.
    auto extent = [&](uint64_t off, uint64_t count, uint64_t stride) {
        if (off != pos || off > range.bytes || count > (range.bytes - off) / stride) return false;
        const uint64_t end = off + count * stride;
        const uint64_t pad = (16 - end % 16) % 16;
        if (pad > range.bytes - end) return false;
        pos = end + pad;
        return true;
    };
    for (size_t i = 0; i < directory.size(); ++i) {
        const auto& t = directory[i];
        if (t.n != 3 - i / kDraftBlock || t.j != i % kDraftBlock ||
            !extent(t.keys_off, t.count, sizeof(int64_t)) ||
            !extent(t.ids_off, t.count, kDraftDonorK * sizeof(int32_t)) ||
            !extent(t.probs_off, t.count, kDraftDonorK * sizeof(uint16_t))) {
            err = "invalid draft/donor directory entry " + std::to_string(i);
            return false;
        }
    }
    if (pos != range.bytes) {
        err = "unexpected trailing draft/donor data";
        return false;
    }
    view_ = std::move(*view);
    tables_ = directory;
    return true;
}

void DonorTable::lookup(int32_t t_m2, int32_t t_m1, int32_t t_0, bool has_m2, bool has_m1,
                        int32_t ids[kDraftBlock][kDraftDonorK], float probs[kDraftBlock][kDraftDonorK],
                        int32_t hit[kDraftBlock]) const {
    for (int j = 0; j < kDraftBlock; ++j) {
        std::fill_n(ids[j], kDraftDonorK, -1);
        std::fill_n(probs[j], kDraftDonorK, 0.f);
        hit[j] = 0;
    }
    auto valid = [](int32_t id) { return id >= 0 && id < kVocab; };
    if (!view_ || !has_m1 || !valid(t_m1) || !valid(t_0)) return;
    auto search = [&](int first, int64_t key) {
        for (int j = 0; j < kDraftBlock; ++j) {
            const auto& t = tables_[first + j];
            if (hit[j] || !t.count) continue;
            const auto* keys = reinterpret_cast<const int64_t*>(view_.data() + t.keys_off);
            const auto* it = std::lower_bound(keys, keys + t.count, key);
            if (it == keys + t.count || *it != key) continue;
            const size_t offset = (it - keys) * kDraftDonorK;
            const auto* tokens = reinterpret_cast<const int32_t*>(view_.data() + t.ids_off);
            const auto* p = reinterpret_cast<const uint16_t*>(view_.data() + t.probs_off);
            std::copy_n(tokens + offset, kDraftDonorK, ids[j]);
            std::transform(p + offset, p + offset + kDraftDonorK, probs[j], fp16_to_fp32);
            hit[j] = 1;
        }
    };
    if (has_m2 && valid(t_m2)) search(0, ((int64_t) t_m2 * kVocab + t_m1) * kVocab + t_0);
    search(kDraftBlock, (int64_t) t_m1 * kVocab + t_0);
}

}  // namespace basalt::models::bailing_hybrid
