#pragma once

#include "models/bailing_hybrid/meta.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/platform/mapped_file.hpp"

#include <array>

namespace basalt::models::bailing_hybrid {

struct Fp8Matrix {
    const uint8_t* codes = nullptr;
    const float* row_scales = nullptr;
    uint16_t* w_scales_bf16 = nullptr;
    int rows = 0, k = 0;
};

struct KdaWeights {
    Fp8Matrix q, k, v, f, g, o;
    const uint16_t* b = nullptr;
    const float *q_conv = nullptr, *k_conv = nullptr, *v_conv = nullptr;
    const float *a_neg = nullptr, *dt_bias = nullptr, *o_norm = nullptr;
};

struct MlaWeights {
    const uint16_t *q_a = nullptr, *q_b = nullptr, *kv_a = nullptr, *gate = nullptr, *o = nullptr;
    const float *q_norm = nullptr, *kv_norm = nullptr;
    uint16_t *uk = nullptr, *uv = nullptr;   // the two halves of kv_b after attach
};

struct Layer {
    const float *attn_norm = nullptr, *ffn_norm = nullptr;
    KdaWeights kda;
    MlaWeights mla;
    Fp8Matrix gate, up, down;
    const float *router = nullptr, *bias = nullptr;
    const uint8_t* experts = nullptr;
    unsigned long long* expert_ptrs = nullptr;
};

struct Weights {
    const uint16_t* embedding = nullptr;
    const float* output_norm = nullptr;
    Fp8Matrix output;
    std::array<Layer, kLayers> layers;
};

struct LoraPair {
    const uint16_t *A = nullptr, *B = nullptr;
};

struct DraftLayer {
    LoraPair kda_q, kda_k, kda_v, kda_f, kda_g, kda_o;
    LoraPair mla_q_a, mla_q_b, mla_kv_a, mla_kv_b, mla_dense;
    LoraPair sh_gate, sh_up, sh_down;
};

struct DraftWeights {
    const float *mask_embed = nullptr, *slot_embed = nullptr;
    const float *dmtp_down = nullptr, *dmtp_up = nullptr, *dmtp_g = nullptr;
    const float *bnd_down = nullptr, *bnd_up = nullptr, *bnd_g = nullptr;
    const float *mixer_v = nullptr, *mixer_u = nullptr, *mixer_g = nullptr;
    const float *donor_up = nullptr, *donor_g = nullptr, *p_256 = nullptr;
    std::array<DraftLayer, kLayers> layers;
};

struct Df2Layer {
    const float *attn_norm = nullptr, *ffn_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr;
    Fp8Matrix q, k, v, o, gate, up, down;
};

struct Df2Weights {
    Fp8Matrix fc;
    const float *hidden_norm = nullptr, *norm = nullptr, *mask_rows = nullptr;
    std::array<Df2Layer, kDf2Layers> layers;
    bool has_selector = false;
    Fp8Matrix sel_h;
    const float *unary_scale = nullptr, *correction_scale = nullptr;
    const uint16_t *pred = nullptr, *succ = nullptr;
};

class DonorTable {
public:
    bool open(const core::ModelFile& file, std::string& err);
    uint64_t bytes() const { return view_.size(); }
    void lookup(int32_t t_m2, int32_t t_m1, int32_t t_0, bool has_m2, bool has_m1,
                int32_t ids[kDraftBlock][kDraftDonorK], float probs[kDraftBlock][kDraftDonorK],
                int32_t hit[kDraftBlock]) const;

private:
    struct Entry {
        uint32_t n, j;
        uint64_t count, keys_off, ids_off, probs_off;
    };
    platform::MappedFile view_;
    std::array<Entry, 2 * kDraftBlock> tables_{};
};

struct Pack {
    core::ModelFile file;
    model::ModelDesc desc;
    core::Json sidecar;
    Df2Geometry df2 = kLite;
    int df2_default_block = kLite.block;
    uint64_t dense_bytes = 0, scale_count = 0;
    uint64_t dflash2_scale_count = 0;
    bool has_draft = false, has_dflash2 = false, dflash2_has_selector = false;

    // The GGUF section stays in file order. BF16 scales follow it, then the expert pointer tables.
    uint64_t weight_bytes() const { return dense_bytes + scale_count * 2 + kRouted * sizeof(unsigned long long); }
    uint64_t draft_weight_bytes() const { return has_draft ? file.find("draft/weights")->bytes : 0; }
    uint64_t dflash2_weight_bytes() const {
        return has_dflash2 ? file.find("dflash2/weights")->bytes + dflash2_scale_count * sizeof(uint16_t) : 0;
    }
    bool open(const std::string& path, std::string& err);
    bool bind(Weights& w, uint8_t* dense, std::string& err);
    bool bind_draft(DraftWeights& w, uint8_t* base, std::string& err) const;
    bool bind_dflash2(Df2Weights& w, uint8_t* base, std::string& err);
};

}  // namespace basalt::models::bailing_hybrid
