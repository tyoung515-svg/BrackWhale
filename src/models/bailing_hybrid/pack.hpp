#pragma once

#include "models/bailing_hybrid/meta.hpp"
#include "basalt/core/model_file.hpp"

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

struct Pack {
    core::ModelFile file;
    model::ModelDesc desc;
    uint64_t dense_bytes = 0, scale_count = 0;

    // The GGUF section stays in file order. BF16 scales follow it, then the expert pointer tables.
    uint64_t weight_bytes() const { return dense_bytes + scale_count * 2 + kRouted * sizeof(unsigned long long); }
    bool open(const std::string& path, std::string& err);
    bool bind(Weights& w, uint8_t* dense, std::string& err);
};

}  // namespace basalt::models::bailing_hybrid
