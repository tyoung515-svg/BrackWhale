#pragma once

#include <cstdint>

namespace basalt::models::bailing_hybrid {

/// Ling-3.0-tiny `noaux_tc` group-limited sigmoid router (FP32):
///   1. s = sigmoid(logits)                         [T][n_expert]
///   2. sel = s + expert_bias                       [T][n_expert]
///   3. Reshape sel to [T][n_group][n_expert/n_group]
///      group_score[g] = sum of top-2 values in sel[t, g, :]
///      Select top `topk_group` groups; mask experts outside those groups to -inf
///   4. Pick top `top_k` expert indices `idx[t, 0..top_k-1]` from masked `sel`
///   5. Unbiased weights: w[t, j] = s[t, idx[t, j]]
///      if norm_topk_prob: w /= (sum_j w + 1e-20f)
///      w *= routed_scaling_factor
///
/// Supports Ling-3.0-tiny defaults: n_expert=128, n_group=8, topk_group=4, top_k=8,
/// norm_topk_prob=true, routed_scaling_factor=2.5f.
/// CUDA-graph safe: no host sync or device malloc.
void router_noaux_tc(const float* logits,        // [T][n_expert] FP32
                     const float* expert_bias,   // [n_expert] FP32
                     int32_t* out_ids,           // [T][top_k] int32
                     float* out_weights,         // [T][top_k] FP32
                     int T,
                     int n_expert,
                     int n_group,
                     int topk_group,
                     int top_k,
                     bool norm_topk_prob,
                     float routed_scaling_factor,
                     void* stream);

/// MoE residual combine without shared-expert sigmoid gate:
///   resid[t, c] = BF16_or_FP32(float(resid[t, c]) + sum_{k=0..top_k-1} wgt[t, k] * y_routed[t*top_k + k, c] + shared[t, c])
/// Accumulation in FP32, rounded once to BF16 for the BF16 overload.
void moe_combine_unweighted_shared(uint16_t* resid_bf16,
                                   const float* y_routed,   // [T * top_k][hidden] FP32
                                   const float* wgt,        // [T][top_k] FP32
                                   const float* shared,     // [T][hidden] FP32 (optional, may be nullptr)
                                   int T,
                                   int top_k,
                                   int hidden,
                                   void* stream);

void moe_combine_unweighted_shared_f32(float* resid_f32,
                                       const float* y_routed,
                                       const float* wgt,
                                       const float* shared,
                                       int T,
                                       int top_k,
                                       int hidden,
                                       void* stream);

}  // namespace basalt::models::bailing_hybrid
