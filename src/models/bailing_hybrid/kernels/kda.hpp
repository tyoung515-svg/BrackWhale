#pragma once

#include "models/bailing_hybrid/kernels/slots.hpp"
#include "basalt/kernels/dense_ops.hpp"

#include <cstdint>

namespace basalt::models::bailing_hybrid {

/// KDA front end: 4-tap causal depthwise conv1d (tap 3 = current token, left zero-padded or
/// seeded from conv_ring) -> SiLU -> L2 norm on Q and K (eps=1e-6 inside sqrt) -> q *= rsqrt(128)
/// -> bounded per-channel decay g = exp(-5 * sigmoid(-a_neg[h] * (f + dt_bias))) -> beta = sigmoid(b).
///
/// Layouts (all FP32 unless noted):
///   q_in, k_in, v_in : [T][D]  (D = n_heads * head_dim = 2048)
///   f_in             : [T][D]
///   b_in             : [T][n_heads]
///   q_conv, k_conv, v_conv : [D][4] (tap 3 = current token)
///   a_neg            : [n_heads] (= -exp(A_log), strictly negative)
///   dt_bias          : [D]
///   conv_q, conv_k, conv_v : [3][D] persistent ring of the last 3 raw inputs (updated in-place when update_ring != 0)
///   q_out, k_out, v_out, g_out : [T][D]
///   beta_out         : [T][n_heads]
///
/// CUDA-graph safe: all dimensions are static per layer/call; no host sync or device malloc.
void kda_front(const float* q_in,
               const float* k_in,
               const float* v_in,
               const float* f_in,
               const float* b_in,
               const float* q_conv,
               const float* k_conv,
               const float* v_conv,
               const float* a_neg,
               const float* dt_bias,
               float* conv_q,
               float* conv_k,
               float* conv_v,
               float* q_out,
               float* k_out,
               float* v_out,
               float* g_out,
               float* beta_out,
               int T,
               int n_heads,
               int head_dim,
               int update_ring,
               void* stream, SlotBatch batch = {});

void kda_front_tree(const float* q_in,
                    const float* k_in,
                    const float* v_in,
                    const float* f_in,
                    const float* b_in,
                    const float* q_conv,
                    const float* k_conv,
                    const float* v_conv,
                    const float* a_neg,
                    const float* dt_bias,
                    const float* conv_q,
                    const float* conv_k,
                    const float* conv_v,
                    float* q_out,
                    float* k_out,
                    float* v_out,
                    float* g_out,
                    float* beta_out,
                    const int32_t* parent,
                    int T,
                    int n_heads,
                    int head_dim,
                    void* stream);

struct KdaReplay {
    float raw[3 * kDecodeMax * kInner];    // q, k, v at the actual window width
    float front[4 * kDecodeMax * kInner];  // convolved q, k, v and decay
    float beta[kDecodeMax * kHeads];
};

/// Run the anchor or anchor plus all masks without writing back the terminal state.
void kda_draft_scan(const float* state, const float* q, const float* k, const float* v, const float* g,
                    const float* beta, float* out, bool masks, void* stream);

/// Restore all layers from the pre-window snapshot and apply 0 < keep < rows saved tokens.
/// Both state buffers contain the convolution rings after the recurrent matrices.
void kda_replay_prefix(const float* snapshot, float* state, const KdaReplay* replay, int rows, int keep, void* stream);

/// Restore all layers from the pre-window snapshot and replay the accepted tree path.
void kda_replay_path(const float* snapshot, float* state, const KdaReplay* replay, int rows,
                     basalt::kernels::TreePath path, void* stream);

/// Tree-aware KDA delta-rule recurrence scan. Saves each node's post-update state into
/// tree_states [T][n_heads][dv][dk] without modifying the committed live `state`.
void kda_scan_tree(const float* state,
                   const float* q,
                   const float* k,
                   const float* v,
                   const float* g,
                   const float* beta,
                   float* out,
                   float* tree_states,
                   const int32_t* parent,
                   int T,
                   int n_heads,
                   int dk,
                   int dv,
                   void* stream,
                   const uint32_t* save_mask = nullptr);

/// KDA delta-rule recurrence scan (per head, state [n_heads][dv][dk] FP32):
///   h <- h .* g[t, h, :]
///   u <- beta[t, h] * (v[t, h, :] - h^T k[t, h, :])
///   h <- h + u * k[t, h, :]^T
///   o[t, h, :] <- h @ q[t, h, :]
///
/// Layouts (FP32):
///   state   : [n_heads][dv][dk] (updated in-place)
///   q, k, v, g : [T][n_heads * dk]
///   beta    : [T][n_heads]
///   out     : [T][n_heads * dv]
///
/// Works for both T=1 (CUDA-graph decode) and multi-token T (prefill).
/// CUDA-graph safe: no host sync or device malloc.
void kda_scan(float* state,
              const float* q,
              const float* k,
              const float* v,
              const float* g,
              const float* beta,
              float* out,
              int T,
              int n_heads,
              int dk,
              int dv,
              void* stream, SlotBatch batch = {});

/// KDA gated RMSNorm (norm BEFORE gate, sigmoid activation):
///   out[t, h, d] = (o[t, h, d] * rsqrt(mean_d(o[t, h, d]^2) + eps) * w[d]) * sigmoid(z[t, h, d])
///
/// Layouts (FP32):
///   o, z, out : [n_rows][head_dim] (n_rows = T * n_heads)
///   w         : [head_dim]
void kda_norm(const float* o,
              const float* z,
              const float* w,
              float* out,
              int n_rows,
              int head_dim,
              float eps,
              void* stream);

}  // namespace basalt::models::bailing_hybrid
