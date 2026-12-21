#pragma once

#include "models/bailing_hybrid/kernels/slots.hpp"

#include <cstddef>
#include <cstdint>

namespace basalt::models::bailing_hybrid {

constexpr int kKvModeFp16 = 0;
constexpr int kKvModeFp8 = 1;
constexpr int kKvModeNvfp4 = 2;
constexpr int kKvNvfp4RowBytes = 432;

/// Interleaved RoPE frequency pairing used by Ling-3.0-tiny (bailing_hybrid):
///   inv_freq[i] = theta ^ (-2 * i / rope_dim)  for i in 0..rope_dim/2-1
///   x1 = x[..., 0::2], x2 = x[..., 1::2]
///   out = [x1 * cos - x2 * sin, x2 * cos + x1 * sin]  (stays in [evens_rot, odds_rot] order)
///   Applied identically to q_rope [T][n_heads][rope_dim] and k_rope [T][rope_dim].
///
/// Prepare a decode or prefill batch for Gated MLA:
///   - Applies RMSNorm (eps) to c_kv [T][kv_rank] with kv_norm_w [kv_rank]
///   - Applies interleaved RoPE at positions pos0_dev[0] + t (if pos0_dev != nullptr,
///     CUDA-graph safe!) else pos0_host + t, to k_rope [T][rope_dim] and q_rope inside q [T][n_heads][nope+rope]
///   - Writes one cache row per token, in the selected kv_mode:
///     FP16: 576 halves. FP8: 576 E4M3 bytes with optional FP32 row scale (amax / 448).
///     NVFP4: 256 bytes of Hadamard-16 latent codes, 32 block scales, 64 FP16 RoPE values,
///     an FP32 global scale and 12 padding bytes. No separate scales.
///   - Writes q_nope [T][n_heads][nope] and q_rope_rot [T][n_heads][rope_dim] to q_nope_out / q_rope_out
///     (may be nullptr if unused).
void mla_prepare_kv_and_rope(const float* q_raw,       // [T][n_heads * (nope + rope)]
                             const float* kv_raw,      // [T][kv_rank + rope]
                             const float* kv_norm_w,   // [kv_rank]
                             void* kv_cache,           // rows as above
                             float* kv_scales,         // [max_ctx] optional FP32 per-row scale when kv_mode == kKvModeFp8
                             float* q_nope_out,        // [T][n_heads][nope] FP32 (optional)
                             float* q_rope_out,        // [T][n_heads][rope] FP32 (optional)
                             const int32_t* pos0_dev,  // device scalar starting position (CUDA-graph safe; overrides pos0_host if non-null)
                             int pos0_host,
                             int max_ctx,
                             int T,
                             int n_heads,
                             int kv_rank,
                             int nope_dim,
                             int rope_dim,
                             float eps,
                             float rope_theta,
                             int kv_mode,
                             void* stream, SlotBatch batch = {},
                             const int32_t* tree_depth = nullptr);

/// Prepare masked rows at pos0 + 1 + j. Keep the normalized latent [B][kv_rank] and
/// rotated key [B][rope_dim] in FP32 for kv_b and block attention. The cache is untouched.
void mla_prepare_draft_qkv(const float* q_raw,
                           const float* kv_raw,
                           const float* kv_norm_w,
                           float* q_nope_out,
                           float* q_rope_out,
                           float* c_kv_norm_out,
                           float* k_rope_out,
                           const int32_t* pos0_dev,
                           int pos0_host,
                           int B,
                           int n_heads,
                           int kv_rank,
                           int nope_dim,
                           int rope_dim,
                           float eps,
                           float rope_theta,
                           void* stream);

/// Split each [nope_dim + v_dim] row of the [B][n_heads] kv_b output into K and V.
void mla_deinterleave_kv_b(const float* kv_b_out,
                           float* k_blk_nope,
                           float* v_blk,
                           int B,
                           int n_heads,
                           int nope_dim,
                           int v_dim,
                           void* stream);

/// Absorbed MLA query projection (for decode / small T):
///   q_abs[t, h, r] = sum_d W_uk[h, d, r] * q_nope[t, h, d]
///   Layouts:
///     q_nope : [T][n_heads][nope] FP32
///     W_uk   : [n_heads][nope][kv_rank] BF16
///     q_abs  : [T][n_heads][kv_rank] FP32
void mla_absorb_q(const float* q_nope,
                  const uint16_t* W_uk,
                  float* q_abs,
                  int T,
                  int n_heads,
                  int nope_dim,
                  int kv_rank,
                  void* stream);

/// Absorbed MLA value projection (for decode / small T):
///   o[t, h, d] = sum_r W_uv[h, d, r] * o_lat[t, h, r]
///   Layouts:
///     o_lat : [T][n_heads][kv_rank] FP32
///     W_uv  : [n_heads][v_dim][kv_rank] BF16
///     o_out : [T][n_heads][v_dim] FP32
void mla_project_v(const float* o_lat,
                   const uint16_t* W_uv,
                   float* o_out,
                   int T,
                   int n_heads,
                   int v_dim,
                   int kv_rank,
                   void* stream);

/// Workspace sizing helper for mla_decode_attend (2-stage split-K merge, supports full 131072 context).
std::size_t mla_decode_workspace_bytes(int max_T, int n_heads, int kv_rank, int max_splits);

/// Absorbed causal MLA decode attention over the compressed cache.
/// Supports full 131072 context via 2-stage split-K FlashDecoding merge (NO 8192 cap).
/// With pos0_dev, graph replay reads the start position on the device. Queries in a
/// group share KV loads and split boundaries. Each token t sees only rows through
/// pos0 + t. Empty splits have max = -inf and sum = 0.
///
/// Layouts:
///   q_abs  : [T][n_heads][kv_rank] FP32
///   q_rope : [T][n_heads][rope_dim] FP32
///   kv_cache : max_ctx rows as in mla_prepare_kv_and_rope
///   kv_scales: [max_ctx] optional FP32 per-row scale when kv_mode == kKvModeFp8
///   work   : device scratch of at least mla_decode_workspace_bytes(T, n_heads, kv_rank, max_splits)
///   o_lat  : [T][n_heads][kv_rank] FP32
void mla_decode_attend(const float* q_abs,
                       const float* q_rope,
                       const void* kv_cache,
                       const float* kv_scales,
                       const int32_t* pos0_dev,
                       int pos0_host,
                       int max_ctx,
                       int T,
                       int n_heads,
                       int kv_rank,
                       int rope_dim,
                       float scale,
                       int kv_mode,
                       void* work,
                       int max_splits,
                       float* o_lat,
                       void* stream, SlotBatch batch = {},
                       const uint32_t* tree_mask = nullptr);

std::size_t mla_draft_workspace_bytes(int B, int n_heads, int kv_rank, int max_splits);

/// B counts masks only. All 1+B queries share the cache prefix from 0 through pos0.
/// The anchor attends only to that prefix. The masks also attend to all B masked rows.
/// W_uv is the same BF16 projection as in mla_project_v. k_blk_rope is shared across heads.
/// work holds mla_draft_workspace_bytes bytes. o_out is [1+B][n_heads][v_dim] FP32 and
/// may reuse q_nope when v_dim == nope_dim <= kv_rank.
void mla_draft_attend(const float* q_abs,
                      const float* q_nope,
                      const float* q_rope,
                      const float* k_blk_nope,
                      const float* k_blk_rope,
                      const float* v_blk,
                      const uint16_t* W_uv,
                      const void* kv_cache,
                      const float* kv_scales,
                      const int32_t* pos0_dev,
                      int pos0_host,
                      int max_ctx,
                      int B,
                      int n_heads,
                      int kv_rank,
                      int nope_dim,
                      int rope_dim,
                      int v_dim,
                      float scale,
                      int kv_mode,
                      void* work,
                      int max_splits,
                      float* o_out,
                      void* stream);

/// Absorbed causal MLA prefill over cache rows [0..pos0+T-1] in the selected kv_mode.
/// Supports arbitrary T and pos0 up to 131072 (causal mask: token t attends to keys 0..pos0+t).
void mla_prefill_attend(const float* q_abs,
                        const float* q_rope,
                        const void* kv_cache,
                        const float* kv_scales,
                        int pos0,
                        int max_ctx,
                        int T,
                        int n_heads,
                        int kv_rank,
                        int rope_dim,
                        float scale,
                        int kv_mode,
                        float* o_lat,
                        void* stream);

/// Head-wise sigmoid output gate for Gated MLA:
///   o[t, h, d] *= sigmoid(gate_logits[t, h])
///   o           : [T][n_heads][v_dim] FP32 (in-place)
///   gate_logits : [T][n_heads] FP32
void mla_head_gate(float* o,
                   const float* gate_logits,
                   int T,
                   int n_heads,
                   int v_dim,
                   void* stream);

/// Unpack `count` compressed MLA KV rows [start_pos .. start_pos + count - 1]
/// into BF16 latent c_kv (FWHT-16 inverted back to standard space when kv_mode == 2!)
/// and FP16 RoPE keys k_rope.
///
/// Layouts:
///   kv_cache   : [max_ctx][...] (fp16=0, fp8=1, nvfp4=2 432 B/row)
///   kv_scales  : [max_ctx] optional FP32 per-row scale when kv_mode == 1
///   c_kv_bf16  : [count][kv_rank] uint16_t (BF16)
///   k_rope_f16 : [count][rope_dim] uint16_t (FP16)
void mla_unpack_kv_chunk(const void* kv_cache,
                         const float* kv_scales,
                         int start_pos,
                         int count,
                         int max_ctx,
                         int kv_rank,
                         int rope_dim,
                         int kv_mode,
                         uint16_t* c_kv_bf16,
                         uint16_t* k_rope_f16,
                         void* stream);

/// Unabsorbed FlashAttention-2 TC prefill over an expanded KV chunk (eliminates
/// the 3.4x FLOP penalty of absorbed prefill and skips mla_absorb_q/mla_project_v).
///
/// Layouts:
///   q_nope           : [T_q][n_heads][128] FP32
///   q_rope           : [T_q][n_heads][64]  FP32
///   kv_expanded_bf16 : [T_k][n_heads][256] uint16_t (BF16: [:128] = k_nope, [128:] = v)
///   k_rope_f16       : [T_k][64]           uint16_t (FP16, shared across all heads)
///   o_acc            : [T_q][n_heads][128] FP32 (running accumulator; normalized by l_acc when last_chunk != 0)
///   m_acc            : [T_q][n_heads]      FP32 (running max)
///   l_acc            : [T_q][n_heads]      FP32 (running denom)
///
/// Causal mask: key (pos_k0 + k) is visible to query (pos_q0 + q) iff (pos_k0 + k) <= (pos_q0 + q).
/// When first_chunk != 0, initializes m=-inf, l=0, o=0 before accumulating.
/// When last_chunk != 0, writes finalized o_acc / l_acc.
void mla_flash_prefill_chunk(const float* q_nope,
                             const float* q_rope,
                             const uint16_t* kv_expanded_bf16,
                             const uint16_t* k_rope_f16,
                             int pos_q0,
                             int pos_k0,
                             int T_q,
                             int T_k,
                             int n_heads,
                             float scale,
                             float* o_acc,
                             float* m_acc,
                             float* l_acc,
                             int first_chunk,
                             int last_chunk,
                             void* stream);

}  // namespace basalt::models::bailing_hybrid
