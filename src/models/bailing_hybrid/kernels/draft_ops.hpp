#pragma once

#include <cstddef>
#include <cstdint>
#include <initializer_list>

namespace basalt::models::bailing_hybrid {

std::size_t draft_init_workspace_floats(int B, int hidden);

/// Build [B][hidden] masked states from one clean boundary [hidden]. Boundary and donor
/// projections have width 256, the lookup mixer has width 128, and all gates are [hidden].
/// embed is [vocab][hidden] BF16, p_256 is [hidden][256] FP32. Negative IDs are absent.
/// work holds draft_init_workspace_floats floats. All hints and hit flags live on device.
void draft_init_slots(const float* h_pre,
                      const uint16_t* embed,
                      const float* mask_embed,
                      const float* slot_embed,
                      const float* dmtp_down,
                      const float* dmtp_up,
                      const float* dmtp_g,
                      const float* bnd_down,
                      const float* bnd_up,
                      const float* bnd_g,
                      const float* mixer_v,
                      const float* mixer_u,
                      const float* mixer_g,
                      const float* donor_up,
                      const float* donor_g,
                      const float* p_256,
                      const int32_t* donor_ids,
                      const float* donor_probs,
                      const int32_t* donor_hit,
                      const int32_t* lookup_hint,
                      float* hm_out,
                      float* work,
                      int B,
                      int hidden,
                      int vocab,
                      int donor_k,
                      float eps,
                      void* stream);

struct LoraProjection {
    const uint16_t *a, *b;
    float* y;
    int out;
};

inline constexpr int kMaxLoraProjections = 5;

/// Add (x A^T) B^T to each output. Eight FP32 slots, BF16 weights, rank 64.
/// tmp holds [projections][slots][rank]. Input width is a multiple of 32 up to kInner.
/// Output widths are multiples of 16.
void lora_add_multi_bf16(const float* x, int in, std::initializer_list<LoraProjection> projections,
                         float* tmp, void* stream);

/// Write the FP32 SwiGLU back into gate for LoRA and its BF16 rounding for the base product.
void draft_swiglu(float* gate, const float* up, uint16_t* packed, int count, void* stream);

/// One group per selected expert, with every slot in the same order.
void draft_route(const int32_t* ids, const float* weights, const unsigned long long* experts, int rows, int top,
                 unsigned long long* ptr, int32_t* start, int32_t* groups, int32_t* dst, int32_t* tok,
                 float* repeated, void* stream);

/// Lowest ID attaining each row maximum and its probability under the full softmax.
/// scratch holds 96 floats per row.
void draft_argmax_prob(const float* logits, int rows, int vocab, int32_t* out_ids, float* out_conf,
                       void* scratch, void* stream);

void copy_f32(const float* src, float* dst, int64_t count, void* stream);
void slice_add_f32(float* dst, const float* src, int64_t count, void* stream);
void concat_rows_f32(const float* a, int r0, const float* b, int r1, int cols, float* dst, void* stream);

}  // namespace basalt::models::bailing_hybrid
