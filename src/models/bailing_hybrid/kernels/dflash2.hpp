#pragma once

#include "basalt/kernels/dense_ops.hpp"
#include <cuda_runtime_api.h>
#include <cstdint>

namespace basalt::models::bailing_hybrid {

// One post-FFN residual into its slice of the concatenated BF16 rows.
void df2_capture_tap_bf16(const float* h, uint16_t* taps_bf16, int rows, int slot, int stride, cudaStream_t s);
void df2_fill_pos3(const int32_t* pos_dev, int rows, int32_t* pos3_out, cudaStream_t s);
void df2_init_block(const uint16_t* embedding, const int32_t* anchor_dev, const float* mask_rows, float* x_out,
                    int hidden, int block, int mask_id, cudaStream_t s);
// The selector tables use full token IDs even when the draft head covers a subset.
void df2_remap_lp_ids(float* lp_rows, int rows, int top, const int32_t* vocab_ids, cudaStream_t s);
// Compact accepted tree rows in-place (tp.idx[k] >= k strictly, sequential over k per column).
void df2_compact_taps_bf16(uint16_t* taps_bf16, int stride, basalt::kernels::TreePath path, cudaStream_t s);

}  // namespace basalt::models::bailing_hybrid
