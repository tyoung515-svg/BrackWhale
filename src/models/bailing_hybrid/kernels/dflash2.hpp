#pragma once

#include <cuda_runtime_api.h>
#include <cstdint>

namespace basalt::models::bailing_hybrid {

// One post-FFN residual into its slice of the concatenated BF16 rows.
void df2_capture_tap_bf16(const float* h, uint16_t* taps_bf16, int rows, int slot, cudaStream_t s);
void df2_fill_pos3(const int32_t* pos_dev, int rows, int32_t* pos3_out, cudaStream_t s);
void df2_init_block(const uint16_t* embedding, const int32_t* anchor_dev, const float* mask_rows, float* x_out,
                    int hidden, int block, cudaStream_t s);

}  // namespace basalt::models::bailing_hybrid
