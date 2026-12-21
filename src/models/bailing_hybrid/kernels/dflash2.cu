#include "models/bailing_hybrid/kernels/dflash2.hpp"
#include "models/bailing_hybrid/meta.hpp"

#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/pdl.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace basalt::models::bailing_hybrid {
namespace {
namespace bk = basalt::kernels;
constexpr int kThreads = 256;

__device__ void capture_tap(const float* h, uint16_t* taps, int slot, int stride, int row, int col) {
    if (col < kHidden)
        taps[row * stride + slot * kHidden + col] = __bfloat16_as_ushort(__float2bfloat16_rn(h[row * kHidden + col]));
}

__global__ void capture_tap_kernel(const float* h, uint16_t* taps, int slot, int stride) {
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    capture_tap(h, taps, slot, stride, blockIdx.y, blockIdx.x * blockDim.x + threadIdx.x);
}

__device__ void fill_pos3(const int32_t* pos, int rows, int32_t* out, int row) {
    if (row >= rows) return;
    out[3 * row] = out[3 * row + 1] = out[3 * row + 2] = *pos + row;
}

__global__ void fill_pos3_kernel(const int32_t* pos, int rows, int32_t* out) {
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    fill_pos3(pos, rows, out, blockIdx.x * blockDim.x + threadIdx.x);
}

__device__ void init_block(const uint16_t* embedding, const int32_t* anchor, const float* masks, float* x,
                           int hidden, int mask_id, int row, int col) {
    if (col >= hidden) return;
    x[row * hidden + col] = row && masks ? masks[(row - 1) * hidden + col]
        : __bfloat162float(__ushort_as_bfloat16(embedding[(row ? mask_id : *anchor) * hidden + col]));
}

__global__ void init_block_kernel(const uint16_t* embedding, const int32_t* anchor, const float* masks, float* x,
                                  int hidden, int mask_id) {
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    init_block(embedding, anchor, masks, x, hidden, mask_id, blockIdx.y, blockIdx.x * blockDim.x + threadIdx.x);
}

__device__ void remap_lp_id(float* lp_rows, const int32_t* vocab_ids, int row, int j) {
    float& id = lp_rows[row * bk::kLogprobStride + 2 + 2 * j];
    const int32_t col = __float_as_int(id);
    if (col >= 0) id = __int_as_float(vocab_ids[col]);
}

__global__ void remap_lp_ids_kernel(float* lp_rows, const int32_t* vocab_ids) {
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    remap_lp_id(lp_rows, vocab_ids, blockIdx.x, threadIdx.x);
}

__global__ void compact_taps_kernel(uint16_t* taps, int stride, bk::TreePath path) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= stride) return;
    // path.idx[k] >= k strictly for all k, so sequential ascending copy per column is race-free.
    for (int k = 1; k < path.len; ++k) {
        const int src = path.idx[k];
        if (src != k) taps[(size_t) k * stride + col] = taps[(size_t) src * stride + col];
    }
}

}  // namespace

void df2_capture_tap_bf16(const float* h, uint16_t* taps_bf16, int rows, int slot, int stride, cudaStream_t s) {
    if (rows <= 0) return;
    bk::launch_pdl(capture_tap_kernel, dim3((kHidden + kThreads - 1) / kThreads, rows), dim3(kThreads), 0, s,
                   h, taps_bf16, slot, stride);
}

void df2_fill_pos3(const int32_t* pos_dev, int rows, int32_t* pos3_out, cudaStream_t s) {
    if (rows <= 0) return;
    const int threads = rows <= 32 ? 32 : kThreads;
    bk::launch_pdl(fill_pos3_kernel, dim3((rows + threads - 1) / threads), dim3(threads), 0, s, pos_dev, rows, pos3_out);
}

void df2_init_block(const uint16_t* embedding, const int32_t* anchor_dev, const float* mask_rows, float* x_out,
                    int hidden, int block, int mask_id, cudaStream_t s) {
    if (block <= 0 || hidden <= 0) return;
    bk::launch_pdl(init_block_kernel, dim3((hidden + kThreads - 1) / kThreads, block), dim3(kThreads), 0, s,
                   embedding, anchor_dev, mask_rows, x_out, hidden, mask_id);
}

void df2_remap_lp_ids(float* lp_rows, int rows, int top, const int32_t* vocab_ids, cudaStream_t s) {
    if (!vocab_ids || rows <= 0 || top <= 0 || top > bk::kLogprobMaxTop) return;
    bk::launch_pdl(remap_lp_ids_kernel, dim3(rows), dim3(top), 0, s, lp_rows, vocab_ids);
}

void df2_compact_taps_bf16(uint16_t* taps_bf16, int stride, bk::TreePath path, cudaStream_t s) {
    if (stride <= 0 || path.len <= 1) return;
    bool need = false;
    for (int k = 1; k < path.len; ++k) need = need || (path.idx[k] != k);
    if (!need) return;
    compact_taps_kernel<<<(stride + kThreads - 1) / kThreads, kThreads, 0, s>>>(taps_bf16, stride, path);
}

}  // namespace basalt::models::bailing_hybrid
