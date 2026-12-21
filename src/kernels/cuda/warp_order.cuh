// Warp-wide selection order. Callers replace missing or ineligible entries with their own sentinel.
#pragma once

#include <cuda_runtime.h>

namespace basalt::kernels {
namespace {

struct Cand {
    float v;
    int id;
};

// branch-free: a short-circuit `||` compiles to a divergent branch around every compare-exchange
__device__ __forceinline__ bool cand_first(const Cand& a, const Cand& b) {
    return (a.v > b.v) | ((a.v == b.v) & (a.id < b.id));
}

__device__ __forceinline__ Cand cand_shfl_xor(const Cand& c, int m) {
    return {__shfl_xor_sync(0xffffffffu, c.v, m), __shfl_xor_sync(0xffffffffu, c.id, m)};
}

// one compare-exchange step against the lane `stride` away: the lane keeps the first of the pair when `keep_first`
__device__ __forceinline__ Cand cand_exchange(const Cand& c, int stride, bool keep_first) {
    const Cand o = cand_shfl_xor(c, stride);
    return (cand_first(o, c) == keep_first) ? o : c;
}

// the warp's 32 pairs (one per lane) sorted in the selection order: lane i holds the i-th
__device__ __forceinline__ Cand warp_sort32(Cand c) {
    const int lane = (int) (threadIdx.x & 31);
#pragma unroll
    for (int size = 2; size <= 32; size <<= 1) {
#pragma unroll
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const bool lower = (lane & stride) == 0;
            const bool up = size == 32 || (lane & size) == 0;
            c = cand_exchange(c, stride, lower == up);
        }
    }
    return c;
}

}  // namespace
}  // namespace basalt::kernels
