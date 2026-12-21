// src/kernels/cuda/logprobs.cu - a pick's log probability and its row's likeliest tokens (see the header).
#include "basalt/kernels/logprobs.hpp"
#include "warp_order.cuh"

#include <cuda_runtime.h>

#include <climits>
#include <cmath>

namespace basalt::kernels {
namespace {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kPart = 4 + 2 * kLogprobMaxTop;   // a chunk's scratch: max, (pad), exp sum (double), top ids, top values
constexpr int kMaxVocab = 1 << 20;              // the widest head the merge's shared memory holds

// Each lane holds ranks lane and lane + 32. Real -inf entries precede padding.
struct Warp64 { Cand lo, hi; };
__device__ __forceinline__ Cand missing() { return {-INFINITY, INT_MAX}; }
static_assert(kLogprobMaxTop == 64 && kLogprobChunk == 8 * kThreads && kWarps == 8);

// Finish a bitonic sequence, first across the two halves, then within each half.
__device__ __forceinline__ Warp64 finish64(Cand a, Cand b) {
    const bool swap = cand_first(b, a);
    Warp64 c{swap ? b : a, swap ? a : b};
#pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1) {
        const bool lower = (threadIdx.x & stride) == 0;
        c.lo = cand_exchange(c.lo, stride, lower);
        c.hi = cand_exchange(c.hi, stride, lower);
    }
    return c;
}

__device__ __forceinline__ Warp64 sort64(Cand a, Cand b) {
    a = warp_sort32(a);
    b = warp_sort32(b);
    return finish64(a, cand_shfl_xor(b, 31));
}

// Compare A[i] with B[63-i]. The better half is itself bitonic.
__device__ __forceinline__ Warp64 merge64(Warp64 a, Warp64 b) {
    const Cand lo = cand_shfl_xor(b.hi, 31), hi = cand_shfl_xor(b.lo, 31);
    return finish64(cand_first(lo, a.lo) ? lo : a.lo, cand_first(hi, a.hi) ? hi : a.hi);
}

__device__ __forceinline__ Warp64 block_top64(Warp64 local, Cand (*lists)[64], int tid) {
    const int warp = tid >> 5, lane = tid & 31;
#pragma unroll
    for (int d = 1; d < kWarps; d <<= 1) {
        // Each retiring warp publishes once to its own list. Later rounds never overwrite it.
        if ((warp & (2 * d - 1)) == d) {
            lists[warp][lane] = local.lo;
            lists[warp][lane + 32] = local.hi;
        }
        __syncthreads();
        if ((warp & (2 * d - 1)) == 0)
            local = merge64(local, {lists[warp + d][lane], lists[warp + d][lane + 32]});
    }
    return local;
}

__device__ __forceinline__ Cand chunk_cand(const float* x, int i, int n, int i0) {
    if (i >= n || isnan(x[i])) return missing();
    return {x[i], i0 + i};
}

__device__ __forceinline__ Warp64 load64(const float* part, int lane) {
    const auto* ids = reinterpret_cast<const int*>(part) + 4;
    const float* v = part + 4 + kLogprobMaxTop;
    return {{v[lane], ids[lane]}, {v[lane + 32], ids[lane + 32]}};
}

// the better of two (value, id) entries: the larger value, ties to the lower id
__device__ __forceinline__ bool better(float v, int i, float bv, int bi) { return v > bv || (v == bv && i < bi); }
// ranked after (pv, pi): what the next argmax round may take
__device__ __forceinline__ bool after(float v, int i, float pv, int pi) { return v < pv || (v == pv && i > pi); }

// The block's best (value, id) of every thread's own `bv`/`bi`: within each warp, then across the warps through shared
// memory. Every thread gets the result.
__device__ void block_best(float& bv, int& bi, float* s_v, int* s_i, int tid) {
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    }
    if ((tid & 31) == 0) { s_v[tid >> 5] = bv; s_i[tid >> 5] = bi; }
    __syncthreads();
    bv = s_v[0];
    bi = s_i[0];
    for (int w = 1; w < kWarps; ++w)
        if (better(s_v[w], s_i[w], bv, bi)) { bv = s_v[w]; bi = s_i[w]; }
    __syncthreads();
}

// chunk `chunk` of row `row`: its max, the sum of exp(x - max) and its `top` likeliest entries (raw logits)
template<bool top64>
__device__ void chunk_stage(const float* __restrict__ logits, int64_t ld, int n_vocab, int top, float* __restrict__ scratch, int chunk,
                            int row, int tid) {
    __shared__ float s_x[kLogprobChunk];
    __shared__ float s_v[kWarps];
    __shared__ int s_i[kWarps];
    __shared__ double s_d[kWarps];
    const int i0 = chunk * kLogprobChunk;
    const int n = min(kLogprobChunk, n_vocab - i0);
    const float* src = logits + (size_t) row * (size_t) ld + i0;
    float mx = -INFINITY;
    for (int i = tid; i < n; i += kThreads) { s_x[i] = src[i]; mx = fmaxf(mx, s_x[i]); }
    float bv = mx;
    int bi = 0;
    block_best(bv, bi, s_v, s_i, tid);   // (the max; the ids are not read)
    mx = bv;
    double sum = 0.0;
    if (isfinite(mx)) {
        for (int i = tid; i < n; i += kThreads) sum += (double) expf(s_x[i] - mx);
    } else if (mx > 0.0f) {
        for (int i = tid; i < n; i += kThreads) sum += s_x[i] == mx ? 1.0 : 0.0;
    }
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if ((tid & 31) == 0) s_d[tid >> 5] = sum;
    __syncthreads();
    float* part = scratch + ((size_t) row * row_logprobs_chunks(n_vocab) + chunk) * kPart;
    if (tid == 0) {
        double total = 0.0;
        for (int w = 0; w < kWarps; ++w) total += s_d[w];
        part[0] = mx;
        reinterpret_cast<double*>(part)[1] = total;
    }
    if constexpr (top64) {
        __shared__ Cand lists[kWarps][64];
        Warp64 pairs[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = tid + 2 * j * kThreads;
            pairs[j] = sort64(chunk_cand(s_x, i, n, i0), chunk_cand(s_x, i + kThreads, n, i0));
        }
        const Warp64 a = merge64(pairs[0], pairs[1]);
        const Warp64 b = merge64(pairs[2], pairs[3]);
        const Warp64 best = block_top64(merge64(a, b), lists, tid);
        if (tid < 32) {
            auto* ids = reinterpret_cast<int*>(part) + 4;
            float* v = part + 4 + kLogprobMaxTop;
            ids[tid] = best.lo.id;
            ids[tid + 32] = best.hi.id;
            v[tid] = best.lo.v;
            v[tid + 32] = best.hi.v;
        }
        return;
    }
    float pv = INFINITY;
    int pi = -1;
    for (int j = 0; j < top; ++j) {
        bv = -INFINITY;
        bi = 0x7fffffff;
        for (int i = tid; i < n; i += kThreads)
            if (after(s_x[i], i0 + i, pv, pi) && better(s_x[i], i0 + i, bv, bi)) { bv = s_x[i]; bi = i0 + i; }
        block_best(bv, bi, s_v, s_i, tid);
        if (tid == 0) {
            reinterpret_cast<int*>(part)[4 + j] = bi;
            part[4 + kLogprobMaxTop + j] = bv;
        }
        pv = bv;
        pi = bi;
    }
}

__device__ __forceinline__ void store_cand(float* o, int j, Cand c, int n_vocab, float mx, double lse, double inf_lp) {
    const bool real = c.id < n_vocab;
    reinterpret_cast<int*>(o)[2 + 2 * j] = real ? c.id : -1;
    if (!real) {
        o[3 + 2 * j] = -INFINITY;
    } else if (isfinite(mx)) {
        o[3 + 2 * j] = (float) ((double) c.v - lse);
    } else if (mx > 0.0f) {
        o[3 + 2 * j] = c.v == mx ? (float) inf_lp : -INFINITY;
    } else {
        o[3 + 2 * j] = -INFINITY;
    }
}

// row `row`: the chunks merged in order, then the top entries among their candidates
template<bool top64>
__device__ void merge_stage(const float* __restrict__ logits, int64_t ld, int n_vocab, const int32_t* __restrict__ picks, int top,
                            float* __restrict__ out, const float* __restrict__ scratch, int row, int tid) {
    __shared__ float s_v[kWarps];
    __shared__ int s_i[kWarps];
    __shared__ double s_lse;
    __shared__ double s_inf_lp;
    __shared__ double s_c[(kMaxVocab + kLogprobChunk - 1) / kLogprobChunk];
    const int nc = row_logprobs_chunks(n_vocab);
    const float* parts = scratch + (size_t) row * nc * kPart;
    float* o = out + (size_t) row * kLogprobStride;
    float bv = -INFINITY;
    int bi = 0;
    for (int c = tid; c < nc; c += kThreads) bv = fmaxf(bv, parts[(size_t) c * kPart]);
    block_best(bv, bi, s_v, s_i, tid);   // (the max; the ids are not read)
    const float mx = bv;
    for (int c = tid; c < nc; c += kThreads) {   // each chunk's sum rescaled to the row's max, one thread a chunk
        const float cmx = parts[(size_t) c * kPart];
        const double csum = reinterpret_cast<const double*>(parts + (size_t) c * kPart)[1];
        if (isfinite(mx)) {
            s_c[c] = isfinite(cmx) ? csum * exp((double) cmx - (double) mx) : 0.0;
        } else if (mx > 0.0f) {
            s_c[c] = cmx == mx ? csum : 0.0;
        } else {
            s_c[c] = 0.0;
        }
    }
    __syncthreads();
    if (tid == 0) {
        double sum = 0.0;
        for (int c = 0; c < nc; ++c) sum += s_c[c];   // in chunk order
        const double lse = isfinite(mx) ? ((double) mx + log(sum)) : (mx > 0.0f ? (double) INFINITY : (double) -INFINITY);
        const double inf_lp = (mx > 0.0f && sum > 0.0) ? (sum > 1.0 ? -log(sum) : 0.0) : (double) -INFINITY;
        s_lse = lse;
        s_inf_lp = inf_lp;
        const int pick = picks[row];
        if (pick >= 0 && pick < n_vocab) {
            const float lp = logits[(size_t) row * (size_t) ld + pick];
            if (isfinite(mx)) o[0] = (float) ((double) lp - lse);
            else if (mx > 0.0f) o[0] = lp == mx ? (float) inf_lp : -INFINITY;
            else o[0] = -INFINITY;
        } else {
            o[0] = -INFINITY;
        }
        o[1] = (float) lse;
    }
    __syncthreads();
    const double lse = s_lse;
    const double inf_lp = s_inf_lp;
    if constexpr (top64) {
        __shared__ Cand lists[kWarps][64];
        const int warp = tid >> 5, lane = tid & 31;
        Warp64 local{missing(), missing()};
        if (warp < nc) local = load64(parts + warp * kPart, lane);
        for (int c = warp + kWarps; c < nc; c += kWarps)
            local = merge64(local, load64(parts + c * kPart, lane));
        const Warp64 best = block_top64(local, lists, tid);
        if (warp == 0) {
            store_cand(o, lane, best.lo, n_vocab, mx, lse, inf_lp);
            store_cand(o, lane + 32, best.hi, n_vocab, mx, lse, inf_lp);
        }
        return;
    }
    const int nk = nc * top;   // candidates: `top` per chunk (a short last chunk pads with -inf)
    float pv = INFINITY;
    int pi = -1;
    for (int j = 0; j < top; ++j) {
        bv = -INFINITY;
        bi = 0x7fffffff;
        for (int k = tid; k < nk; k += kThreads) {
            const float* part = parts + (size_t) (k / top) * kPart;
            const int id = reinterpret_cast<const int*>(part)[4 + k % top];
            const float v = part[4 + kLogprobMaxTop + k % top];
            if (id < n_vocab && after(v, id, pv, pi) && better(v, id, bv, bi)) { bv = v; bi = id; }
        }
        block_best(bv, bi, s_v, s_i, tid);
        if (tid == 0) store_cand(o, j, {bv, bi}, n_vocab, mx, lse, inf_lp);
        pv = bv;
        pi = bi;
    }
}

template<bool top64>
__global__ void __launch_bounds__(kThreads) chunk_kernel(const float* __restrict__ logits, int64_t ld, int n_vocab, int top,
                                                         float* __restrict__ scratch) {
    chunk_stage<top64>(logits, ld, n_vocab, top, scratch, (int) blockIdx.x, (int) blockIdx.y, (int) threadIdx.x);
}

template<bool top64>
__global__ void __launch_bounds__(kThreads) merge_kernel(const float* __restrict__ logits, int64_t ld, int n_vocab,
                                                         const int32_t* __restrict__ picks, int top,
                                                         float* __restrict__ out, const float* __restrict__ scratch) {
    merge_stage<top64>(logits, ld, n_vocab, picks, top, out, scratch, (int) blockIdx.x, (int) threadIdx.x);
}

}  // namespace

void row_logprobs(const float* logits, int n_rows, int n_vocab, const int32_t* picks, int top, float* out, float* scratch,
                  void* stream, int64_t ld) {
    if (ld == 0) ld = n_vocab;
    if (n_rows <= 0 || n_vocab <= 0 || n_vocab > kMaxVocab) return;
    top = top < 0 ? 0 : top > kLogprobMaxTop ? kLogprobMaxTop : top;
    const cudaStream_t st = (cudaStream_t) stream;
    const dim3 grid(row_logprobs_chunks(n_vocab), n_rows);
    if (top == 64) {
        chunk_kernel<true><<<grid, kThreads, 0, st>>>(logits, ld, n_vocab, top, scratch);
        merge_kernel<true><<<n_rows, kThreads, 0, st>>>(logits, ld, n_vocab, picks, top, out, scratch);
    } else {
        chunk_kernel<false><<<grid, kThreads, 0, st>>>(logits, ld, n_vocab, top, scratch);
        merge_kernel<false><<<n_rows, kThreads, 0, st>>>(logits, ld, n_vocab, picks, top, out, scratch);
    }
}

}  // namespace basalt::kernels
