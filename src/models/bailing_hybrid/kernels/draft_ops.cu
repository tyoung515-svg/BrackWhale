#include "models/bailing_hybrid/kernels/draft_ops.hpp"
#include "models/bailing_hybrid/meta.hpp"

#include "basalt/kernels/fp8_tma/common.cuh"
#include "basalt/kernels/pdl.hpp"

#include <algorithm>
#include <stdexcept>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace basalt::models::bailing_hybrid {
namespace {

namespace bk = basalt::kernels;
namespace tc = basalt::kernels::fp8_tma;

constexpr int kBoundary = 256, kMixer = 128;
constexpr int kThreads = 256, kWarps = kThreads / 32;
constexpr int kDotWarps = 4, kDonorCols = 16;

__device__ __forceinline__ float widen(float x) { return x; }
__device__ __forceinline__ float widen(uint16_t x) { return __bfloat162float(__ushort_as_bfloat16(x)); }

template<class W>
__device__ __forceinline__ float dot(const float* x, const W* w, int width) {
    float sum = 0.f;
#pragma unroll 4
    for (int i = threadIdx.x & 31; i < width; i += 32) sum = fmaf(x[i], widen(w[i]), sum);
    return tc::warp_sum(sum);
}

struct Branch {
    const float *down, *up, *gate;
};

struct Slots {
    const float* pre;
    const uint16_t* embed;
    const float *mask, *slot;
    Branch anchor, boundary, mixer;
    const float *donor_up, *donor_g, *projection;
    const int32_t* ids;
    const float* probs;
    const int32_t *hit, *hint;
    float *out, *wide, *low, *donor;
    int count, hidden, vocab, top;
    float eps;

    __device__ bool has_donor(int j) const { return top > 0 && hit && hit[j] != 0; }
    __device__ bool has_lookup(int j) const { return hint && hint[j] >= 0 && hint[j] < vocab; }
};

// Reproduce the BF16 embedding table on demand. Round each projected token
// before averaging, since the probabilities multiply the stored table entries.
__device__ void donor_columns(Slots a, int j, int tile) {
    if (!a.has_donor(j)) return;
    constexpr int groups = kThreads / kDonorCols;
    const int col = threadIdx.x % kDonorCols, group = threadIdx.x / kDonorCols, c = tile * kDonorCols + col;
    __shared__ float partial[groups][kDonorCols];
    // Reuse each projection coefficient for a tile of donor embeddings.
    constexpr int batch = kDraftDonorK;
    float avg = 0.f;
    for (int start = 0; start < a.top; start += batch) {
        const uint16_t* embeddings[batch];
        bool valid[batch];
#pragma unroll
        for (int k = 0; k < batch; ++k) {
            const int id = start + k < a.top ? a.ids[j * a.top + start + k] : -1;
            valid[k] = id >= 0 && id < a.vocab;
            embeddings[k] = a.embed + (size_t) (valid[k] ? id : 0) * a.hidden;
        }
        float sum[batch] = {};
#pragma unroll 4
        for (int d = group; d < a.hidden; d += groups) {
            const float p = a.projection[d * kBoundary + c];
#pragma unroll
            for (int k = 0; k < batch; ++k) sum[k] = fmaf(widen(embeddings[k][d]), p, sum[k]);
        }
#pragma unroll
        for (int k = 0; k < batch; ++k) {
            if (!valid[k]) continue;
            partial[group][col] = sum[k];
            __syncthreads();
            if (!group) {
                float v = 0.f;
#pragma unroll
                for (int r = 0; r < groups; ++r) v += partial[r][col];
                avg = fmaf(a.probs[j * a.top + start + k], __bfloat162float(__float2bfloat16_rn(v)), avg);
            }
            __syncthreads();
        }
    }
    if (!group) a.donor[j * kBoundary + c] = avg;
}

__global__ void donor_kernel(Slots a) { donor_columns(a, blockIdx.y, blockIdx.x); }

template<class T>
__device__ void normalize(const T* src, float* dst, int width, float eps) {
    __shared__ float sums[kWarps], inv;
    float ss = 0.f;
    for (int d = threadIdx.x; d < width; d += kThreads) {
        const float v = widen(src[d]);
        ss = fmaf(v, v, ss);
    }
    ss = tc::block_reduce_sum<kThreads>(ss, sums);
    if (!threadIdx.x) inv = rsqrtf(ss / width + eps);
    __syncthreads();
    for (int d = threadIdx.x; d < width; d += kThreads) dst[d] = widen(src[d]) * inv;
}

__device__ void normalize_row(Slots a, int row) {
    if (row == 0) {
        normalize(a.pre, a.wide, a.hidden, a.eps);
    } else if (row <= a.count) {
        const int j = row - 1;
        if (a.has_lookup(j))
            normalize(a.embed + (size_t) a.hint[j] * a.hidden, a.wide + row * a.hidden, a.hidden, a.eps);
    } else {
        const int j = row - 1 - a.count;
        if (!a.has_donor(j)) return;
        float* r = a.donor + j * kBoundary;
        normalize(r, r, kBoundary, a.eps);
    }
}

__global__ void normalize_kernel(Slots a) { normalize_row(a, blockIdx.x); }

// The two boundary MLPs share one normalized input. The mixer has one per hint.
__device__ void down_row(Slots a, int row, int d) {
    const bool boundary = row < 2;
    if (!boundary && !a.has_lookup(row - 2)) return;
    const int width = boundary ? kBoundary : kMixer;
    if (d >= width) return;
    const float* w = boundary ? (row ? a.boundary.down : a.anchor.down) : a.mixer.down;
    const float* x = boundary ? a.wide : a.wide + (row - 1) * a.hidden;
    float* low = boundary ? a.low + row * kBoundary : a.low + 2 * kBoundary + (row - 2) * kMixer;
    const float sum = dot(x, w + d * a.hidden, a.hidden);
    if (!(threadIdx.x & 31)) low[d] = boundary ? tc::silu(sum) : sum;
}

__global__ void down_kernel(Slots a) {
    down_row(a, blockIdx.y, blockIdx.x * kDotWarps + (threadIdx.x >> 5));
}

// The normalized inputs are dead. Reuse wide for the two boundary deltas,
// B mixer outputs (gated after RMS matching), and B gated donor deltas.
__device__ void up_row(Slots a, int row, int d) {
    if (d >= a.hidden) return;
    const float *x, *w, *gate;
    int width = kBoundary;
    if (row < 2) {
        const Branch b = row ? a.boundary : a.anchor;
        x = a.low + row * kBoundary;
        w = b.up;
        gate = b.gate;
    } else if (row < 2 + a.count) {
        const int j = row - 2;
        if (!a.has_lookup(j)) return;
        x = a.low + 2 * kBoundary + j * kMixer;
        w = a.mixer.up;
        gate = nullptr;
        width = kMixer;
    } else {
        const int j = row - 2 - a.count;
        if (!a.has_donor(j)) return;
        x = a.donor + j * kBoundary;
        w = a.donor_up;
        gate = a.donor_g;
    }
    const float sum = dot(x, w + d * width, width);
    if (!(threadIdx.x & 31)) a.wide[row * a.hidden + d] = gate ? tanhf(gate[d]) * sum : sum;
}

__global__ void up_kernel(Slots a) {
    up_row(a, blockIdx.y, blockIdx.x * kDotWarps + (threadIdx.x >> 5));
}

__device__ void mix_row(Slots a, int j) {
    const int tid = threadIdx.x;
    const bool donor = a.has_donor(j), lookup = a.has_lookup(j);
    const float* delta = a.wide + (j != 0) * a.hidden;
    const float* y = a.wide + (2 + j) * a.hidden;
    float* hm = a.out + j * a.hidden;
    float xx = 0.f, yy = 0.f;
    for (int d = tid; d < a.hidden; d += kThreads) {
        float v = a.mask[d] + a.slot[j * a.hidden + d] + delta[d];
        if (donor) v += y[a.count * a.hidden + d];
        hm[d] = v;
        if (lookup) {
            xx = fmaf(v, v, xx);
            yy = fmaf(y[d], y[d], yy);
        }
    }
    if (!lookup) return;

    __shared__ float xs[kWarps], ys[kWarps], scale;
    xx = tc::block_reduce_sum<kThreads>(xx, xs);
    yy = tc::block_reduce_sum<kThreads>(yy, ys);
    // Only the denominator has epsilon. Zero hidden states stay zero.
    if (!tid) scale = sqrtf(xx / a.hidden) * rsqrtf(yy / a.hidden + a.eps);
    __syncthreads();
    for (int d = tid; d < a.hidden; d += kThreads) hm[d] += tanhf(a.mixer.gate[d]) * (y[d] * scale);
}

__global__ void mix_kernel(Slots a) { mix_row(a, blockIdx.x); }

static_assert(kDraftBlock == 8 && kDraftRank == 64);

struct Projections {
    LoraProjection p[kMaxLoraProjections];
};

// One block shares an A row across the slots. Four adjacent lanes of the
// scalar dot live in one thread. Reduce offsets 16, 8, 4, then 2 and 1.
__device__ void lora_down(const float* x, const uint16_t* a, float* tmp, int in, int col) {
    __shared__ __align__(16) uint16_t weights[kInner];
    for (int i = threadIdx.x; i < in / 8; i += blockDim.x)
        reinterpret_cast<uint4*>(weights)[i] = reinterpret_cast<const uint4*>(a + col * in)[i];
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    __syncthreads();
    const int row = threadIdx.x / 8, lane = threadIdx.x % 8;
    float sum[4] = {};
#pragma unroll 8
    for (int i = lane * 4; i < in; i += 32) {
        const float4 v = *reinterpret_cast<const float4*>(x + row * in + i);
        const auto w = *reinterpret_cast<const tc::Bf16PairPack<2>*>(weights + i);
        const float2 lo = __bfloat1622float2(w.pair[0]), hi = __bfloat1622float2(w.pair[1]);
        sum[0] = fmaf(v.x, lo.x, sum[0]);
        sum[1] = fmaf(v.y, lo.y, sum[1]);
        sum[2] = fmaf(v.z, hi.x, sum[2]);
        sum[3] = fmaf(v.w, hi.y, sum[3]);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) sum[j] = tc::warp_sum<8>(sum[j]);
    if (!lane) tmp[row * kDraftRank + col] = (sum[0] + sum[2]) + (sum[1] + sum[3]);
}

__global__ void lora_down_kernel(const float* x, Projections batch, float* tmp, int in) {
    const int m = blockIdx.y;
    lora_down(x, batch.p[m].a, tmp + m * kDraftBlock * kDraftRank, in, blockIdx.x);
}

// Eight lanes share one B row across all slots. Adjacent lanes exchange
// four weights so each owns matching elements from the two halves.
__device__ void lora_up(const float* tmp, LoraProjection p, int col) {
    if (col >= p.out) return;
    const int lane = threadIdx.x % 8;
    const auto* b = reinterpret_cast<const uint4*>(p.b + col * kDraftRank);
    const auto w = b[lane / 2 + (lane % 2) * 4];
    const bool odd = lane & 1;
    const unsigned x = __shfl_xor_sync(tc::kFullWarpMask, odd ? w.x : w.z, 1);
    const unsigned y = __shfl_xor_sync(tc::kFullWarpMask, odd ? w.y : w.w, 1);
    const uint2 lo = odd ? make_uint2(x, y) : make_uint2(w.x, w.y);
    const uint2 hi = odd ? make_uint2(w.z, w.w) : make_uint2(x, y);
    const auto& a = reinterpret_cast<const tc::Bf16PairPack<2>&>(lo);
    const auto& c = reinterpret_cast<const tc::Bf16PairPack<2>&>(hi);
    const float2 a0 = __bfloat1622float2(a.pair[0]), a1 = __bfloat1622float2(a.pair[1]);
    const float2 c0 = __bfloat1622float2(c.pair[0]), c1 = __bfloat1622float2(c.pair[1]);
    bk::pdl_wait();
    bk::pdl_launch_dependents();
#pragma unroll
    for (int row = 0; row < kDraftBlock; ++row) {
        const auto* v = reinterpret_cast<const float4*>(tmp + row * kDraftRank + lane * 4);
        const float4 l = v[0], h = v[8];
        const float s0 = tc::warp_sum<8>(fmaf(h.x, c0.x, l.x * a0.x));
        const float s1 = tc::warp_sum<8>(fmaf(h.y, c0.y, l.y * a0.y));
        const float s2 = tc::warp_sum<8>(fmaf(h.z, c1.x, l.z * a1.x));
        const float s3 = tc::warp_sum<8>(fmaf(h.w, c1.y, l.w * a1.y));
        if (!lane) p.y[row * p.out + col] += (s0 + s2) + (s1 + s3);
    }
}

__global__ void lora_up_kernel(const float* tmp, Projections batch) {
    const int m = blockIdx.y;
    lora_up(tmp + m * kDraftBlock * kDraftRank, batch.p[m], (blockIdx.x * blockDim.x + threadIdx.x) / 8);
}

__device__ void swiglu(float* gate, const float* up, uint16_t* packed, int n, int i) {
    if (i >= n) return;
    const float v = tc::silu(gate[i]) * up[i];
    gate[i] = v;
    packed[i] = __bfloat16_as_ushort(__float2bfloat16_rn(v));
}

__global__ void swiglu_kernel(float* gate, const float* up, uint16_t* packed, int n) {
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    swiglu(gate, up, packed, n, blockIdx.x * blockDim.x + threadIdx.x);
}

__device__ void route_column(const int32_t* ids, const float* weights, const unsigned long long* experts,
                             int rows, int top, unsigned long long* ptr, int32_t* start, int32_t* groups,
                             int32_t* dst, int32_t* tok, float* repeated, int i) {
    if (i == 0) *groups = top;
    if (i <= top) start[i] = i * rows;
    if (i < top) ptr[i] = experts[ids[i]];
    if (i < rows * top) {
        const int row = i / top, k = i % top, entry = k * rows + row;
        tok[entry] = row;
        dst[entry] = i;
        repeated[i] = weights[k];
    }
}

__global__ void route_kernel(const int32_t* ids, const float* weights, const unsigned long long* experts,
                             int rows, int top, unsigned long long* ptr, int32_t* start, int32_t* groups,
                             int32_t* dst, int32_t* tok, float* repeated) {
    route_column(ids, weights, experts, rows, top, ptr, start, groups, dst, tok, repeated, threadIdx.x);
}

__device__ void gather_fp8_row(const uint4* src, const float* scales, const uint16_t* bf16, const int32_t* ids,
                               uint4* dst, float* dst_scales, uint16_t* dst_bf16, int width, int row) {
    const int id = ids[row];
    for (int i = threadIdx.x; i < width; i += blockDim.x)
        dst[(size_t) row * width + i] = src[(size_t) id * width + i];
    if (!threadIdx.x) {
        dst_scales[row] = scales[id];
        dst_bf16[row] = bf16[id];
    }
}

__global__ void gather_fp8_kernel(const uint4* src, const float* scales, const uint16_t* bf16, const int32_t* ids,
                                  uint4* dst, float* dst_scales, uint16_t* dst_bf16, int width) {
    gather_fp8_row(src, scales, bf16, ids, dst, dst_scales, dst_bf16, width, blockIdx.x);
}

constexpr int kArgWarps = 32;

struct ArgPartials {
    float maxima[kArgWarps];
    int winners[kArgWarps];
    float sums[kArgWarps];
};

__device__ void argmax_part(const float* x, int vocab, ArgPartials& work, int part) {
    const int tid = threadIdx.x;
    float best = -INFINITY;
    int id = vocab;
#pragma unroll 4
    for (int i = part * kThreads + tid; i < vocab; i += kArgWarps * kThreads) {
        if (x[i] > best || (x[i] == best && id == vocab)) {
            best = x[i];
            id = i;
        }
    }
    const float peak = tc::block_max_broadcast<kThreads>(best);
    __shared__ int warp_ids[kWarps];
    id = __reduce_min_sync(tc::kFullWarpMask, best == peak ? id : vocab);
    if (!(tid & 31)) warp_ids[tid >> 5] = id;
    __syncthreads();
    if (tid < 32) {
        const int winner = __reduce_min_sync(tc::kFullWarpMask, tid < kWarps ? warp_ids[tid] : vocab);
        if (!tid) {
            work.maxima[part] = peak;
            work.winners[part] = winner;
        }
    }
}

__global__ void argmax_kernel(const float* logits, int vocab, ArgPartials* work) {
    argmax_part(logits + (size_t) blockIdx.y * vocab, vocab, work[blockIdx.y], blockIdx.x);
}

// A warp owns the same 32 strided sums irrespective of its block.
__device__ void probability_part(const float* x, int vocab, ArgPartials& work, int32_t* ids,
                                 const int32_t* vocab_map, int warp) {
    const int lane = threadIdx.x & 31;
    const float best = work.maxima[lane];
    const float peak = tc::warp_max(best);
    if (warp == 0) {
        const int id = work.winners[lane];
        const int winner = __reduce_min_sync(tc::kFullWarpMask, best == peak ? id : vocab);
        if (!lane) *ids = vocab_map && winner < vocab ? vocab_map[winner] : winner;
    }
    float sum = 0.f;
#pragma unroll 8
    for (int i = warp * 32 + lane; i < vocab; i += kArgWarps * 32) sum += expf(x[i] - peak);
    sum = tc::warp_reduce_sum(sum);
    if (!lane) work.sums[warp] = sum;
}

__global__ void probability_kernel(const float* logits, int vocab, ArgPartials* work, int32_t* ids,
                                   const int32_t* vocab_map) {
    probability_part(logits + (size_t) blockIdx.y * vocab, vocab, work[blockIdx.y], ids + blockIdx.y, vocab_map, blockIdx.x);
}

__device__ void finish_probability(const ArgPartials& work, float* conf) {
    const float sum = tc::warp_reduce_sum(work.sums[threadIdx.x]);
    if (!threadIdx.x) *conf = 1.f / sum;
}

__global__ void finish_kernel(const ArgPartials* work, float* conf) {
    finish_probability(work[blockIdx.x], conf + blockIdx.x);
}

template<bool Add>
__device__ void transfer(const float* a, const float* b, float* dst, int64_t split, int64_t count, int64_t i) {
    if (i >= count) return;
    if constexpr (Add) dst[i] += a[i];
    else dst[i] = i < split ? a[i] : b[i - split];
}

template<bool Add>
__global__ void transfer_kernel(const float* a, const float* b, float* dst, int64_t split, int64_t count) {
    transfer<Add>(a, b, dst, split, count, (int64_t) blockIdx.x * blockDim.x + threadIdx.x);
}

}  // namespace

std::size_t draft_init_workspace_floats(int B, int hidden) {
    if (B <= 0 || hidden <= 0) return 0;
    return (2 + 2 * (size_t) B) * hidden + 2 * kBoundary + (size_t) B * (kMixer + kBoundary);
}

void draft_init_slots(const float* h_pre, const uint16_t* embed, const float* mask_embed, const float* slot_embed,
                      const float* dmtp_down, const float* dmtp_up, const float* dmtp_g, const float* bnd_down,
                      const float* bnd_up, const float* bnd_g, const float* mixer_v, const float* mixer_u,
                      const float* mixer_g, const float* donor_up, const float* donor_g, const float* p_256,
                      const int32_t* donor_ids, const float* donor_probs, const int32_t* donor_hit,
                      const int32_t* lookup_hint, float* hm_out, float* work, int B, int hidden, int vocab,
                      int donor_k, float eps, void* stream) {
    if (B <= 0 || hidden <= 0) return;
    float* low = work + (2 + 2 * B) * hidden;
    float* donor = low + 2 * kBoundary + B * kMixer;
    const Slots a{h_pre, embed, mask_embed, slot_embed, {dmtp_down, dmtp_up, dmtp_g}, {bnd_down, bnd_up, bnd_g},
                  {mixer_v, mixer_u, mixer_g}, donor_up, donor_g, p_256, donor_ids, donor_probs, donor_hit,
                  lookup_hint, hm_out, work, low, donor, B, hidden, vocab, donor_k, eps};
    const cudaStream_t s = (cudaStream_t) stream;
    if (donor_k > 0 && donor_hit) donor_kernel<<<dim3(kBoundary / kDonorCols, B), kThreads, 0, s>>>(a);
    normalize_kernel<<<1 + 2 * B, kThreads, 0, s>>>(a);
    down_kernel<<<dim3(kBoundary / kDotWarps, 2 + B), 32 * kDotWarps, 0, s>>>(a);
    up_kernel<<<dim3((hidden + kDotWarps - 1) / kDotWarps, 2 + 2 * B), 32 * kDotWarps, 0, s>>>(a);
    mix_kernel<<<B, kThreads, 0, s>>>(a);
}

void lora_add_multi_bf16(const float* x, int in, std::initializer_list<LoraProjection> projections,
                         float* tmp, void* stream) {
    if (!projections.size()) return;
    if (projections.size() > kMaxLoraProjections || in <= 0 || in > kInner || in % 32)
        throw std::invalid_argument("invalid draft LoRA shape");
    Projections batch{};
    int count = 0, out = 0;
    for (const auto& p : projections) {
        if (p.out <= 0 || p.out % 16) throw std::invalid_argument("invalid draft LoRA width");
        batch.p[count++] = p;
        out = std::max(out, p.out);
    }
    const cudaStream_t s = (cudaStream_t) stream;
    bk::launch_pdl(lora_down_kernel, dim3(kDraftRank, count), dim3(kDraftBlock * 8), 0, s, x, batch, tmp, in);
    bk::launch_pdl(lora_up_kernel, dim3(out / 16, count), dim3(128), 0, s, static_cast<const float*>(tmp), batch);
}

void draft_swiglu(float* gate, const float* up, uint16_t* packed, int count, void* stream) {
    bk::launch_pdl(swiglu_kernel, dim3((count + kThreads - 1) / kThreads), dim3(kThreads), 0,
                   (cudaStream_t) stream, gate, up, packed, count);
}

void draft_route(const int32_t* ids, const float* weights, const unsigned long long* experts, int rows, int top,
                 unsigned long long* ptr, int32_t* start, int32_t* groups, int32_t* dst, int32_t* tok,
                 float* repeated, void* stream) {
    static_assert(kDecodeMax * kTop <= 128);
    route_kernel<<<1, 128, 0, (cudaStream_t) stream>>>(ids, weights, experts, rows, top, ptr, start, groups,
                                                      dst, tok, repeated);
}

void gather_fp8_rows(const uint8_t* src_codes, const float* src_scales, const uint16_t* src_scales_bf16,
                     const int32_t* ids, uint8_t* dst_codes, float* dst_scales, uint16_t* dst_scales_bf16,
                     int n_rows, int cols, void* stream) {
    if (n_rows <= 0) return;
    if (cols <= 0 || cols % 16) throw std::invalid_argument("invalid draft head width");
    gather_fp8_kernel<<<n_rows, kHidden / 16, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<const uint4*>(src_codes), src_scales, src_scales_bf16, ids,
        reinterpret_cast<uint4*>(dst_codes), dst_scales, dst_scales_bf16, cols / 16);
}

void draft_argmax_prob(const float* logits, int rows, int vocab, int32_t* out_ids, float* out_conf,
                       void* scratch, void* stream, const int32_t* vocab_map) {
    static_assert(sizeof(ArgPartials) == 96 * sizeof(float));
    auto* work = static_cast<ArgPartials*>(scratch);
    if (rows <= 0 || vocab <= 0) return;
    const cudaStream_t s = (cudaStream_t) stream;
    const dim3 grid(kArgWarps, rows);
    argmax_kernel<<<grid, kThreads, 0, s>>>(logits, vocab, work);
    probability_kernel<<<grid, 32, 0, s>>>(logits, vocab, work, out_ids, vocab_map);
    finish_kernel<<<rows, 32, 0, s>>>(work, out_conf);
}

void copy_f32(const float* src, float* dst, int64_t count, void* stream) {
    if (count <= 0) return;
    transfer_kernel<false><<<(count + kThreads - 1) / kThreads, kThreads, 0, (cudaStream_t) stream>>>(
        src, nullptr, dst, count, count);
}

void slice_add_f32(float* dst, const float* src, int64_t count, void* stream) {
    if (count <= 0) return;
    transfer_kernel<true><<<(count + kThreads - 1) / kThreads, kThreads, 0, (cudaStream_t) stream>>>(
        src, nullptr, dst, count, count);
}

void concat_rows_f32(const float* a, int r0, const float* b, int r1, int cols, float* dst, void* stream) {
    const int64_t split = (int64_t) r0 * cols, count = split + (int64_t) r1 * cols;
    if (count <= 0) return;
    transfer_kernel<false><<<(count + kThreads - 1) / kThreads, kThreads, 0, (cudaStream_t) stream>>>(
        a, b, dst, split, count);
}

}  // namespace basalt::models::bailing_hybrid
