#include <cstddef>

#include "models/bailing_hybrid/kernels/mla.hpp"

#include "basalt/kernels/fp8_tma/common.cuh"
#include "basalt/kernels/kv_fp4.cuh"
#include "basalt/kernels/mma_f16.cuh"
#include "basalt/kernels/mqa_chunk.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace basalt::models::bailing_hybrid {
namespace {

namespace tc = basalt::kernels::fp8_tma;
namespace mma = basalt::kernels::mma_f16;
namespace mqa = basalt::kernels::mqa;

static_assert(kRank == mqa::kLatent);
constexpr int kWidth = kRank + kRope;
constexpr unsigned kMask = 0xffffffffu;

struct alignas(16) Nvfp4Row {
    uint8_t codes[kRank / 2];
    uint8_t scales[kRank / 16];
    uint16_t rope[kRope];
    float global;
    uint32_t padding[3];
};
static_assert(sizeof(Nvfp4Row) == kKvNvfp4RowBytes && offsetof(Nvfp4Row, scales) == 256 &&
              offsetof(Nvfp4Row, rope) == 288 && offsetof(Nvfp4Row, global) == 416);

template<int Lanes>
__device__ __forceinline__ float butterflies(float x, int lane) {
#pragma unroll
    for (int step = 1; step < Lanes; step <<= 1) {
        const float y = __shfl_xor_sync(kMask, x, step);
        x = (lane & step) ? y - x : x + y;
    }
    return x;
}

__device__ __forceinline__ float fwht16_lane(float x, int lane) {
    return butterflies<16>(x, lane) * 0.25f;
}

// Adjacent pairs put the first butterfly inside a lane. Merge uses eight
// lanes per block, MMA uses four with a second pair eight columns away.
template<int Lanes>
__device__ __forceinline__ float2 pair_butterflies(float2 v, int lane) {
    return make_float2(butterflies<Lanes>(v.x + v.y, lane), butterflies<Lanes>(v.x - v.y, lane));
}

__device__ __forceinline__ void fwht16_mma(float2& lo, float2& hi, int lane) {
    const float2 a = pair_butterflies<4>(lo, lane), b = pair_butterflies<4>(hi, lane);
    lo = make_float2((a.x + b.x) * 0.25f, (a.y + b.y) * 0.25f);
    hi = make_float2((a.x - b.x) * 0.25f, (a.y - b.y) * 0.25f);
}

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int i = 16; i; i >>= 1) x += __shfl_xor_sync(kMask, x, i);
    return x;
}

__device__ __forceinline__ float warp_max(float x) {
#pragma unroll
    for (int i = 16; i; i >>= 1) x = fmaxf(x, __shfl_xor_sync(kMask, x, i));
    return x;
}

struct Position {
    const int32_t* device;
    int host, capacity;
    __device__ int at(int t) const { return (device ? *device : host) + t; }
};

struct Prepare {
    const float *q, *kv, *w;
    void* cache;
    float *scales, *nope, *rope;
    Position pos;
    int heads, rank, nq, nr;
    float eps, theta;
    int mode;
    const int32_t* tree_depth = nullptr;
};

__device__ void rotate(const float* x, float* dst, int i, int n, int pos, float theta) {
    const float freq = powf(theta, -2.f * i / n);
    float s, c;
    sincosf(pos * freq, &s, &c);
    const float x1 = x[2 * i], x2 = x[2 * i + 1];
    dst[i] = x1 * c - x2 * s;
    dst[i + n / 2] = x2 * c + x1 * s;
}

constexpr int kPrepThreads = 256;

template<bool Max>
__device__ float reduce_block(float x) {
    __shared__ float partial[kPrepThreads / 32];
    x = Max ? warp_max(x) : warp_sum(x);
    if ((threadIdx.x & 31) == 0) partial[threadIdx.x >> 5] = x;
    __syncthreads();
    float y = 0.f;
#pragma unroll
    for (int j = 0; j < kPrepThreads / 32; ++j)
        y = Max ? fmaxf(y, partial[j]) : y + partial[j];
    return y;
}

__device__ void pack_nvfp4(Nvfp4Row& row, const float* values, int i) {
    static_assert(kRank == 2 * kPrepThreads);
    const float x = fwht16_lane(values[i], i);
    const float y = fwht16_lane(values[i + kPrepThreads], i);
    const float peak = reduce_block<true>(fmaxf(fabsf(x), fabsf(y)));
    const float global = peak / (448.f * 6.f);
    if (!i) {
        row.global = global;
        row.padding[0] = row.padding[1] = row.padding[2] = 0;
    }
    if (i < kRope) row.rope[i] = __half_as_ushort(__float2half_rn(values[kRank + i]));
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const float v = j ? y : x;
        const int d = i + j * kPrepThreads;
        const float amax = kernels::kv4_amax16(v);
        const float target = global > 0.f ? amax / (6.f * global) : 0.f;
        const uint32_t code = kernels::kv4_e4m3_code(fminf(fmaxf(target, 0.f), 448.f));
        if (!(i & 15)) row.scales[d / 16] = code;
        const float scale = kernels::kv4_e4m3_value(code) * global;
        const uint32_t nib = scale > 0.f ? kernels::kv4_group_code(v, scale) : 0;
        const uint32_t other = __shfl_xor_sync(kMask, nib, 1);
        if (!(i & 1)) row.codes[d / 2] = nib | (other << 4);
    }
}

template<bool Draft>
__device__ void prepare(Prepare a, int t, int h, float* latent, float* key) {
    const int i = threadIdx.x;
    const int cell = a.pos.at(t + int(Draft));
    const int rpos = (!Draft && a.tree_depth) ? a.pos.at(a.tree_depth[t]) : cell;
    if (!Draft && (cell < 0 || cell >= a.pos.capacity)) return;
    if (h < a.heads) {
        if (!a.nope && !a.rope) return;
        const size_t row = (size_t) t * a.heads + h;
        const float* q = a.q + row * (a.nq + a.nr);
        if (a.nope)
            for (int d = i; d < a.nq; d += kPrepThreads) a.nope[row * a.nq + d] = q[d];
        if (a.rope && i < a.nr / 2) rotate(q + a.nq, a.rope + row * a.nr, i, a.nr, rpos, a.theta);
        return;
    }

    const int width = a.rank + a.nr;
    const float* kv = a.kv + (size_t) t * width;
    __shared__ float values[kWidth];
    float ss = 0.f;
    for (int d = i; d < a.rank; d += kPrepThreads) ss = fmaf(kv[d], kv[d], ss);
    const float inv = rsqrtf(reduce_block<false>(ss) / a.rank + a.eps);
    float* norm = Draft ? latent + (size_t) t * a.rank : values;
    float* rope = Draft ? key + (size_t) t * a.nr : values + a.rank;
    for (int d = i; d < a.rank; d += kPrepThreads) norm[d] = kv[d] * inv * a.w[d];
    if (i < a.nr / 2) rotate(kv + a.rank, rope, i, a.nr, rpos, a.theta);
    if constexpr (Draft) return;
    __syncthreads();

    if (a.mode == kKvModeNvfp4) {
        pack_nvfp4(static_cast<Nvfp4Row*>(a.cache)[cell], values, i);
        return;
    }
    float scale = 1.f;
    if (a.mode == kKvModeFp8 && a.scales) {
        float peak = 0.f;
        for (int d = i; d < width; d += kPrepThreads) peak = fmaxf(peak, fabsf(values[d]));
        scale = reduce_block<true>(peak) / 448.f;
        if (i == 0) a.scales[cell] = scale;
    }
    for (int d = i; d < width; d += kPrepThreads) {
        const size_t dst = (size_t) cell * width + d;
        if (a.mode == kKvModeFp8) {
            const float v = scale > 0.f ? values[d] / scale : 0.f;
            static_cast<__nv_fp8_e4m3*>(a.cache)[dst] = __nv_fp8_e4m3(v);
        } else static_cast<__half*>(a.cache)[dst] = __float2half_rn(values[d]);
    }
}

// The stages index activations by the flat row t and compute position as
// origin + t. Rebase only that origin, preserving the row and split indices.
template<class Args>
__device__ void select_slot(Args& a, SlotBatch batch, int t) {
    const auto& slot = batch.rows[t];
    a.cache = slot.kv[batch.layer];
    a.scales = slot.scales[batch.layer];
    a.pos = {nullptr, slot.pos - t, a.pos.capacity};
}

__global__ void slot_prepare_kernel(Prepare a, SlotBatch batch) {
    select_slot(a, batch, blockIdx.x);
    prepare<false>(a, blockIdx.x, blockIdx.y, nullptr, nullptr);
}

__global__ void prepare_kernel(Prepare a) { prepare<false>(a, blockIdx.x, blockIdx.y, nullptr, nullptr); }

__global__ void prepare_draft_kernel(Prepare a, float* latent, float* key) {
    prepare<true>(a, blockIdx.x, blockIdx.y, latent, key);
}

__device__ void split_kv(const float* kv, float* k, float* v, int nq, int nv, size_t row) {
    const float* src = kv + row * (nq + nv);
    for (int d = threadIdx.x; d < nq; d += blockDim.x) k[row * nq + d] = src[d];
    for (int d = threadIdx.x; d < nv; d += blockDim.x) v[row * nv + d] = src[nq + d];
}

__global__ void split_kv_kernel(const float* kv, float* k, float* v, int nq, int nv) {
    split_kv(kv, k, v, nq, nv, blockIdx.x);
}

struct Projection {
    const float* x;
    const __nv_bfloat16* w;
    float* y;
    int heads, dim, rank;
};

// W_uk is stored transposed relative to the product. Four warps split its input
// dimension and read consecutive ranks, reducing their partial sums once.
__device__ void absorb(Projection a, int t, int h, int tile) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, r = tile * 32 + lane;
    const size_t row = (size_t) t * a.heads + h;
    const float* x = a.x + row * a.dim;
    const __nv_bfloat16* w = a.w + (size_t) h * a.dim * a.rank;
    __shared__ float partial[4][32];
    float sum = 0.f;
    if (r < a.rank) {
#pragma unroll 4
        for (int d = warp; d < a.dim; d += 4)
            sum = fmaf(x[d], __bfloat162float(w[d * a.rank + r]), sum);
    }
    partial[warp][lane] = sum;
    __syncthreads();
    if (!warp && r < a.rank)
        a.y[row * a.rank + r] = (partial[0][lane] + partial[1][lane]) + (partial[2][lane] + partial[3][lane]);
}

__device__ void project(Projection a, int t, int h, int d) {
    if (d >= a.dim) return;
    const int lane = threadIdx.x & 31;
    const size_t row = (size_t) t * a.heads + h;
    const float2* x = reinterpret_cast<const float2*>(a.x + row * a.rank);
    const auto* w = reinterpret_cast<const __nv_bfloat162*>(a.w + ((size_t) h * a.dim + d) * a.rank);
    float sum = 0.f;
#pragma unroll 4
    for (int i = lane; i < a.rank / 2; i += 32) {
        const float2 p = x[i], b = __bfloat1622float2(w[i]);
        sum = fmaf(p.x, b.x, sum);
        sum = fmaf(p.y, b.y, sum);
    }
    sum = warp_sum(sum);
    if (!lane) a.y[row * a.dim + d] = sum;
}

__global__ void absorb_kernel(Projection a) { absorb(a, blockIdx.x, blockIdx.y, blockIdx.z); }
__global__ void project_kernel(Projection a) { project(a, blockIdx.x, blockIdx.y, blockIdx.z * 4 + (threadIdx.x >> 5)); }

struct Attention {
    const float *q, *rope;
    const void* cache;
    const float* scales;
    Position pos;
    int heads;
    float scale;
    float* out;
    bool fixed_prefix = false;
    const uint32_t* tree_mask = nullptr;
};

struct Partials {
    float* values;  // [token, head, split, rank]
    float* stats;   // [token, head, split, {max, sum}]
    int splits;
};

// Select four FP16 high bytes from two registers. A second permutation
// broadcasts the sign bits, then interleave zero low bytes for FP16.
__device__ __forceinline__ uint2 e2m1x4(uint32_t codes) {
    const uint32_t mag = __byte_perm(0x3e3c3800u, 0x46444240u, codes & 0x7777u);
    const uint32_t sign = __byte_perm(0u, 0x80808080u, (codes >> 1) & 0x4444u);
    const uint32_t lo = __byte_perm(mag | sign, 0, 0x1404);
    const uint32_t hi = __byte_perm(mag | sign, 0, 0x3424);
    return make_uint2(lo, hi);
}

__device__ __forceinline__ void latent8(const Nvfp4Row& row, int j, float (&v)[8]) {
    const uint32_t bits = reinterpret_cast<const uint32_t*>(row.codes)[j];
    const float scale = kernels::kv4_e4m3_value(row.scales[j / 2]) * row.global;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint2 packed = e2m1x4(bits >> (16 * i));
        const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&packed.x));
        const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&packed.y));
        v[i * 4] = lo.x * scale;
        v[i * 4 + 1] = lo.y * scale;
        v[i * 4 + 2] = hi.x * scale;
        v[i * 4 + 3] = hi.y * scale;
    }
}

template<int Mode>
__device__ __forceinline__ float4 load4(Attention a, int pos, int j) {
    const size_t i = (size_t) pos * (kWidth / 4) + j;
    float2 lo, hi;
    float s = 1.f;
    if constexpr (Mode == kKvModeFp8) {
        const uint32_t bits = static_cast<const uint32_t*>(a.cache)[i];
        lo = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(bits & 0xffffu, __NV_E4M3)));
        hi = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(bits >> 16, __NV_E4M3)));
        if (a.scales) s = a.scales[pos];
    } else {
        const uint2 bits = static_cast<const uint2*>(a.cache)[i];
        lo = __half22float2(*reinterpret_cast<const __half2*>(&bits.x));
        hi = __half22float2(*reinterpret_cast<const __half2*>(&bits.y));
    }
    return make_float4(lo.x * s, lo.y * s, hi.x * s, hi.y * s);
}

// Use mqa::merge's single-head reduction order and retain the maximum and
// denominator when the masked block still has to join the distribution.
__device__ void merge_row(Partials p, int active, size_t row, float* out, bool rotated, float* m_out, float* l_out) {
    const size_t base = row * p.splits;
    const float* stats = p.stats + 2 * base;
    float m = -INFINITY, l = 0.f;
    for (int c = 0; c < active; ++c) m = fmaxf(m, stats[2 * c]);
    float2 value = {};
    for (int c = 0; c < active; ++c) {
        const float mc = stats[2 * c];
        if (mc == -INFINITY) continue;
        const float w = expf(mc - m);
        const float2 v = reinterpret_cast<const float2*>(p.values + (base + c) * kRank)[threadIdx.x];
        l = fmaf(stats[2 * c + 1], w, l);
        value.x = fmaf(v.x, w, value.x);
        value.y = fmaf(v.y, w, value.y);
    }
    if (m_out && !threadIdx.x) {
        m_out[row] = m;
        l_out[row] = l;
    }
    const float inv = l > 0.f ? 1.f / l : 0.f;
    value = make_float2(value.x * inv, value.y * inv);
    if (rotated) {
        const float2 v = pair_butterflies<8>(value, threadIdx.x);
        value = make_float2(v.x * 0.25f, v.y * 0.25f);
    }
    reinterpret_cast<float2*>(out + row * kRank)[threadIdx.x] = value;
}

__global__ void merge_kernel(Partials p, float* out, bool rotated, float* m, float* l) {
    merge_row(p, p.splits, blockIdx.x, out, rotated, m, l);
}

// Four QK slices contribute to each score. A single query splits the keys
// across two sets of warps. Multiple queries share one staged KV tile.
constexpr int kQTokens = 4, kCells = 32, kStride = kWidth + 8, kProbStride = kCells + 8;
constexpr int kSlices = 4, kSlice = kWidth / kSlices, kThreads = 32 * kQTokens * kSlices;
constexpr int kQShared = 3, kDecodeWarps = 8, kDecodeThreads = 32 * kDecodeWarps;

template<int Tokens>
struct TileStorage {
    alignas(16) uint16_t kv[kCells][kStride];
    float scores[Tokens][kSlices][kHeads][kCells];
    alignas(16) uint16_t prob[Tokens][kHeads][kProbStride];
    float alpha[Tokens][kHeads], denom[Tokens][kHeads];
};

struct QueryStorage {
    TileStorage<kQTokens> tile;
    uint4 q[kQShared][kThreads];
};
static_assert(sizeof(QueryStorage) <= 99 * 1024 && sizeof(TileStorage<1>) <= 48 * 1024);

__device__ __forceinline__ int split_span(int n, int splits) {
    const int tiles = (n + kCells - 1) / kCells;
    return ((tiles + splits - 1) / splits) * kCells;
}

__device__ __forceinline__ uint32_t pack_pair(float2 v) {
    const __half2 x = __halves2half2(mma::f32_to_h_clamped(v.x), mma::f32_to_h_clamped(v.y));
    return *reinterpret_cast<const uint32_t*>(&x);
}

template<int Mode>
__device__ __forceinline__ uint4 load8(Attention a, int pos, int j) {
    const size_t i = (size_t) pos * (kWidth / 8) + j;
    if constexpr (Mode == kKvModeNvfp4) {
        const auto& row = static_cast<const Nvfp4Row*>(a.cache)[pos];
        if (j >= kRank / 8) return reinterpret_cast<const uint4*>(row.rope)[j - kRank / 8];
        float v[8];
        latent8(row, j, v);
        return make_uint4(pack_pair({v[0], v[1]}), pack_pair({v[2], v[3]}),
                          pack_pair({v[4], v[5]}), pack_pair({v[6], v[7]}));
    } else if constexpr (Mode == kKvModeFp8) {
        const uint2 v = static_cast<const uint2*>(a.cache)[i];
        const float s = a.scales ? a.scales[pos] : 1.f;
        return make_uint4(mma::e4m3x2_to_h2_f32scale(v.x & 0xffffu, s), mma::e4m3x2_to_h2_f32scale(v.x >> 16, s),
                          mma::e4m3x2_to_h2_f32scale(v.y & 0xffffu, s), mma::e4m3x2_to_h2_f32scale(v.y >> 16, s));
    } else {
        return static_cast<const uint4*>(a.cache)[i];
    }
}

__device__ __forceinline__ uint2 scaled4(uint32_t codes, __half2 scale) {
    const uint2 v = e2m1x4(codes);
    const __half2 x = __hmul2(*reinterpret_cast<const __half2*>(&v.x), scale);
    const __half2 y = __hmul2(*reinterpret_cast<const __half2*>(&v.y), scale);
    return make_uint2(*reinterpret_cast<const uint32_t*>(&x), *reinterpret_cast<const uint32_t*>(&y));
}

__device__ __forceinline__ uint4 scaled8(uint32_t bits, __half2 scale) {
    const uint2 a = scaled4(bits, scale), b = scaled4(bits >> 16, scale);
    return make_uint4(a.x, a.y, b.x, b.y);
}

template<int Threads>
__device__ __forceinline__ void stage_nvfp4(const Nvfp4Row* rows, int count, uint16_t kv[][kStride], int tid) {
    // Each vector covers two blocks with distinct scales.
#pragma unroll 1
    for (int i = tid; i < kCells * (kRank / 32); i += Threads) {
        const int r = i / (kRank / 32), j = i % (kRank / 32);
        uint4 bits = {};
        float2 scale = {};
        if (r < count) {
            const auto& row = rows[r];
            bits = reinterpret_cast<const uint4*>(row.codes)[j];
            const uint16_t sb = reinterpret_cast<const uint16_t*>(row.scales)[j];
            scale = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(sb, __NV_E4M3)));
            scale.x *= row.global;
            scale.y *= row.global;
        }
        const __half2 x = __float2half2_rn(scale.x), y = __float2half2_rn(scale.y);
        auto* dst = reinterpret_cast<uint4*>(kv[r]) + 4 * j;
        dst[0] = scaled8(bits.x, x);
        dst[1] = scaled8(bits.y, x);
        dst[2] = scaled8(bits.z, y);
        dst[3] = scaled8(bits.w, y);
    }
#pragma unroll
    for (int i = tid; i < kCells * (kRope / 8); i += Threads) {
        const int r = i / (kRope / 8), j = i % (kRope / 8);
        reinterpret_cast<uint4*>(kv[r] + kRank)[j] =
            r < count ? reinterpret_cast<const uint4*>(rows[r].rope)[j] : make_uint4(0, 0, 0, 0);
    }
}

// Copy the next compressed tile into the score buffer while PV uses the
// expanded tile. The first barrier of the next iteration protects both.
template<int Threads>
__device__ __forceinline__ void copy_nvfp4(const Nvfp4Row* rows, int count, Nvfp4Row* dst, int tid) {
    constexpr int vectors = sizeof(Nvfp4Row) / sizeof(uint4);
#pragma unroll
    for (int i = tid; i < kCells * vectors; i += Threads) {
        const bool valid = i < count * vectors;
        tc::cp_async_zfill<16, tc::Cache::cg>(reinterpret_cast<uint4*>(dst) + i,
            reinterpret_cast<const uint4*>(rows) + (valid ? i : 0), valid ? 16 : 0);
    }
    tc::cp_commit();
}

// A signed integer reduction preserves the order of finite scores and -inf.
__device__ __forceinline__ float score_max(float score) {
    const int bits = __float_as_int(score);
    const int peak = __reduce_max_sync(kMask, bits ^ ((bits >> 31) & 0x7fffffff));
    return __int_as_float(peak ^ ((peak >> 31) & 0x7fffffff));
}

template<int Mode, bool Decode = true, int Tokens>
__device__ void absorbed(Attention a, int t0, int T, int h0, TileStorage<Tokens>& s,
                         uint4 (*shared_q)[kThreads], Partials p, int split) {
    constexpr bool single = Tokens == 1, multi = Decode && !single;
    constexpr int warps = single ? kDecodeWarps : kSlices, cols = kRank / warps;
    constexpr int threads = Tokens * warps * 32;
    constexpr int keys = kCells / (warps / kSlices), shared = Tokens == kQTokens ? kQShared : 0;
    static_assert(keys % 16 == 0 && kHeads % warps == 0);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int group = lane >> 2, pair = (lane & 3) * 2, id = lane >> 3, r8 = lane & 7;
    const int token = warp / warps, w = warp % warps, t = t0 + token;
    const int slice = w % kSlices, key0 = (w / kSlices) * keys;
    const size_t row0 = (size_t) t * a.heads + h0;
    const int last = single ? t0 : min(t0 + Tokens, T) - 1;
    const int limit = Decode ? a.pos.at(a.fixed_prefix ? 0 : last) + 1 : a.pos.host + last + 1;
    int first = 0, n = min(limit, a.pos.capacity);
    if constexpr (Decode) {
        const int span = split_span(n, p.splits);
        first = split * span;
        n = min(first + span, n);
        if (first >= n) {
            const int h = single ? tid : tid % (warps * 32);
            if ((single || t < T) && h < kHeads && h0 + h < a.heads) {
                const size_t part = (row0 + h) * p.splits + split;
                p.stats[2 * part] = -INFINITY;
                p.stats[2 * part + 1] = 0.f;
            }
            return;
        }
    }
    int end = n;
    if constexpr (!Decode) end = min(a.pos.host + t + 1, n);
    if constexpr (multi) {
        if (t >= T) end = first;
        else if (!a.fixed_prefix) end = min(a.pos.at(t) + 1, n);
    }

    uint4 q[kSlice / 16 - shared];
#pragma unroll
    for (int j = 0; j < kSlice / 16; ++j) {
        const int d = slice * kSlice + j * 16 + pair;
        uint32_t frag[4];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int h = group + 8 * i;
            const size_t row = row0 + h;
            float2 lo = {}, hi = {};
            if (t < T && h0 + h < a.heads) {
                const float* src = d < kRank ? a.q + row * kRank + d : a.rope + row * kRope + (d - kRank);
                lo = make_float2(src[0], src[1]);
                hi = make_float2(src[8], src[9]);
            }
            if constexpr (Mode == kKvModeNvfp4)
                if (d < kRank) fwht16_mma(lo, hi, lane);
            frag[i] = pack_pair(lo);
            frag[i + 2] = pack_pair(hi);
        }
        const uint4 v = make_uint4(frag[0], frag[1], frag[2], frag[3]);
        if (j < shared) shared_q[j][tid] = v;
        else q[j - shared] = v;
    }

    float acc[cols / 8][4] = {};
    float m[kHeads / warps];
#pragma unroll
    for (int i = 0; i < kHeads / warps; ++i) {
        m[i] = -INFINITY;
        if (!lane) s.denom[token][w * (kHeads / warps) + i] = 0.f;
    }
    constexpr bool pipeline = multi && Mode == kKvModeNvfp4;
    auto* packed = reinterpret_cast<Nvfp4Row*>(s.scores);
    const auto* rows = static_cast<const Nvfp4Row*>(a.cache);
    if constexpr (pipeline) {
        static_assert(sizeof(s.scores) >= kCells * sizeof(Nvfp4Row));
        copy_nvfp4<threads>(rows + first, n - first, packed, tid);
    }
    for (int base = first; base < n; base += kCells) {
        if constexpr (pipeline) {
            // A partial group has less PV work to hide the next copy.
            const int start = base + kCells;
            const int offset = tid * 128;
            if (t0 + Tokens > T && offset < min(n - start, kCells) * int(sizeof(Nvfp4Row)))
                asm volatile("prefetch.global.L2 [%0];" :: "l"(reinterpret_cast<const char*>(rows + start) + offset));
            tc::cp_wait<0>();
        }
        __syncthreads();
        if constexpr (pipeline) {
            stage_nvfp4<threads>(packed, kCells, s.kv, tid);
        } else if constexpr (Decode && Mode == kKvModeFp16) {
            constexpr int lanes = threads / kCells;
            const int r = tid / lanes;
            const bool valid = base + r < n;
            const auto* src = static_cast<const uint4*>(a.cache) + (size_t) (valid ? base + r : base) * (kWidth / 8);
#pragma unroll
            for (int j = tid % lanes; j < kWidth / 8; j += lanes)
                tc::cp_async_zfill<sizeof(uint4), tc::Cache::cg>(s.kv[r] + j * 8, src + j, valid ? sizeof(uint4) : 0);
            tc::cp_commit();
            tc::cp_wait<0>();
        } else if constexpr (Decode && Mode == kKvModeNvfp4) {
            stage_nvfp4<threads>(rows + base, n - base, s.kv, tid);
        } else {
#pragma unroll (single ? 3 : 1)
            for (int i = tid; i < kCells * (kWidth / 8); i += threads) {
                const int r = i / (kWidth / 8), j = i % (kWidth / 8);
                reinterpret_cast<uint4*>(s.kv[r])[j] =
                    base + r < n ? load8<Mode>(a, base + r, j) : make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        // Inactive warps still stage KV and reach every barrier. Skipping their
        // math also leaves empty splits at m = -inf, denom = 0.
        const bool active = !multi || base < end;
        if (active) {
            float dot[keys / 8][4] = {};
            // Limit live fragments alongside the full stripe of accumulators.
#pragma unroll (Tokens >= 5 ? 1 : kSlice / 16)
            for (int j = 0; j < kSlice / 16; ++j) {
                const uint4 v = j < shared ? shared_q[j][tid] : q[j - shared];
                const uint32_t frag[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                for (int r = 0; r < keys; r += 16) {
                    uint32_t b[4];
                    mma::ldsm4(b, s.kv[key0 + r + (id >> 1) * 8 + r8] + slice * kSlice + 16 * j + (id & 1) * 8);
                    mma::mma16816h(dot[r / 8], frag, b[0], b[1]);
                    mma::mma16816h(dot[r / 8 + 1], frag, b[2], b[3]);
                }
            }
            // Permute eight-cell groups by head to spread stores across banks.
#pragma unroll
            for (int j = 0; j < keys / 8; ++j)
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int h = group + i * 8;
                    const int col = (key0 + j * 8 + pair) ^ ((h & 3) * 8);
                    *reinterpret_cast<float2*>(&s.scores[token][slice][h][col]) =
                        make_float2(dot[j][2 * i], dot[j][2 * i + 1]);
                }
        }
        __syncthreads();

        if (active) {
#pragma unroll
            for (int i = 0; i < kHeads / warps; ++i) {
                const int h = w * (kHeads / warps) + i;
                const int col = lane ^ ((h & 3) * 8);
                const int kpos = base + lane;
                bool valid = kpos < end;
                if (valid && a.tree_mask) {
                    const int pos0 = a.pos.at(0);
                    if (kpos >= pos0) valid = ((a.tree_mask[t] >> (kpos - pos0)) & 1u) != 0;
                }
                const auto& scores = s.scores[token];
                const float dot0 = scores[0][h][col] + scores[1][h][col];
                const float dot1 = scores[2][h][col] + scores[3][h][col];
                const float score = valid ? (dot0 + dot1) * a.scale : -INFINITY;
                const float next = fmaxf(m[i], multi ? score_max(score) : warp_max(score));
                const float rescale = isfinite(next) && isfinite(m[i]) ? expf(m[i] - next) : 0.f;
                const float weight = valid ? expf(score - next) : 0.f;
                const float sum = warp_sum(weight);
                m[i] = next;
                s.prob[token][h][lane] = __half_as_ushort(__float2half_rn(weight));
                if (!lane) {
                    s.alpha[token][h] = rescale;
                    s.denom[token][h] = fmaf(s.denom[token][h], rescale, sum);
                }
            }
        }
        __syncthreads();

        if constexpr (pipeline) {
            const int next = base + kCells;
            if (next < n) copy_nvfp4<threads>(rows + next, n - next, packed, tid);
        }

        if (!active) continue;
        // Each warp updates a stripe of latent columns for all heads of its token.
#pragma unroll
        for (int j = 0; j < cols / 8; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[j][i] *= s.alpha[token][group + (i >> 1) * 8];
#pragma unroll
        for (int r = 0; r < kCells; r += 16) {
            uint32_t prob[4];
            mma::ldsm4(prob, s.prob[token][(id & 1) * 8 + r8] + r + (id >> 1) * 8);
#pragma unroll
            for (int j = 0; j < cols / 16; ++j) {
                uint32_t v[4];
                mma::ldsm4t(v, s.kv[r + (id & 1) * 8 + r8] + w * cols + j * 16 + (id >> 1) * 8);
                mma::mma16816h(acc[2 * j], prob, v[0], v[1]);
                mma::mma16816h(acc[2 * j + 1], prob, v[2], v[3]);
            }
        }
    }
    if constexpr (Decode) {
#pragma unroll
        for (int i = 0; i < kHeads / warps; ++i) {
            const int h = w * (kHeads / warps) + i;
            if (!lane && (single || t < T) && h0 + h < a.heads) {
                const size_t part = (row0 + h) * p.splits + split;
                p.stats[2 * part] = m[i];
                p.stats[2 * part + 1] = s.denom[token][h];
            }
        }
    }
    if (t >= T || (multi && first >= end)) return;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int h = group + 8 * i;
        const float inv = Decode ? 1.f : 1.f / s.denom[token][h];
#pragma unroll
        for (int j = 0; j < cols / 8; j += 2) {
            float2 lo = make_float2(acc[j][2 * i] * inv, acc[j][2 * i + 1] * inv);
            float2 hi = make_float2(acc[j + 1][2 * i] * inv, acc[j + 1][2 * i + 1] * inv);
            if constexpr (!Decode && Mode == kKvModeNvfp4) fwht16_mma(lo, hi, lane);
            if (h0 + h < a.heads) {
                const size_t row = row0 + h;
                float* dst = Decode ? p.values + (row * p.splits + split) * kRank : a.out + row * kRank;
                dst += w * cols + 8 * j + pair;
                *reinterpret_cast<float2*>(dst) = lo;
                *reinterpret_cast<float2*>(dst + 8) = hi;
            }
        }
    }
}

template<int Mode>
__global__ void __launch_bounds__(kDecodeThreads, 2) decode_kernel(Attention a, Partials p) {
    __shared__ TileStorage<1> tile;
    absorbed<Mode>(a, blockIdx.z, blockIdx.z + 1, blockIdx.y * kHeads, tile, nullptr, p, blockIdx.x);
}

template<int Mode>
__global__ void __launch_bounds__(kDecodeThreads, 2) slot_decode_kernel(Attention a, Partials p, SlotBatch batch) {
    __shared__ TileStorage<1> tile;
    select_slot(a, batch, blockIdx.z);
    absorbed<Mode>(a, blockIdx.z, blockIdx.z + 1, blockIdx.y * kHeads, tile, nullptr, p, blockIdx.x);
}

template<int Mode, int Tokens>
__global__ void __launch_bounds__(Tokens * kSlices * 32, 1) decode_mq_kernel(Attention a, Partials p, int T) {
    extern __shared__ uint4 storage[];
    auto& tile = *reinterpret_cast<TileStorage<Tokens>*>(storage);
    auto* q = Tokens == kQTokens ? reinterpret_cast<QueryStorage*>(storage)->q : nullptr;
    absorbed<Mode>(a, blockIdx.z * Tokens, T, blockIdx.y * kHeads, tile, q, p, blockIdx.x);
}

// The group sets the split span, but only the token's visible keys count.
template<int Tokens>
__global__ void merge_mq_kernel(Partials p, Attention a, int T, bool rotated, float* m, float* l) {
    const int t = a.fixed_prefix ? 0 : blockIdx.x / a.heads;
    const int last = a.fixed_prefix ? 0 : min((t / Tokens + 1) * Tokens, T) - 1;
    const int span = max(1, split_span(min(a.pos.at(last) + 1, a.pos.capacity), p.splits));
    const int end = min(a.pos.at(t) + 1, a.pos.capacity);
    merge_row(p, (end + span - 1) / span, blockIdx.x, a.out, rotated, m, l);
}

template<int Mode, int Tokens>
void launch_decode_tiles(Attention a, Partials p, int T, cudaStream_t stream, SlotBatch batch) {
    const dim3 grid(p.splits, (a.heads + kHeads - 1) / kHeads, (T + Tokens - 1) / Tokens);
    if constexpr (Tokens == 1) {
        if (batch.rows) slot_decode_kernel<Mode><<<grid, kDecodeThreads, 0, stream>>>(a, p, batch);
        else decode_kernel<Mode><<<grid, kDecodeThreads, 0, stream>>>(a, p);
    } else {
        constexpr size_t bytes = Tokens == kQTokens ? sizeof(QueryStorage) : sizeof(TileStorage<Tokens>);
        static_assert(bytes <= 99 * 1024);
        static mma::MmaSmemCache cache;
        if (!mma::mma_smem_ready(cache, decode_mq_kernel<Mode, Tokens>, bytes))
            throw std::runtime_error("MLA decode cannot reserve shared memory");
        decode_mq_kernel<Mode, Tokens><<<grid, Tokens * kSlices * 32, bytes, stream>>>(a, p, T);
    }
}

template<int Tokens>
void launch_decode_group(Attention a, Partials p, int T, int mode, float* m, float* l, cudaStream_t stream,
                         SlotBatch batch = {}) {
    if (mode == kKvModeNvfp4) launch_decode_tiles<kKvModeNvfp4, Tokens>(a, p, T, stream, batch);
    else if (mode == kKvModeFp8) launch_decode_tiles<kKvModeFp8, Tokens>(a, p, T, stream, batch);
    else launch_decode_tiles<kKvModeFp16, Tokens>(a, p, T, stream, batch);
    if constexpr (Tokens == 1)
        merge_kernel<<<T * a.heads, kRank / 2, 0, stream>>>(p, a.out, mode == kKvModeNvfp4, m, l);
    else
        merge_mq_kernel<Tokens><<<T * a.heads, kRank / 2, 0, stream>>>(p, a, T, mode == kKvModeNvfp4, m, l);
}

void launch_decode(Attention a, int T, int mode, float* values, int splits, float* m, float* l, cudaStream_t stream,
                   SlotBatch batch = {}) {
    static const bool mla_t6 = [] {
        const char* e = std::getenv("BASALT_MLA_T6");
        return e && std::strcmp(e, "1") == 0;
    }();
    const Partials p{values, values + (size_t) T * a.heads * splits * kRank, splits};
    // Only consecutive queries of the same conversation may share a KV tile.
    if (T == 1 || batch.rows) launch_decode_group<1>(a, p, T, mode, m, l, stream, batch);
    else if (T <= kQTokens) launch_decode_group<kQTokens>(a, p, T, mode, m, l, stream);
    else if (mla_t6 && (T == 6 || T == 11 || T == 12 || T == 16)) launch_decode_group<6>(a, p, T, mode, m, l, stream);
    else launch_decode_group<5>(a, p, T, mode, m, l, stream);
}

struct DraftBlock {
    const float *q, *qr, *k, *kr, *v, *past, *m, *l;
    float* out;
    int slots, heads, nq, nr, nv;
    float scale;
};

// One warp per masked key. Every slot sees the whole block, with no causal cutoff.
__device__ void draft_row(DraftBlock a, size_t row, int head, float* weights) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if (row < (size_t) a.heads) {
        for (int d = tid; d < a.nv; d += kDecodeThreads) a.out[row * a.nv + d] = a.past[row * a.nv + d];
        return;
    }
    __shared__ float past_mass, block_scale, denom;
    for (int j = warp; j < a.slots; j += kDecodeWarps) {
        const size_t key = (size_t) j * a.heads + head;
        float dot = 0.f;
        for (int d = lane; d < a.nq; d += 32) dot = fmaf(a.q[row * a.nq + d], a.k[key * a.nq + d], dot);
        for (int d = lane; d < a.nr; d += 32) dot = fmaf(a.qr[row * a.nr + d], a.kr[j * a.nr + d], dot);
        dot = warp_sum(dot);
        if (!lane) weights[j] = dot * a.scale;
    }
    __syncthreads();
    if (!warp) {
        float m = -INFINITY, l = 0.f;
        for (int j = lane; j < a.slots; j += 32) m = fmaxf(m, weights[j]);
        m = warp_max(m);
        for (int j = lane; j < a.slots; j += 32) {
            weights[j] = expf(weights[j] - m);
            l += weights[j];
        }
        l = warp_sum(l);
        if (!lane) {
            const float next = fmaxf(a.m[row], m);
            const float wp = a.l[row] > 0.f ? expf(a.m[row] - next) : 0.f;
            past_mass = a.l[row] * wp;
            block_scale = expf(m - next);
            denom = past_mass + l * block_scale;
        }
    }
    __syncthreads();
    for (int d = tid; d < a.nv; d += kDecodeThreads) {
        float num = 0.f;
        for (int j = 0; j < a.slots; ++j)
            num = fmaf(weights[j], a.v[((size_t) j * a.heads + head) * a.nv + d], num);
        const size_t i = row * a.nv + d;
        a.out[i] = (a.past[i] * past_mass + num * block_scale) / denom;
    }
}

__global__ void draft_kernel(DraftBlock a) {
    extern __shared__ float weights[];
    draft_row(a, (size_t) blockIdx.y * a.heads + blockIdx.x, blockIdx.x, weights);
}

template<int Mode>
__global__ void __launch_bounds__(kThreads) prefill_kernel(Attention a, int T) {
    extern __shared__ QueryStorage sm[];
    absorbed<Mode, false>(a, blockIdx.x * kQTokens, T, blockIdx.y * kHeads, sm[0].tile, sm[0].q, {}, 0);
}

template<int Mode>
void launch_prefill(Attention a, int T, cudaStream_t stream) {
    static mma::MmaSmemCache cache;
    if (!mma::mma_smem_ready(cache, prefill_kernel<Mode>, sizeof(QueryStorage)))
        throw std::runtime_error("MLA prefill cannot reserve shared memory");
    const dim3 grid((T + kQTokens - 1) / kQTokens, (a.heads + kHeads - 1) / kHeads);
    prefill_kernel<Mode><<<grid, kThreads, sizeof(QueryStorage), stream>>>(a, T);
}

__device__ __forceinline__ uint32_t pack_bf(float x, float y) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(x, y);
    return *reinterpret_cast<const uint32_t*>(&v);
}

struct Unpack {
    Attention a;
    uint16_t *latent, *rope;
};

template<int Mode>
__device__ void unpack_row(Unpack u, int t) {
    const int j = threadIdx.x, pos = u.a.pos.host + t;
    float v[8];
    if constexpr (Mode == kKvModeNvfp4) {
        latent8(static_cast<const Nvfp4Row*>(u.a.cache)[pos], j, v);
        // The first three butterflies are local. Adjacent lanes hold
        // complementary halves of the same 16-element transform.
#pragma unroll
        for (int step = 1; step < 8; step *= 2)
#pragma unroll
            for (int d = 0; d < 8; ++d)
                if (!(d & step)) {
                    const float x = v[d], y = v[d + step];
                    v[d] = x + y;
                    v[d + step] = x - y;
                }
#pragma unroll
        for (int d = 0; d < 8; ++d) v[d] = butterflies<2>(v[d], j) * 0.25f;
    } else {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const float4 x = load4<Mode>(u.a, pos, 2 * j + i);
            v[i * 4] = x.x;
            v[i * 4 + 1] = x.y;
            v[i * 4 + 2] = x.z;
            v[i * 4 + 3] = x.w;
        }
    }
    reinterpret_cast<uint4*>(u.latent + (size_t) t * kRank)[j] =
        make_uint4(pack_bf(v[0], v[1]), pack_bf(v[2], v[3]), pack_bf(v[4], v[5]), pack_bf(v[6], v[7]));
    if (j < kRope / 8)
        reinterpret_cast<uint4*>(u.rope + (size_t) t * kRope)[j] = load8<Mode>(u.a, pos, kRank / 8 + j);
}

template<int Mode>
__global__ void unpack_kernel(Unpack u) { unpack_row<Mode>(u, blockIdx.x); }

constexpr int kBM = 64, kBN = 64, kQK = kDim + kRope, kFlashThreads = (kBM / 16) * 32;

struct Flash {
    const float *q, *qr;
    const uint16_t *kv, *kr;
    int pos_q, pos_k, nq, nk, heads;
    float scale;
    float *out, *m, *l;
    bool first, last;
};

struct FlashStorage {
    alignas(16) uint16_t tile[kBN][kQK + kDim + 8];
};
static_assert(sizeof(FlashStorage) <= 48 * 1024);

__device__ __forceinline__ void mma_bf(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    tc::mma_bf16(c[0], c[1], c[2], c[3], a[0], a[1], a[2], a[3], b0, b1);
}

// Two copy groups let QK start while the value load is still in flight.
__device__ __forceinline__ void flash_tile(Flash a, int base, int h, FlashStorage& s) {
    const int tid = threadIdx.x;
#pragma unroll
    for (int part = 0; part < 2; ++part) {
#pragma unroll
        for (int i = tid; i < kBN * (kDim / 8); i += kFlashThreads) {
            const int r = i / (kDim / 8), d = (i % (kDim / 8)) * 8;
            const bool valid = base + r < a.nk;
            const size_t row = (size_t) (valid ? base + r : base) * a.heads + h;
            tc::cp_async_zfill<16, tc::Cache::cg>(s.tile[r] + part * kQK + d,
                a.kv + row * (2 * kDim) + part * kDim + d, valid ? 16 : 0);
        }
        tc::cp_commit();
    }
#pragma unroll
    for (int i = tid; i < kBN * (kRope / 8); i += kFlashThreads) {
        const int r = i / (kRope / 8), j = i % (kRope / 8);
        uint4 v = {};
        if (base + r < a.nk) v = reinterpret_cast<const uint4*>(a.kr + (size_t) (base + r) * kRope)[j];
        uint32_t x[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int d = 0; d < 4; ++d) {
            const float2 pair = __half22float2(*reinterpret_cast<const __half2*>(&x[d]));
            x[d] = pack_bf(pair.x, pair.y);
        }
        reinterpret_cast<uint4*>(s.tile[r] + kDim)[j] = make_uint4(x[0], x[1], x[2], x[3]);
    }
}

__device__ void flash_rows(Flash a, int q0, int h, FlashStorage& s) {
    const int lane = threadIdx.x & 31, group = lane >> 2, pair = (lane & 3) * 2;
    const int id = lane >> 3, r8 = lane & 7;
    const int q = q0 + (threadIdx.x >> 5) * 16 + group;
    const int end = min(a.nk, a.pos_q + min(q0 + kBM, a.nq) - a.pos_k);
    uint32_t query[kQK / 16][4];
    float m[2], l[2], acc[kDim / 8][4];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int t = q + i * 8;
        const size_t row = (size_t) t * a.heads + h;
        const bool resume = !a.first && t < a.nq;
        m[i] = resume ? a.m[row] : -INFINITY;
        l[i] = resume ? a.l[row] : 0.f;
#pragma unroll
        for (int j = 0; j < kDim / 8; ++j) {
            float2 v = {};
            if (resume) v = *reinterpret_cast<const float2*>(a.out + row * kDim + j * 8 + pair);
            acc[j][2 * i] = v.x;
            acc[j][2 * i + 1] = v.y;
        }
#pragma unroll
        for (int j = 0; j < kQK / 16; ++j) {
            const int d = j * 16 + pair;
            float2 x = {}, y = {};
            if (t < a.nq) {
                const float* src = d < kDim ? a.q + row * kDim + d : a.qr + row * kRope + (d - kDim);
                x = *reinterpret_cast<const float2*>(src);
                y = *reinterpret_cast<const float2*>(src + 8);
            }
            query[j][i] = pack_bf(x.x, x.y);
            query[j][i + 2] = pack_bf(y.x, y.y);
        }
    }

    for (int base = 0; base < end; base += kBN) {
        __syncthreads();
        flash_tile(a, base, h, s);
        tc::cp_wait<1>();
        __syncthreads();
        float dot[kBN / 8][4] = {};
#pragma unroll
        for (int j = 0; j < kQK / 16; ++j)
#pragma unroll
            for (int r = 0; r < kBN; r += 16) {
                uint32_t b[4];
                mma::ldsm4(b, s.tile[r + (id >> 1) * 8 + r8] + 16 * j + (id & 1) * 8);
                mma_bf(dot[r / 8], query[j], b[0], b[1]);
                mma_bf(dot[r / 8 + 1], query[j], b[2], b[3]);
            }

        // Four lanes share a query. Their two adjacent columns per MMA
        // already have the A layout for the probability times value product.
        uint32_t prob[kBN / 16][4];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int limit = min(a.nk, a.pos_q + q + i * 8 + 1 - a.pos_k) - base;
            float next = m[i];
#pragma unroll
            for (int j = 0; j < kBN / 8; ++j)
#pragma unroll
                for (int d = 0; d < 2; ++d) {
                    float& x = dot[j][2 * i + d];
                    x = j * 8 + pair + d < limit ? x * a.scale : -INFINITY;
                    next = fmaxf(next, x);
                }
            next = fmaxf(next, __shfl_xor_sync(kMask, next, 1));
            next = fmaxf(next, __shfl_xor_sync(kMask, next, 2));
            // An empty prefix has no finite maximum to subtract.
            const float shift = next == -INFINITY ? 0.f : next;
            const float alpha = __expf(m[i] - shift);
            float total = 0.f;
#pragma unroll
            for (int j = 0; j < kBN / 8; ++j) {
                const float x = __expf(dot[j][2 * i] - shift), y = __expf(dot[j][2 * i + 1] - shift);
                total += x + y;
                prob[j / 2][i + 2 * (j & 1)] = pack_bf(x, y);
            }
            total += __shfl_xor_sync(kMask, total, 1);
            total += __shfl_xor_sync(kMask, total, 2);
            m[i] = next;
            l[i] = fmaf(l[i], alpha, total);
#pragma unroll
            for (int j = 0; j < kDim / 8; ++j) {
                acc[j][2 * i] *= alpha;
                acc[j][2 * i + 1] *= alpha;
            }
        }
        tc::cp_wait<0>();
        __syncthreads();
#pragma unroll
        for (int r = 0; r < kBN; r += 16)
#pragma unroll
            for (int j = 0; j < kDim / 16; ++j) {
                uint32_t v[4];
                mma::ldsm4t(v, s.tile[r + (id & 1) * 8 + r8] + kQK + j * 16 + (id >> 1) * 8);
                mma_bf(acc[2 * j], prob[r / 16], v[0], v[1]);
                mma_bf(acc[2 * j + 1], prob[r / 16], v[2], v[3]);
            }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int t = q + i * 8;
        if (t >= a.nq) continue;
        const size_t row = (size_t) t * a.heads + h;
        if (!pair) {
            a.m[row] = m[i];
            a.l[row] = l[i];
        }
        const float inv = a.last && l[i] > 0.f ? 1.f / l[i] : 1.f;
#pragma unroll
        for (int j = 0; j < kDim / 8; ++j)
            *reinterpret_cast<float2*>(a.out + row * kDim + j * 8 + pair) =
                make_float2(acc[j][2 * i] * inv, acc[j][2 * i + 1] * inv);
    }
}

__global__ void __launch_bounds__(kFlashThreads, 2) flash_kernel(Flash a) {
    __shared__ FlashStorage s;
    flash_rows(a, blockIdx.x * kBM, blockIdx.y, s);
}

__device__ void gate_row(float* o, const float* logits, int row, int dim) {
    const float gate = 1.f / (1.f + expf(-logits[row]));
    for (int i = threadIdx.x; i < dim; i += blockDim.x) o[(size_t) row * dim + i] *= gate;
}

__global__ void gate_kernel(float* o, const float* logits, int dim) { gate_row(o, logits, blockIdx.x, dim); }

void check_mode(int mode) {
    if (mode != kKvModeFp16 && mode != kKvModeFp8 && mode != kKvModeNvfp4)
        throw std::invalid_argument("MLA requires fp16, fp8 or nvfp4 KV");
}

void check_width(int rank, int rope) {
    if (rank != kRank || rope != kRope) throw std::invalid_argument("MLA requires a 512 + 64 cache row");
}

}  // namespace

void mla_prepare_kv_and_rope(const float* q_raw, const float* kv_raw, const float* kv_norm_w, void* kv_cache,
                             float* kv_scales, float* q_nope_out, float* q_rope_out, const int32_t* pos0_dev,
                             int pos0_host, int max_ctx, int T, int n_heads, int kv_rank, int nope_dim, int rope_dim,
                             float eps, float rope_theta, int kv_mode, void* stream, SlotBatch batch,
                             const int32_t* tree_depth) {
    check_mode(kv_mode);
    if (T <= 0 || n_heads <= 0) return;
    check_width(kv_rank, rope_dim);
    const Prepare a{q_raw, kv_raw, kv_norm_w, kv_cache, kv_scales, q_nope_out, q_rope_out, {pos0_dev, pos0_host, max_ctx},
                    n_heads, kv_rank, nope_dim, rope_dim, eps, rope_theta, kv_mode, batch.rows ? nullptr : tree_depth};
    const dim3 grid(T, n_heads + 1);
    if (batch.rows) slot_prepare_kernel<<<grid, kPrepThreads, 0, (cudaStream_t) stream>>>(a, batch);
    else prepare_kernel<<<grid, kPrepThreads, 0, (cudaStream_t) stream>>>(a);
}

void mla_prepare_draft_qkv(const float* q_raw, const float* kv_raw, const float* kv_norm_w, float* q_nope_out,
                           float* q_rope_out, float* c_kv_norm_out, float* k_rope_out, const int32_t* pos0_dev,
                           int pos0_host, int B, int n_heads, int kv_rank, int nope_dim, int rope_dim,
                           float eps, float rope_theta, void* stream) {
    if (B <= 0 || n_heads <= 0) return;
    check_width(kv_rank, rope_dim);
    const Prepare a{q_raw, kv_raw, kv_norm_w, nullptr, nullptr, q_nope_out, q_rope_out, {pos0_dev, pos0_host, 0},
                    n_heads, kv_rank, nope_dim, rope_dim, eps, rope_theta, 0};
    prepare_draft_kernel<<<dim3(B, n_heads + 1), kPrepThreads, 0, (cudaStream_t) stream>>>(a, c_kv_norm_out, k_rope_out);
}

void mla_deinterleave_kv_b(const float* kv_b_out, float* k_blk_nope, float* v_blk, int B, int n_heads,
                           int nope_dim, int v_dim, void* stream) {
    if (B <= 0 || n_heads <= 0) return;
    split_kv_kernel<<<B * n_heads, 128, 0, (cudaStream_t) stream>>>(kv_b_out, k_blk_nope, v_blk, nope_dim, v_dim);
}

void mla_absorb_q(const float* q_nope, const uint16_t* W_uk, float* q_abs, int T, int n_heads, int nope_dim, int kv_rank,
                  void* stream) {
    if (T <= 0 || n_heads <= 0) return;
    const Projection a{q_nope, reinterpret_cast<const __nv_bfloat16*>(W_uk), q_abs, n_heads, nope_dim, kv_rank};
    absorb_kernel<<<dim3(T, n_heads, (kv_rank + 31) / 32), 128, 0, (cudaStream_t) stream>>>(a);
}

void mla_project_v(const float* o_lat, const uint16_t* W_uv, float* o_out, int T, int n_heads, int v_dim, int kv_rank,
                   void* stream) {
    if (T <= 0 || n_heads <= 0) return;
    const Projection a{o_lat, reinterpret_cast<const __nv_bfloat16*>(W_uv), o_out, n_heads, v_dim, kv_rank};
    project_kernel<<<dim3(T, n_heads, (v_dim + 3) / 4), 128, 0, (cudaStream_t) stream>>>(a);
}

std::size_t mla_decode_workspace_bytes(int max_T, int n_heads, int kv_rank, int max_splits) {
    if (max_T <= 0 || n_heads <= 0 || kv_rank <= 0 || max_splits <= 0) return 0;
    return (size_t) max_T * n_heads * max_splits * (kv_rank + 2) * sizeof(float);
}

void mla_decode_attend(const float* q_abs, const float* q_rope, const void* kv_cache, const float* kv_scales,
                       const int32_t* pos0_dev, int pos0_host, int max_ctx, int T, int n_heads, int kv_rank,
                       int rope_dim, float scale, int kv_mode, void* work, int max_splits, float* o_lat, void* stream,
                       SlotBatch batch, const uint32_t* tree_mask) {
    check_mode(kv_mode);
    if (T <= 0 || n_heads <= 0) return;
    check_width(kv_rank, rope_dim);
    if (!work || max_splits <= 0) throw std::invalid_argument("MLA decode requires split workspace");
    const Attention a{q_abs, q_rope, kv_cache, kv_scales, {pos0_dev, pos0_host, max_ctx}, n_heads, scale, o_lat, false,
                      batch.rows ? nullptr : tree_mask};
    launch_decode(a, T, kv_mode, static_cast<float*>(work), max_splits, nullptr, nullptr, (cudaStream_t) stream, batch);
}

std::size_t mla_draft_workspace_bytes(int B, int n_heads, int kv_rank, int max_splits) {
    if (B <= 0) return 0;
    const size_t bytes = mla_decode_workspace_bytes(B + 1, n_heads, kv_rank, max_splits);
    return bytes ? bytes + (size_t) (B + 1) * n_heads * (kv_rank + 2) * sizeof(float) : 0;
}

void mla_draft_attend(const float* q_abs, const float* q_nope, const float* q_rope, const float* k_blk_nope,
                      const float* k_blk_rope, const float* v_blk, const uint16_t* W_uv, const void* kv_cache,
                      const float* kv_scales, const int32_t* pos0_dev, int pos0_host, int max_ctx, int B, int n_heads,
                      int kv_rank, int nope_dim, int rope_dim, int v_dim, float scale, int kv_mode,
                      void* work, int max_splits, float* o_out, void* stream) {
    check_mode(kv_mode);
    if (B <= 0 || n_heads <= 0) return;
    check_width(kv_rank, rope_dim);
    if (!work || max_splits <= 0) throw std::invalid_argument("MLA draft requires split workspace");
    const size_t rows = (size_t) (B + 1) * n_heads;
    float* values = static_cast<float*>(work);
    float* latent = values + mla_decode_workspace_bytes(B + 1, n_heads, kv_rank, max_splits) / sizeof(float);
    float *m = latent + rows * kv_rank, *l = m + rows;
    const Attention a{q_abs, q_rope, kv_cache, kv_scales, {pos0_dev, pos0_host, max_ctx}, n_heads, scale, latent, true};
    const cudaStream_t s = (cudaStream_t) stream;
    launch_decode(a, B + 1, kv_mode, values, max_splits, m, l, s);
    // Reuse the dead split values so o_out can alias q_nope as in decode.
    float* past = v_dim <= kv_rank ? values : o_out;
    mla_project_v(latent, W_uv, past, B + 1, n_heads, v_dim, kv_rank, stream);
    const DraftBlock block{q_nope, q_rope, k_blk_nope, k_blk_rope, v_blk, past, m, l, o_out,
                           B, n_heads, nope_dim, rope_dim, v_dim, scale};
    draft_kernel<<<dim3(n_heads, B + 1), kDecodeThreads, B * sizeof(float), s>>>(block);
}

void mla_prefill_attend(const float* q_abs, const float* q_rope, const void* kv_cache, const float* kv_scales,
                        int pos0, int max_ctx, int T, int n_heads, int kv_rank, int rope_dim, float scale,
                        int kv_mode, float* o_lat, void* stream) {
    check_mode(kv_mode);
    if (T <= 0 || n_heads <= 0) return;
    check_width(kv_rank, rope_dim);
    const Attention a{q_abs, q_rope, kv_cache, kv_scales, {nullptr, pos0, max_ctx}, n_heads, scale, o_lat};
    const cudaStream_t s = (cudaStream_t) stream;
    if (kv_mode == kKvModeNvfp4) launch_prefill<kKvModeNvfp4>(a, T, s);
    else if (kv_mode == kKvModeFp8) launch_prefill<kKvModeFp8>(a, T, s);
    else launch_prefill<kKvModeFp16>(a, T, s);
}

void mla_unpack_kv_chunk(const void* kv_cache, const float* kv_scales, int start_pos, int count, int max_ctx,
                         int kv_rank, int rope_dim, int kv_mode, uint16_t* c_kv_bf16, uint16_t* k_rope_f16, void* stream) {
    check_mode(kv_mode);
    if (count <= 0) return;
    check_width(kv_rank, rope_dim);
    if (start_pos < 0 || start_pos > max_ctx || count > max_ctx - start_pos)
        throw std::invalid_argument("MLA unpack chunk exceeds cache");
    const Unpack u{{nullptr, nullptr, kv_cache, kv_scales, {nullptr, start_pos, max_ctx}, 0, 0.f, nullptr},
                   c_kv_bf16, k_rope_f16};
    const cudaStream_t s = (cudaStream_t) stream;
    if (kv_mode == kKvModeNvfp4) unpack_kernel<kKvModeNvfp4><<<count, kRank / 8, 0, s>>>(u);
    else if (kv_mode == kKvModeFp8) unpack_kernel<kKvModeFp8><<<count, kRank / 8, 0, s>>>(u);
    else unpack_kernel<kKvModeFp16><<<count, kRank / 8, 0, s>>>(u);
}

void mla_flash_prefill_chunk(const float* q_nope, const float* q_rope, const uint16_t* kv_expanded_bf16,
                             const uint16_t* k_rope_f16, int pos_q0, int pos_k0, int T_q, int T_k, int n_heads,
                             float scale, float* o_acc, float* m_acc, float* l_acc, int first_chunk, int last_chunk,
                             void* stream) {
    if (T_q <= 0 || n_heads <= 0) return;
    const Flash a{q_nope, q_rope, kv_expanded_bf16, k_rope_f16, pos_q0, pos_k0, T_q, T_k, n_heads,
                  scale, o_acc, m_acc, l_acc, first_chunk != 0, last_chunk != 0};
    flash_kernel<<<dim3((T_q + kBM - 1) / kBM, n_heads), kFlashThreads, 0, (cudaStream_t) stream>>>(a);
}

void mla_head_gate(float* o, const float* gate_logits, int T, int n_heads, int v_dim, void* stream) {
    if (T <= 0 || n_heads <= 0) return;
    gate_kernel<<<T * n_heads, 128, 0, (cudaStream_t) stream>>>(o, gate_logits, v_dim);
}

}  // namespace basalt::models::bailing_hybrid
