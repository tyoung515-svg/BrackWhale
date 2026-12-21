#include "models/bailing_hybrid/kernels/kda.hpp"

#include "basalt/kernels/fp8_tma/common.cuh"

#include <cuda_runtime.h>

namespace basalt::models::bailing_hybrid {
namespace {

namespace tc = basalt::kernels::fp8_tma;

static_assert(kDim == 128);
constexpr int kWarps = 4;
constexpr int kRowsPerWarp = 2;

__device__ __forceinline__ float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int i = 16; i; i >>= 1) x += __shfl_xor_sync(0xffffffffu, x, i);
    return x;
}

struct Conv {
    const float* x;
    const float* taps;
    float* ring;
    float* out;

    __device__ float sample(int t, int c, int width) const {
        if (t >= 0) return x[(size_t) t * width + c];
        return ring ? ring[(3 + t) * width + c] : 0.f;
    }

    __device__ float apply(int t, int c, int width) const {
        float sum = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) sum = fmaf(taps[4 * c + i], sample(t - 3 + i, c, width), sum);
        return sum * sigmoid(sum);
    }

    __device__ float apply_tree_idx(const int (&idx)[4], int c, int width) const {
        float sum = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float val = idx[i] >= 0 ? x[(size_t) idx[i] * width + c]
                                          : (ring ? ring[(size_t) (3 + idx[i]) * width + c] : 0.f);
            sum = fmaf(taps[4 * c + i], val, sum);
        }
        return sum * sigmoid(sum);
    }

    __device__ void advance(int T, int c, int width) const {
        if (!ring) return;
        // Oldest first, so a short window reads each carried sample before overwriting it.
#pragma unroll
        for (int i = 0; i < 3; ++i) ring[i * width + c] = sample(T - 3 + i, c, width);
    }
};

struct Front {
    Conv q, k, v;
    const float *f, *b, *a_neg, *dt_bias;
    float *g, *beta;
    int T, heads, dim, update;
};

template<bool ReadOnly = false>
__device__ void front_rows(Front a, int head, int tile) {
    // A writer owns all three seeded outputs before advancing the ring.
    // A read-only pass can compute every output independently.
    const int first = ReadOnly ? tile : tile ? tile + 2 : 0;
    const int end = ReadOnly || tile ? first + 1 : min(3, a.T);
    const int d = threadIdx.x, c = head * a.dim + d, width = a.heads * a.dim;
    __shared__ float2 sums[kDim / 32];
    for (int t = first; t < end; ++t) {
        const size_t i = (size_t) t * width + c, row = (size_t) t * a.heads + head;
        const float q = d < a.dim ? a.q.apply(t, c, width) : 0.f;
        const float k = d < a.dim ? a.k.apply(t, c, width) : 0.f;
        if (d < a.dim) {
            a.v.out[i] = a.v.apply(t, c, width);
            // a_neg stores -exp(A_log). The bounded gate multiplies by +exp(A_log).
            a.g[i] = expf(-5.f * sigmoid(-a.a_neg[head] * (a.f[i] + a.dt_bias[c])));
            if (d == 0) a.beta[row] = sigmoid(a.b[row]);
        }
        const float sq = warp_sum(q * q), sk = warp_sum(k * k);
        if ((d & 31) == 0) sums[d >> 5] = make_float2(sq, sk);
        __syncthreads();
        float nq = 0.f, nk = 0.f;
#pragma unroll
        for (int j = 0; j < kDim / 32; ++j) {
            nq += sums[j].x;
            nk += sums[j].y;
        }
        if (d < a.dim) {
            a.q.out[i] = q * rsqrtf(nq + 1.e-6f) * rsqrtf((float) a.dim);
            a.k.out[i] = k * rsqrtf(nk + 1.e-6f);
        }
        if (t + 1 < end) __syncthreads();
    }
    if (!ReadOnly && tile == 0 && a.update && d < a.dim) {
        a.q.advance(a.T, c, width);
        a.k.advance(a.T, c, width);
        a.v.advance(a.T, c, width);
    }
}

__device__ void slot_front(Front a, SlotBatch batch, int row, int head) {
    const int width = a.heads * a.dim;
    float* ring = batch.rows[row].rings + batch.layer * 9 * width;
    a.q = {a.q.x + row * width, a.q.taps, ring, a.q.out + row * width};
    a.k = {a.k.x + row * width, a.k.taps, ring + 3 * width, a.k.out + row * width};
    a.v = {a.v.x + row * width, a.v.taps, ring + 6 * width, a.v.out + row * width};
    a.f += row * width;
    a.g += row * width;
    a.b += row * a.heads;
    a.beta += row * a.heads;
    a.T = 1;
    front_rows(a, head, 0);
}

__global__ void slot_front_kernel(Front a, SlotBatch batch) { slot_front(a, batch, blockIdx.x, blockIdx.y); }

__global__ void front_kernel(Front a) { front_rows(a, blockIdx.y, blockIdx.x); }
__global__ void draft_front_kernel(Front a) { front_rows<true>(a, blockIdx.y, blockIdx.x); }

struct Scan {
    float* state;
    const float *q, *k, *v, *g, *beta;
    float* out;
    int T, heads, dk, dv;
};

// Global transfers use four adjacent channels per lane. Read them back
// striped so the FP32 dot products retain their original reduction order.
struct alignas(16) Channels {
    float x[kDim];

    __device__ __forceinline__ void load(const float* src, int lane, int dk) {
        if (dk == kDim) {
            reinterpret_cast<float4*>(x)[lane] = reinterpret_cast<const float4*>(src)[lane];
        } else {
#pragma unroll
            for (int j = lane; j < kDim; j += 32) x[j] = j < dk ? src[j] : 0.f;
        }
    }

    __device__ __forceinline__ void store(float* dst, int lane, int dk) const {
        if (dk == kDim) {
            reinterpret_cast<float4*>(dst)[lane] = reinterpret_cast<const float4*>(x)[lane];
        } else {
#pragma unroll
            for (int j = lane; j < kDim; j += 32)
                if (j < dk) dst[j] = x[j];
        }
    }
};

struct ScanStep {
    Channels q, k, g;
};

template<int Tile>
union alignas(16) ScanStorage {
    Channels state[kWarps][kRowsPerWarp];
    struct {
        ScanStep steps[Tile];
        float values[Tile][kWarps * kRowsPerWarp];
        float beta[Tile];
    } input;
};

enum class ScanMode { Update, Draft, Replay };

template<int Tile, ScanMode Mode = ScanMode::Update>
__device__ void scan_rows(Scan a, int head, int block, ScanStorage<Tile>& s, const float* initial = nullptr) {
    constexpr int N = kDim / 32;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int v0 = (block * kWarps + warp) * kRowsPerWarp;
    float h[kRowsPerWarp][N];
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
        if (v0 + r >= a.dv) continue;
        const size_t base = ((size_t) head * a.dv + v0 + r) * a.dk;
        Channels& row = s.state[warp][r];
        row.load((Mode == ScanMode::Update ? a.state : initial) + base, lane, a.dk);
        __syncwarp();
#pragma unroll
        for (int j = 0; j < N; ++j) h[r][j] = row.x[j * 32 + lane];
    }

    constexpr int rows = kWarps * kRowsPerWarp;
    const int tid = threadIdx.x;
    auto& input = s.input;
    for (int t0 = 0; t0 < (Tile == 1 ? 1 : a.T); t0 += Tile) {
        const int count = Tile == 1 ? 1 : min(Tile, a.T - t0);
        __syncthreads();
        // Issue all channel copies before waiting for the tile. Adjacent
        // lanes gather adjacent values for the whole group of warps.
        if (a.dk == kDim) {
#pragma unroll
            for (int i = warp; i < 3 * Tile; i += kWarps) {
                const int t = i / 3, part = i % 3;
                if constexpr (Mode == ScanMode::Replay) {
                    if (!part) continue;
                }
                const float* src = part == 0 ? a.q : part == 1 ? a.k : a.g;
                ScanStep& step = input.steps[t];
                Channels& dst = part == 0 ? step.q : part == 1 ? step.k : step.g;
                const size_t row = (size_t) (t0 + (t < count ? t : 0)) * a.heads + head;
                tc::cp_async_zfill<sizeof(float4)>(dst.x + 4 * lane, src + row * kDim + 4 * lane,
                                                   t < count ? sizeof(float4) : 0);
            }
            tc::cp_commit();
        } else {
            for (int t = warp; t < count; t += kWarps) {
                const size_t base = ((size_t) (t0 + t) * a.heads + head) * a.dk;
                if constexpr (Mode != ScanMode::Replay) input.steps[t].q.load(a.q + base, lane, a.dk);
                input.steps[t].k.load(a.k + base, lane, a.dk);
                input.steps[t].g.load(a.g + base, lane, a.dk);
            }
        }
        if constexpr (Tile > 1) {
            for (int i = tid; i < rows * count; i += kWarps * 32) {
                const int t = i / rows, d = i % rows, v = block * rows + d;
                const size_t row = (size_t) (t0 + t) * a.heads + head;
                if (v < a.dv) input.values[t][d] = a.v[row * a.dv + v];
            }
            if (tid < count) input.beta[tid] = a.beta[(size_t) (t0 + tid) * a.heads + head];
        }
        tc::cp_wait<0>();
        __syncthreads();
#pragma unroll 1
        for (int t = 0; t < count; ++t) {
            const size_t row = (size_t) (t0 + t) * a.heads + head, vi = row * a.dv + v0;
            float q[N], k[N], g[N];
#pragma unroll
            for (int j = 0; j < N; ++j) {
                const int d = j * 32 + lane;
                if constexpr (Mode != ScanMode::Replay) q[j] = input.steps[t].q.x[d];
                k[j] = input.steps[t].k.x[d];
                g[j] = input.steps[t].g.x[d];
            }
#pragma unroll
            for (int r = 0; r < kRowsPerWarp; ++r) {
                if (v0 + r >= a.dv) continue;
                float pred = 0.f;
#pragma unroll
                for (int j = 0; j < N; ++j) {
                    h[r][j] *= g[j];
                    pred = fmaf(h[r][j], k[j], pred);
                }
                const float beta = Tile == 1 ? a.beta[row] : input.beta[t];
                const float value = Tile == 1 ? a.v[vi + r] : input.values[t][warp * kRowsPerWarp + r];
                const float u = beta * (value - warp_sum(pred));
                float y = 0.f;
#pragma unroll
                for (int j = 0; j < N; ++j) {
                    h[r][j] = fmaf(u, k[j], h[r][j]);
                    if constexpr (Mode != ScanMode::Replay) y = fmaf(h[r][j], q[j], y);
                }
                if constexpr (Mode != ScanMode::Replay) {
                    y = warp_sum(y);
                    if (lane == 0) a.out[vi + r] = y;
                }
            }
        }
    }
    if constexpr (Mode == ScanMode::Draft) return;
    __syncthreads();
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
        if (v0 + r >= a.dv) continue;
        const size_t base = ((size_t) head * a.dv + v0 + r) * a.dk;
        Channels& row = s.state[warp][r];
#pragma unroll
        for (int j = 0; j < N; ++j) row.x[j * 32 + lane] = h[r][j];
        __syncwarp();
        row.store(a.state + base, lane, a.dk);
    }
}

__device__ void slot_scan(Scan a, SlotBatch batch, int row, int head, int block, ScanStorage<1>& s) {
    const int in = row * a.heads * a.dk, out = row * a.heads * a.dv;
    a.state = batch.rows[row].state + batch.layer * a.heads * a.dk * a.dv;
    a.q += in;
    a.k += in;
    a.g += in;
    a.v += out;
    a.out += out;
    a.beta += row * a.heads;
    a.T = 1;
    scan_rows(a, head, block, s);
}

__global__ void slot_scan_kernel(Scan a, SlotBatch batch) {
    __shared__ ScanStorage<1> s;
    slot_scan(a, batch, blockIdx.z, blockIdx.x, blockIdx.y, s);
}

template<int Tile>
__global__ void scan_kernel(Scan a) {
    __shared__ ScanStorage<Tile> s;
    scan_rows(a, blockIdx.x, blockIdx.y, s);
}

template<int Tile>
__global__ void draft_scan_kernel(const float* state, const float* q, const float* k, const float* v,
                                  const float* g, const float* beta, float* out) {
    __shared__ ScanStorage<Tile> s;
    const Scan a{nullptr, q, k, v, g, beta, out, Tile, kHeads, kDim, kDim};
    scan_rows<Tile, ScanMode::Draft>(a, blockIdx.x, blockIdx.y, s, state);
}

// Replay needs no attention output. The final block of each head restores
// its three rings directly from the snapshot and the accepted raw samples.
__device__ void replay_prefix(const float* snapshot, float* state, const KdaReplay& r, int rows, int keep,
                              int layer, int head, int block, ScanStorage<kDraftBlock>& s) {
    constexpr int matrix = kInner * kDim;
    const int stride = rows * kInner;
    if (block == kDim / (kWarps * kRowsPerWarp)) {
        const int c = head * kDim + threadIdx.x;
        const int rings = kKdaLayers * matrix + layer * 9 * kInner + c;
#pragma unroll
        for (int j = 0; j < 9; ++j) {
            const int t = keep + j % 3 - 3;
            state[rings + j * kInner] = t < 0 ? snapshot[rings + (j + keep) * kInner]
                                             : r.raw[(j / 3) * stride + t * kInner + c];
        }
        return;
    }
    const Scan a{state + layer * matrix, nullptr, r.front + stride, r.front + 2 * stride,
                 r.front + 3 * stride, r.beta, nullptr, keep, kHeads, kDim, kDim};
    scan_rows<kDraftBlock, ScanMode::Replay>(a, head, block, s, snapshot + layer * matrix);
}

__global__ void front_tree_kernel(Front a, const int32_t* parent) {
    const int t = blockIdx.x, head = blockIdx.y;
    const int d = threadIdx.x, c = head * a.dim + d, width = a.heads * a.dim;
    __shared__ float2 sums[kDim / 32];
    int idx[4];
    int cur = t, ring_slot = -1;
#pragma unroll
    for (int i = 3; i >= 0; --i) {
        if (cur >= 0) {
            idx[i] = cur;
            cur = parent[cur];
        } else {
            idx[i] = ring_slot--;
        }
    }
    const size_t i = (size_t) t * width + c, row = (size_t) t * a.heads + head;
    const float q = d < a.dim ? a.q.apply_tree_idx(idx, c, width) : 0.f;
    const float k = d < a.dim ? a.k.apply_tree_idx(idx, c, width) : 0.f;
    if (d < a.dim) {
        a.v.out[i] = a.v.apply_tree_idx(idx, c, width);
        a.g[i] = expf(-5.f * sigmoid(-a.a_neg[head] * (a.f[i] + a.dt_bias[c])));
        if (d == 0) a.beta[row] = sigmoid(a.b[row]);
    }
    const float sq = warp_sum(q * q), sk = warp_sum(k * k);
    if ((d & 31) == 0) sums[d >> 5] = make_float2(sq, sk);
    __syncthreads();
    float nq = 0.f, nk = 0.f;
#pragma unroll
    for (int j = 0; j < kDim / 32; ++j) {
        nq += sums[j].x;
        nk += sums[j].y;
    }
    if (d < a.dim) {
        a.q.out[i] = q * rsqrtf(nq + 1.e-6f) * rsqrtf((float) a.dim);
        a.k.out[i] = k * rsqrtf(nk + 1.e-6f);
    }
}

__global__ void scan_tree_kernel(Scan a, const float* initial, float* tree_states, const int32_t* parent,
                                 const uint32_t* save_mask) {
    __shared__ ScanStorage<1> s;
    constexpr int N = kDim / 32;
    const int head = blockIdx.x, block = blockIdx.y;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int v0 = (block * kWarps + warp) * kRowsPerWarp;
    const size_t state_stride = (size_t) a.heads * a.dv * a.dk;
    const uint32_t smask = save_mask ? *save_mask : ~0u;
    float h[kRowsPerWarp][N];
    for (int t = 0; t < a.T; ++t) {
        const int par = t == 0 ? -1 : parent[t];
        if (t == 0 || par != t - 1) {
            const float* src_state = par < 0 ? initial : tree_states + (size_t) par * state_stride;
#pragma unroll
            for (int r = 0; r < kRowsPerWarp; ++r) {
                if (v0 + r >= a.dv) continue;
                const size_t base = ((size_t) head * a.dv + v0 + r) * a.dk;
                Channels& row = s.state[warp][r];
                row.load(src_state + base, lane, a.dk);
                __syncwarp();
#pragma unroll
                for (int j = 0; j < N; ++j) h[r][j] = row.x[j * 32 + lane];
            }
        }
        const size_t row_idx = (size_t) t * a.heads + head;
        const size_t kbase = row_idx * a.dk, vbase = row_idx * a.dv + v0;
        float q[N], k[N], g[N];
#pragma unroll
        for (int j = 0; j < N; ++j) {
            const int d = j * 32 + lane;
            q[j] = d < a.dk ? a.q[kbase + d] : 0.f;
            k[j] = d < a.dk ? a.k[kbase + d] : 0.f;
            g[j] = d < a.dk ? a.g[kbase + d] : 0.f;
        }
        const float beta = a.beta[row_idx];
#pragma unroll
        for (int r = 0; r < kRowsPerWarp; ++r) {
            if (v0 + r >= a.dv) continue;
            float pred = 0.f;
#pragma unroll
            for (int j = 0; j < N; ++j) {
                h[r][j] *= g[j];
                pred = fmaf(h[r][j], k[j], pred);
            }
            const float value = a.v[vbase + r];
            const float u = beta * (value - warp_sum(pred));
            float y = 0.f;
#pragma unroll
            for (int j = 0; j < N; ++j) {
                h[r][j] = fmaf(u, k[j], h[r][j]);
                y = fmaf(h[r][j], q[j], y);
            }
            y = warp_sum(y);
            if (lane == 0) a.out[vbase + r] = y;
        }
        if (t + 1 < a.T && (smask & (1u << t)) != 0u) {
            float* dst_state = tree_states + (size_t) t * state_stride;
#pragma unroll
            for (int r = 0; r < kRowsPerWarp; ++r) {
                if (v0 + r >= a.dv) continue;
                const size_t base = ((size_t) head * a.dv + v0 + r) * a.dk;
                Channels& row = s.state[warp][r];
#pragma unroll
                for (int j = 0; j < N; ++j) row.x[j * 32 + lane] = h[r][j];
                __syncwarp();
                row.store(dst_state + base, lane, a.dk);
            }
        }
    }
}

__global__ void replay_path_kernel(const float* snapshot, float* state, const KdaReplay* replay, int rows,
                                   basalt::kernels::TreePath path) {
    __shared__ ScanStorage<1> s;
    const int layer = blockIdx.z, head = blockIdx.x, block = blockIdx.y;
    const int keep = path.len;
    const KdaReplay& r = replay[layer];
    constexpr int matrix = kInner * kDim;
    const int stride = rows * kInner;
    if (block == kDim / (kWarps * kRowsPerWarp)) {
        const int c = head * kDim + threadIdx.x;
        const int rings = kKdaLayers * matrix + layer * 9 * kInner + c;
#pragma unroll
        for (int j = 0; j < 9; ++j) {
            const int t = keep + j % 3 - 3;
            state[rings + j * kInner] = t < 0 ? snapshot[rings + (j + keep) * kInner]
                                              : r.raw[(j / 3) * stride + path.idx[t] * kInner + c];
        }
        return;
    }
    constexpr int N = kDim / 32;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int v0 = (block * kWarps + warp) * kRowsPerWarp;
    float h[kRowsPerWarp][N];
    const float* init = snapshot + layer * matrix;
    float* dst = state + layer * matrix;
#pragma unroll
    for (int rr = 0; rr < kRowsPerWarp; ++rr) {
        if (v0 + rr >= kDim) continue;
        const size_t base = ((size_t) head * kDim + v0 + rr) * kDim;
        Channels& row = s.state[warp][rr];
        row.load(init + base, lane, kDim);
        __syncwarp();
#pragma unroll
        for (int j = 0; j < N; ++j) h[rr][j] = row.x[j * 32 + lane];
    }
    for (int step = 0; step < keep; ++step) {
        const int src_t = path.idx[step];
        const size_t row_idx = (size_t) src_t * kHeads + head;
        const size_t kbase = row_idx * kDim, vbase = row_idx * kDim + v0;
        const float* k_ptr = r.front + stride + kbase;
        const float* v_ptr = r.front + 2 * stride + vbase;
        const float* g_ptr = r.front + 3 * stride + kbase;
        const float beta = r.beta[row_idx];
        float k[N], g[N];
#pragma unroll
        for (int j = 0; j < N; ++j) {
            const int d = j * 32 + lane;
            k[j] = k_ptr[d];
            g[j] = g_ptr[d];
        }
#pragma unroll
        for (int rr = 0; rr < kRowsPerWarp; ++rr) {
            if (v0 + rr >= kDim) continue;
            float pred = 0.f;
#pragma unroll
            for (int j = 0; j < N; ++j) {
                h[rr][j] *= g[j];
                pred = fmaf(h[rr][j], k[j], pred);
            }
            const float u = beta * (v_ptr[rr] - warp_sum(pred));
#pragma unroll
            for (int j = 0; j < N; ++j) h[rr][j] = fmaf(u, k[j], h[rr][j]);
        }
    }
#pragma unroll
    for (int rr = 0; rr < kRowsPerWarp; ++rr) {
        if (v0 + rr >= kDim) continue;
        const size_t base = ((size_t) head * kDim + v0 + rr) * kDim;
        Channels& row = s.state[warp][rr];
#pragma unroll
        for (int j = 0; j < N; ++j) row.x[j * 32 + lane] = h[rr][j];
        __syncwarp();
        row.store(dst + base, lane, kDim);
    }
}

__global__ void replay_kernel(const float* snapshot, float* state, const KdaReplay* replay, int rows, int keep) {
    __shared__ ScanStorage<kDraftBlock> s;
    replay_prefix(snapshot, state, replay[blockIdx.z], rows, keep, blockIdx.z, blockIdx.x, blockIdx.y, s);
}

__device__ void norm_row(const float* o, const float* z, const float* w, float* out, int row, int dim, float eps) {
    const size_t base = (size_t) row * dim;
    const int lane = threadIdx.x & 31;
    float x[kDim / 32], sum = 0.f;
#pragma unroll
    for (int j = 0; j < kDim / 32; ++j) {
        const int d = j * 32 + lane;
        x[j] = d < dim ? o[base + d] : 0.f;
        sum = fmaf(x[j], x[j], sum);
    }
    const float inv = rsqrtf(warp_sum(sum) / dim + eps);
#pragma unroll
    for (int j = 0; j < kDim / 32; ++j) {
        const int d = j * 32 + lane;
        if (d < dim) out[base + d] = x[j] * inv * w[d] * sigmoid(z[base + d]);
    }
}

__global__ void norm_kernel(const float* o, const float* z, const float* w, float* out, int rows, int dim, float eps) {
    const int row = blockIdx.x * kWarps + (threadIdx.x >> 5);
    if (row < rows) norm_row(o, z, w, out, row, dim, eps);
}

}  // namespace

void kda_front(const float* q_in, const float* k_in, const float* v_in, const float* f_in, const float* b_in,
               const float* q_conv, const float* k_conv, const float* v_conv, const float* a_neg, const float* dt_bias,
               float* conv_q, float* conv_k, float* conv_v, float* q_out, float* k_out, float* v_out, float* g_out,
               float* beta_out, int T, int n_heads, int head_dim, int update_ring, void* stream, SlotBatch batch) {
    if (T <= 0 || n_heads <= 0 || head_dim <= 0 || head_dim > kDim) return;
    const Front a{{q_in, q_conv, conv_q, q_out}, {k_in, k_conv, conv_k, k_out}, {v_in, v_conv, conv_v, v_out},
                  f_in, b_in, a_neg, dt_bias, g_out, beta_out, T, n_heads, head_dim, update_ring};
    if (batch.rows) slot_front_kernel<<<dim3(T, n_heads), kDim, 0, (cudaStream_t) stream>>>(a, batch);
    else if (!update_ring) draft_front_kernel<<<dim3(T, n_heads), kDim, 0, (cudaStream_t) stream>>>(a);
    else front_kernel<<<dim3(T > 3 ? T - 2 : 1, n_heads), kDim, 0, (cudaStream_t) stream>>>(a);
}

void kda_front_tree(const float* q_in, const float* k_in, const float* v_in, const float* f_in, const float* b_in,
                    const float* q_conv, const float* k_conv, const float* v_conv, const float* a_neg,
                    const float* dt_bias, const float* conv_q, const float* conv_k, const float* conv_v,
                    float* q_out, float* k_out, float* v_out, float* g_out, float* beta_out,
                    const int32_t* parent, int T, int n_heads, int head_dim, void* stream) {
    if (T <= 0 || n_heads <= 0 || head_dim <= 0 || head_dim > kDim) return;
    const Front a{{q_in, q_conv, const_cast<float*>(conv_q), q_out},
                  {k_in, k_conv, const_cast<float*>(conv_k), k_out},
                  {v_in, v_conv, const_cast<float*>(conv_v), v_out},
                  f_in, b_in, a_neg, dt_bias, g_out, beta_out, T, n_heads, head_dim, 0};
    front_tree_kernel<<<dim3(T, n_heads), kDim, 0, (cudaStream_t) stream>>>(a, parent);
}

void kda_replay_prefix(const float* snapshot, float* state, const KdaReplay* replay, int rows, int keep, void* stream) {
    static_assert(kWarps * 32 == kDim);
    const dim3 grid(kHeads, kDim / (kWarps * kRowsPerWarp) + 1, kKdaLayers);
    replay_kernel<<<grid, 32 * kWarps, 0, (cudaStream_t) stream>>>(snapshot, state, replay, rows, keep);
}

void kda_replay_path(const float* snapshot, float* state, const KdaReplay* replay, int rows,
                     basalt::kernels::TreePath path, void* stream) {
    static_assert(kWarps * 32 == kDim);
    if (path.len <= 0) return;
    const dim3 grid(kHeads, kDim / (kWarps * kRowsPerWarp) + 1, kKdaLayers);
    replay_path_kernel<<<grid, 32 * kWarps, 0, (cudaStream_t) stream>>>(snapshot, state, replay, rows, path);
}

void kda_scan_tree(const float* state, const float* q, const float* k, const float* v, const float* g,
                   const float* beta, float* out, float* tree_states, const int32_t* parent,
                   int T, int n_heads, int dk, int dv, void* stream, const uint32_t* save_mask) {
    if (T <= 0 || n_heads <= 0 || dk <= 0 || dk > kDim || dv <= 0) return;
    constexpr int tile = kWarps * kRowsPerWarp;
    const Scan a{nullptr, q, k, v, g, beta, out, T, n_heads, dk, dv};
    const dim3 grid(n_heads, (dv + tile - 1) / tile);
    scan_tree_kernel<<<grid, 32 * kWarps, 0, (cudaStream_t) stream>>>(a, state, tree_states, parent, save_mask);
}

void kda_scan(float* state, const float* q, const float* k, const float* v, const float* g, const float* beta,
              float* out, int T, int n_heads, int dk, int dv, void* stream, SlotBatch batch) {
    if (T <= 0 || n_heads <= 0 || dk <= 0 || dk > kDim || dv <= 0) return;
    constexpr int tile = kWarps * kRowsPerWarp;
    const Scan a{state, q, k, v, g, beta, out, T, n_heads, dk, dv};
    const dim3 grid(n_heads, (dv + tile - 1) / tile);
    if (batch.rows) slot_scan_kernel<<<dim3(grid.x, grid.y, T), 32 * kWarps, 0, (cudaStream_t) stream>>>(a, batch);
    else if (T == 1) scan_kernel<1><<<grid, 32 * kWarps, 0, (cudaStream_t) stream>>>(a);
    else scan_kernel<8><<<grid, 32 * kWarps, 0, (cudaStream_t) stream>>>(a);
}

void kda_draft_scan(const float* state, const float* q, const float* k, const float* v, const float* g,
                    const float* beta, float* out, bool masks, void* stream) {
    const dim3 grid(kHeads, kDim / (kWarps * kRowsPerWarp));
    const auto kernel = masks ? draft_scan_kernel<kSelfRows> : draft_scan_kernel<1>;
    kernel<<<grid, 32 * kWarps, 0, (cudaStream_t) stream>>>(state, q, k, v, g, beta, out);
}

void kda_norm(const float* o, const float* z, const float* w, float* out, int n_rows, int head_dim, float eps, void* stream) {
    if (n_rows <= 0 || head_dim <= 0 || head_dim > kDim) return;
    norm_kernel<<<(n_rows + kWarps - 1) / kWarps, 32 * kWarps, 0, (cudaStream_t) stream>>>(o, z, w, out, n_rows, head_dim, eps);
}

}  // namespace basalt::models::bailing_hybrid
