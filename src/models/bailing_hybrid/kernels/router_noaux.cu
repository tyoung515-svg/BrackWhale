#include "models/bailing_hybrid/kernels/router_noaux.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <type_traits>

namespace basalt::models::bailing_hybrid {
namespace {

constexpr int kExperts = 512, kGroups = 32, kTop = 16, kWarps = 8;
constexpr unsigned kMask = 0xffffffffu;

__device__ __forceinline__ int best_index(float value, int id) {
    float best = value;
#pragma unroll
    for (int i = 16; i; i >>= 1) best = fmaxf(best, __shfl_xor_sync(kMask, best, i));
    return __reduce_min_sync(kMask, value == best ? id : kExperts);
}

struct Router {
    const float *logits, *bias;
    int32_t* ids;
    float* weights;
    int experts, groups, keep, top;
    bool normalize;
    float scale;
};

__device__ void route_token(Router a, int t) {
    __shared__ float prob[kExperts], score[kExperts], group[kGroups];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int width = a.experts / a.groups;

    // A warp reduces a group, retaining both maxima even when they are equal.
    for (int g = warp; g < a.groups; g += kWarps) {
        float hi = -INFINITY, lo = -INFINITY;
        for (int j = lane; j < width; j += 32) {
            const int i = g * width + j;
            const float p = 1.f / (1.f + expf(-a.logits[(size_t) t * a.experts + i]));
            const float s = p + (a.bias ? a.bias[i] : 0.f);
            prob[i] = p;
            score[i] = s;
            lo = fmaxf(lo, fminf(hi, s));
            hi = fmaxf(hi, s);
        }
#pragma unroll
        for (int i = 16; i; i >>= 1) {
            const float h = __shfl_xor_sync(kMask, hi, i), l = __shfl_xor_sync(kMask, lo, i);
            lo = fmaxf(fmaxf(lo, l), fminf(hi, h));
            hi = fmaxf(hi, h);
        }
        if (lane == 0) group[g] = width == 1 ? hi : hi + lo;
    }
    __syncthreads();
    if (warp != 0) return;

    unsigned kept = 0;
    const float gs = lane < a.groups ? group[lane] : -INFINITY;
    for (int j = 0; j < a.keep; ++j) {
        const bool valid = lane < a.groups && !(kept & (1u << lane));
        const int g = best_index(valid ? gs : -INFINITY, valid ? lane : kExperts);
        kept |= 1u << g;
    }

    // Each lane owns the same experts for all rounds. Bias only affects selection.
    unsigned eligible = 0;
    for (int i = lane; i < a.experts; i += 32)
        if (kept & (1u << (i / width))) eligible |= 1u << (i >> 5);
    float sum = 0.f, weight = 0.f;
    int id = 0;
    for (int j = 0; j < a.top; ++j) {
        float best = -INFINITY;
        int idx = kExperts;
        for (unsigned bits = eligible; bits; bits &= bits - 1) {
            const int i = lane + 32 * (__ffs(bits) - 1);
            if (idx == kExperts || score[i] > best) {
                best = score[i];
                idx = i;
            }
        }
        const int winner = best_index(best, idx);
        if (lane == (winner & 31)) eligible &= ~(1u << (winner >> 5));
        const float p = prob[winner];
        sum += p;
        if (lane == j) {
            id = winner;
            weight = p;
        }
    }
    if (lane < a.top) {
        const size_t dst = (size_t) t * a.top + lane;
        a.ids[dst] = id;
        if (a.normalize) weight /= sum + 1.e-20f;
        a.weights[dst] = weight * a.scale;
    }
}

__global__ void router_kernel(Router a) { route_token(a, blockIdx.x); }

template<class R>
__device__ void combine(R* resid, const float* y, const float* w, const float* shared, int t, int c, int top, int hidden) {
    if (c >= hidden) return;
    const size_t base = (size_t) t * top, dst = (size_t) t * hidden + c;
    float routed = 0.f;
    for (int j = 0; j < top; ++j) routed = fmaf(w[base + j], y[(base + j) * hidden + c], routed);
    float x;
    if constexpr (std::is_same_v<R, float>) x = resid[dst];
    else x = __bfloat162float(__ushort_as_bfloat16(resid[dst]));
    x += routed;
    if (shared) x += shared[dst];
    if constexpr (std::is_same_v<R, float>) resid[dst] = x;
    else resid[dst] = __bfloat16_as_ushort(__float2bfloat16_rn(x));
}

template<class R>
__global__ void combine_kernel(R* resid, const float* y, const float* w, const float* shared, int top, int hidden) {
    combine(resid, y, w, shared, blockIdx.x, blockIdx.y * blockDim.x + threadIdx.x, top, hidden);
}

template<class R>
void launch_combine(R* resid, const float* y, const float* w, const float* shared, int T, int top, int hidden, void* stream) {
    if (T <= 0 || hidden <= 0) return;
    combine_kernel<<<dim3(T, (hidden + 127) / 128), 128, 0, (cudaStream_t) stream>>>(resid, y, w, shared, top, hidden);
}

}  // namespace

void router_noaux_tc(const float* logits, const float* expert_bias, int32_t* out_ids, float* out_weights, int T,
                     int n_expert, int n_group, int topk_group, int top_k, bool norm_topk_prob,
                     float routed_scaling_factor, void* stream) {
    if (T <= 0 || n_expert <= 0 || n_expert > kExperts || n_group <= 0 || n_group > kGroups || n_expert % n_group ||
        topk_group <= 0 || topk_group > n_group || top_k <= 0 || top_k > kTop || top_k > topk_group * (n_expert / n_group)) return;
    const Router a{logits, expert_bias, out_ids, out_weights, n_expert, n_group, topk_group, top_k, norm_topk_prob,
                   routed_scaling_factor};
    router_kernel<<<T, 32 * kWarps, 0, (cudaStream_t) stream>>>(a);
}

void moe_combine_unweighted_shared(uint16_t* resid_bf16, const float* y_routed, const float* wgt, const float* shared,
                                   int T, int top_k, int hidden, void* stream) {
    launch_combine(resid_bf16, y_routed, wgt, shared, T, top_k, hidden, stream);
}

void moe_combine_unweighted_shared_f32(float* resid_f32, const float* y_routed, const float* wgt, const float* shared,
                                       int T, int top_k, int hidden, void* stream) {
    launch_combine(resid_f32, y_routed, wgt, shared, T, top_k, hidden, stream);
}

}  // namespace basalt::models::bailing_hybrid
