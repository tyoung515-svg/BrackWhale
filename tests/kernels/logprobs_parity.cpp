// tests/kernels/logprobs_parity.cpp - row_logprobs (basalt/kernels/logprobs.hpp) against a double CPU reference.
//
// Random rows at the real head widths (Flash-Next 151,936; DeepSeek 129,280; Muse Glimmer 202,048 at its drafter's 16
// candidates too): normal rows, peaked rows, rows with ties, a masked (-inf) logit, a row of one value, and a row with
// fewer finite logits than candidates. The pick's log probability and each alternative's must be within 2e-6 of the reference
// and the ids exactly its order (larger first, ties to the lower id). A row's output must not depend on the batch width
// or its place in it: every row is also run alone and compared bit for bit. Then a microbench: us per call and GB/s
// over the bytes the rows hold (one pass: the chunks are read once into shared memory). With --bits, print all
// 130 words of each top-64 row instead of timings for direct comparison with the same test linked to the baseline.
#include "basalt/kernels/logprobs.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <utility>
#include <vector>

using namespace basalt::kernels;

namespace {

int g_fail = 0;
bool g_bits = false;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)
#define CU(x)                                                                                       \
    do {                                                                                            \
        cudaError_t e_ = (x);                                                                       \
        if (e_ != cudaSuccess) { std::printf("CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); return 1; } \
    } while (0)

uint64_t g_rng = 11;
uint64_t next_u64() {   // splitmix64
    uint64_t z = (g_rng += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}
double unit() { return (double) (next_u64() >> 11) * (1.0 / 9007199254740992.0); }
float normal(float sd) { return (float) (sd * std::sqrt(-2.0 * std::log(unit() + 1e-300)) * std::cos(6.283185307179586 * unit())); }

struct Ref { double pick, lse; std::vector<int> ids; std::vector<double> lps; };

Ref reference(const float* row, int n, int pick, int top) {
    double mx = -INFINITY, sum = 0;
    std::vector<int> ord;
    ord.reserve(n);
    for (int i = 0; i < n; ++i) {
        if (std::isnan(row[i])) continue;
        mx = std::max(mx, (double) row[i]);
        ord.push_back(i);
    }
    if (std::isfinite(mx)) {
        // NaNs propagate in a chunk with a finite maximum. Entirely masked chunks have zero mass.
        for (int first = 0; first < n; first += kLogprobChunk) {
            const int end = std::min(n, first + kLogprobChunk);
            if (std::none_of(row + first, row + end, [](float x) { return std::isfinite(x); })) continue;
            for (int i = first; i < end; ++i) sum += std::exp((double) row[i] - mx);
        }
    } else if (mx > 0) {
        sum = std::count(row, row + n, INFINITY);
    }
    const double lse = std::isfinite(mx) ? mx + std::log(sum) : mx;
    auto lp = [&](int id) -> double {
        if (id < 0 || id >= n) return -INFINITY;
        if (std::isfinite(mx)) return (double) row[id] - lse;
        if (mx > 0 && row[id] == mx) return sum > 1 ? -std::log(sum) : 0.;
        return -INFINITY;
    };
    std::partial_sort(ord.begin(), ord.begin() + std::min(top, (int) ord.size()), ord.end(), [&](int a, int b) {
        return row[a] > row[b] || (row[a] == row[b] && a < b);
    });
    ord.resize(top, -1);
    Ref r{lp(pick), lse, std::move(ord), {}};
    for (int id : r.ids) r.lps.push_back(lp(id));
    return r;
}

int run_width(int n_vocab, int top, int R = 15, int pad = 0) {
    const int ld = n_vocab + pad;
    std::vector<float> h((size_t) R * ld, INFINITY);   // padding must never participate
    std::vector<int32_t> picks(R);
    for (int r = 0; r < R; ++r) {
        float* row = h.data() + (size_t) r * ld;
        for (int i = 0; i < n_vocab; ++i) row[i] = normal(r % 2 ? 2.0f : 5.0f);
        if (r == 1) row[next_u64() % (uint64_t) n_vocab] = 40.0f;                                   // peaked
        if (r == 2) for (int k = 0; k < 40; ++k) row[next_u64() % (uint64_t) n_vocab] = 30.0f;     // ties at the top
        if (r == 3) row[17 % n_vocab] = -INFINITY;                                                  // a masked logit
        if (r == 4) for (int i = 0; i < n_vocab; ++i) row[i] = 1.5f;                                // one value: all ties
        if (r == 5) {                                                                               // few finite logits
            for (int i = 0; i < n_vocab; ++i) row[i] = -INFINITY;
            for (int k = 0; k < 10; ++k) row[next_u64() % (uint64_t) n_vocab] = normal(3.0f);
        }
        picks[(size_t) r] = r == 3 ? 17 % n_vocab : (int32_t) (next_u64() % (uint64_t) n_vocab);
        if (r == 5) picks[(size_t) r] = (int32_t) (std::max_element(row, row + n_vocab) - row);
        if (r == 6) for (int i = 0; i < n_vocab; ++i) row[i] = i % 2 ? 0.f : -0.f;
        if (r == 7) std::fill_n(row, n_vocab, -INFINITY);
        if (r == 8) {
            row[0] = row[n_vocab - 1] = INFINITY;
            picks[r] = n_vocab - 1;
        }
        if (r == 9) picks[r] = -1;
        if (r == 10) picks[r] = n_vocab;
        if (r == 11) row[0] = NAN;
        if (r == 12) std::fill_n(row, n_vocab, NAN);
        if (r == 13) {
            std::fill_n(row, n_vocab, NAN);
            row[0] = -INFINITY;
            row[n_vocab - 1] = INFINITY;
            picks[r] = 0;
        }
        if (r == 14) {
            std::fill_n(row, std::min(n_vocab, kLogprobChunk), NAN);
            row[n_vocab - 1] = 20.f;
        }
    }
    float* d_logits = nullptr;
    float* d_out = nullptr;
    float* d_scratch = nullptr;
    int32_t* d_picks = nullptr;
    CU(cudaMalloc((void**) &d_logits, h.size() * sizeof(float)));
    CU(cudaMalloc((void**) &d_out, (size_t) R * kLogprobStride * sizeof(float)));
    CU(cudaMalloc((void**) &d_picks, R * sizeof(int32_t)));
    CU(cudaMalloc((void**) &d_scratch, row_logprobs_scratch_floats(R, n_vocab) * sizeof(float)));
    CU(cudaMemcpy(d_logits, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice));
    CU(cudaMemcpy(d_picks, picks.data(), R * sizeof(int32_t), cudaMemcpyHostToDevice));
    row_logprobs(d_logits, R, n_vocab, d_picks, top, d_out, d_scratch, nullptr, ld);
    std::vector<float> out((size_t) R * kLogprobStride), alone((size_t) kLogprobStride);
    CU(cudaMemcpy(out.data(), d_out, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
    double max_abs = 0, max_rel = 0;
    auto compare = [&](float got, double want) {
        if (std::isnan(want)) CHECK(std::isnan(got));
        else if (std::isinf(want)) CHECK(got == want);
        else {
            CHECK(std::isfinite(got));
            const double err = std::fabs(got - want);
            max_abs = std::max(max_abs, err);
            max_rel = std::max(max_rel, err / std::max(1e-12, std::fabs(want)));
        }
    };
    for (int r = 0; r < R; ++r) {
        const float* o = out.data() + (size_t) r * kLogprobStride;
        const Ref ref = reference(h.data() + (size_t) r * ld, n_vocab, picks[(size_t) r], top);
        if (g_bits && top == 64) {
            for (int i = 0; i < kLogprobStride; ++i) std::printf("%08x", std::bit_cast<unsigned>(o[i]));
            std::puts("");
        }
        compare(o[0], ref.pick);
        compare(o[1], ref.lse);
        for (int k = 0; k < top; ++k) {
            int32_t id = 0;
            std::memcpy(&id, &o[2 + 2 * k], sizeof id);
            CHECK(id == ref.ids[(size_t) k]);
            compare(o[3 + 2 * k], ref.lps[(size_t) k]);
        }
        // the same row alone, at another place: the same bits
        row_logprobs(d_logits + (size_t) r * ld, 1, n_vocab, d_picks + r, top, d_out, d_scratch, nullptr);
        CU(cudaMemcpy(alone.data(), d_out, alone.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK(std::memcmp(alone.data(), o, (size_t) (2 + 2 * top) * sizeof(float)) == 0);
    }
    CHECK(max_abs < 2e-6);
    std::printf("row_logprobs n_vocab=%d top=%d rows=%d ld=%d: vs double max abs %.3g, max rel %.3g\n",
                n_vocab, top, R, ld, max_abs, max_rel);

    // Time finite logits so the special cases above don't skip the exponential sums.
    if (!g_bits && !pad && n_vocab >= 49152) {
        for (int r = 1; r < R; ++r) std::copy_n(h.data(), n_vocab, h.data() + (size_t) r * ld);
        CU(cudaMemcpy(d_logits, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice));
        CU(cudaMemset(d_picks, 0, R * sizeof(int32_t)));
        for (int rows : {1, 3, 7, 8, 15}) for (int t : {0, 5, 16, 20, 64}) {
            if (rows > R || ((rows == 7 || rows == 15) != (t == 64))) continue;
            cudaEvent_t e0, e1;
            CU(cudaEventCreate(&e0));
            CU(cudaEventCreate(&e1));
            for (int i = 0; i < 5; ++i) row_logprobs(d_logits, rows, n_vocab, d_picks, t, d_out, d_scratch, nullptr, ld);
            constexpr int N = 200;
            CU(cudaEventRecord(e0));
            for (int i = 0; i < N; ++i) row_logprobs(d_logits, rows, n_vocab, d_picks, t, d_out, d_scratch, nullptr, ld);
            CU(cudaEventRecord(e1));
            CU(cudaEventSynchronize(e1));
            float ms = 0;
            CU(cudaEventElapsedTime(&ms, e0, e1));
            const double us = ms * 1000.0 / N;
            const double bytes = (double) rows * n_vocab * sizeof(float);
            std::printf("  rows %d top %2d: %7.1f us/call, %6.1f GB/s over %.1f MB read\n", rows, t, us, bytes / us / 1e3,
                        bytes / 1e6);
            cudaEventDestroy(e0);
            cudaEventDestroy(e1);
        }
    }
    cudaFree(d_logits);
    cudaFree(d_out);
    cudaFree(d_picks);
    cudaFree(d_scratch);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    g_bits = argc == 2 && std::strcmp(argv[1], "--bits") == 0;
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) {
        std::printf("logprobs_parity: no GPU, skipped\n");
        return g_bits ? 1 : 0;
    }
    if (run_width(151936, kLogprobMaxTop) || run_width(129280, kLogprobMaxTop) || run_width(202048, 16) ||
        run_width(202048, kLogprobMaxTop) || run_width(49152, 64) || run_width(49152, 64, 7, 13))
        return 1;
    for (int n : {1, 31, 32, 33, 63, 64, 65, 2047, 2048, 2049, 16385})
        if (run_width(n, 64, 15, 7)) return 1;
    if (g_fail) { std::printf("%d failures\n", g_fail); return 1; }
    std::printf("logprobs_parity: ok\n");
    return 0;
}
