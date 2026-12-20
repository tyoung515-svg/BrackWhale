// One independent decode row per cache. The same inputs run through the
// single-token kernels, then in reverse slot order through the batch stages.
#include "models/bailing_hybrid/kernels/kda.hpp"
#include "models/bailing_hybrid/kernels/mla.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
using namespace basalt::models::bailing_hybrid;
constexpr int B = kMaxSlots, D = kInner, H = kHeads, K = kDim;
constexpr int S = D * K, R = 9 * D, C = 67, L = kMlaLayers - 1;
std::mt19937 rng(42);
int failures = 0;

void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

struct Memory {
    std::vector<void*> owned;
    ~Memory() { for (auto p : owned) cudaFree(p); }
    template<class T> T* get(size_t n) {
        T* p = nullptr;
        check(cudaMallocManaged(&p, n * sizeof(T)));
        owned.push_back(p);
        std::fill_n(p, n, T{});
        return p;
    }
    float* random(size_t n) {
        float* p = get<float>(n);
        std::uniform_real_distribution<float> uniform(-0.4f, 0.4f);
        for (size_t i = 0; i < n; ++i) p[i] = uniform(rng);
        return p;
    }
};

struct Error {
    double abs = 0, rel = 0;
    void add(double x, double y) {
        if (!std::isfinite(x) || !std::isfinite(y)) throw std::runtime_error("nonfinite result");
        abs = std::max(abs, std::abs(x - y));
        rel = std::max(rel, std::abs(x - y) / std::max(1.e-12, std::abs(y)));
    }
    void report(const char* what, double tol) const {
        std::printf("%s max_abs %.8g max_rel %.8g %s\n", what, abs, rel, abs <= tol ? "PASS" : "FAIL");
        failures += abs > tol;
    }
};

template<class T> void exact(const char* what, T* x, T* y, size_t n) {
    Error err;
    for (size_t i = 0; i < n; ++i) err.add(x[i], y[i]);
    err.report(what, 0);
    if (std::memcmp(x, y, n * sizeof(T))) ++failures;
}

template<class F> void profile(const char* name, size_t bytes, F run) {
    cudaEvent_t a, b;
    check(cudaEventCreate(&a));
    check(cudaEventCreate(&b));
    for (int i = 0; i < 5; ++i) run();
    check(cudaEventRecord(a));
    for (int i = 0; i < 50; ++i) run();
    check(cudaEventRecord(b));
    check(cudaEventSynchronize(b));
    float ms;
    check(cudaEventElapsedTime(&ms, a, b));
    const float us = ms * 1000 / 50;
    std::printf("B=%d %s %.3f us %.2f GB/s (logical bytes %zu)\n", B, name, us, bytes / (us * 1000.), bytes);
    check(cudaEventDestroy(a));
    check(cudaEventDestroy(b));
}

double sigmoid(double x) { return 1 / (1 + std::exp(-x)); }

void kda() {
    Memory m;
    auto* slots = m.get<SlotRow>(B);
    float* x = m.random(4 * B * D), *b = m.random(B * H), *dt = m.random(D), *a = m.random(H);
    for (int h = 0; h < H; ++h) a[h] -= 1;
    float* taps = m.random(12 * D);
    // Layer 1 in each slot, with layer 0 as a canary.
    float* init = m.random(2 * B * S), *old = m.random(2 * B * R);
    constexpr int count = B * (5 * D + H);
    float* result[2], *state[2], *ring[2];
    for (int j = 0; j < 2; ++j) {
        result[j] = m.get<float>(count);
        state[j] = m.get<float>(2 * B * S);
        ring[j] = m.get<float>(2 * B * R);
        std::copy_n(init, 2 * B * S, state[j]);
        std::copy_n(old, 2 * B * R, ring[j]);
    }
    for (int i = 0; i < B; ++i) {
        slots[i].state = state[1] + 2 * (B - 1 - i) * S;
        slots[i].rings = ring[1] + 2 * (B - 1 - i) * R;
    }
    auto run = [&](int j, int i, bool scan) {
        const int offset = (2 * (B - 1 - i) + 1);
        auto* q = result[j] + i * D;
        auto* beta = result[j] + 5 * B * D + i * H;
        auto* r = ring[j] + offset * R;
        const SlotBatch batch{j ? slots : nullptr, 1};
        if (!scan)
            kda_front(x + i * D, x + (B + i) * D, x + (2 * B + i) * D, x + (3 * B + i) * D, b + i * H,
                      taps, taps + 4 * D, taps + 8 * D, a, dt, r, r + 3 * D, r + 6 * D, q, q + B * D,
                      q + 2 * B * D, q + 3 * B * D, beta, j ? B : 1, H, K, 1, nullptr, batch);
        else
            kda_scan(state[j] + offset * S, q, q + B * D, q + 2 * B * D, q + 3 * B * D, beta, q + 4 * B * D,
                     j ? B : 1, H, K, K, nullptr, batch);
    };
    for (int i = 0; i < B; ++i) {
        run(0, i, false);
        run(0, i, true);
    }
    run(1, 0, false);
    run(1, 0, true);
    check(cudaDeviceSynchronize());
    exact("KDA front and scan vs solo", result[1], result[0], count);
    exact("rings vs solo", ring[1], ring[0], 2 * B * R);
    exact("state vs solo", state[1], state[0], 2 * B * S);
    Error front, recurrent;
    for (int i = 0; i < B; ++i) {
        int slot = 2 * (B - 1 - i) + 1;
        for (int h = 0; h < H; ++h) {
            const int base = i * D + h * K;
            const double beta = sigmoid(b[i * H + h]);
            front.add(result[1][5 * B * D + i * H + h], beta);
            double f[4][K];
            for (int u = 0; u < 3; ++u) {
                double ss = 1.e-6;
                for (int d = 0; d < K; ++d) {
                    const int c = h * K + d;
                    double sum = 0;
                    for (int t = 0; t < 4; ++t) {
                        const int from = slot * R + (3 * u + t) * D + c;
                        const double value = t == 3 ? x[(u * B + i) * D + c] : old[from];
                        if (t > 0) front.add(ring[1][from - D], value);
                        sum += value * taps[4 * (u * D + c) + t];
                    }
                    f[u][d] = sum * sigmoid(sum);
                    ss += f[u][d] * f[u][d];
                }
                if (u < 2) for (double& v : f[u]) v /= std::sqrt(ss * (u == 0 ? K : 1));
            }
            for (int d = 0; d < K; ++d) {
                f[3][d] = std::exp(-5 * sigmoid(-double(a[h]) * (x[3 * B * D + base + d] + dt[h * K + d])));
                for (int u = 0; u < 4; ++u) front.add(result[1][u * B * D + base + d], f[u][d]);
            }
            for (int v = 0; v < K; ++v) {
                int idx = slot * S + (h * K + v) * K;
                double dot = 0, out = 0;
                for (int d = 0; d < K; ++d) dot += init[idx + d] * f[3][d] * f[1][d];
                for (int d = 0; d < K; ++d) {
                    double z = init[idx + d] * f[3][d] + beta * (f[2][v] - dot) * f[1][d];
                    recurrent.add(state[1][idx + d], z);
                    out += z * f[0][d];
                }
                recurrent.add(result[1][4 * B * D + base + v], out);
            }
        }
    }
    front.report("front vs double", 2.e-6);
    recurrent.report("scan vs double", 2.e-6);
    profile("front", sizeof(float) * (B * (26 * D + 2 * H) + 13 * D + H), [&] { run(1, 0, false); });
    profile("scan", sizeof(float) * B * (2 * S + 5 * D + H), [&] { run(1, 0, true); });
}

double e4m3(uint8_t code) {
    __nv_fp8_e4m3 v;
    v.__x = code;
    return float(v);
}

template<class T> T load(const uint8_t* p) {
    T x;
    std::memcpy(&x, p, sizeof(x));
    return x;
}

void unpack(double* x, int mode, const uint8_t* row, double scale) {
    if (mode != kKvModeNvfp4) {
        for (int d = 0; d < kCache; ++d)
            x[d] = mode == kKvModeFp8 ? e4m3(row[d]) * scale : float(load<__half>(row + 2 * d));
        return;
    }
    const double global = load<float>(row + 416);
    constexpr double mag[] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
    for (int d = 0; d < kRank; ++d) {
        const int code = (row[d / 2] >> (4 * (d % 2))) & 15;
        x[d] = mag[code & 7] * (code & 8 ? -1 : 1) * e4m3(row[256 + d / 16]) * global * 0.25;
    }
    for (int s = 1; s < 16; s *= 2) {
        for (int i = 0; i < kRank; ++i) {
            if (i & s) continue;
            const double a = x[i], b = x[i + s];
            x[i] = a + b;
            x[i + s] = a - b;
        }
    }
    for (int d = 0; d < kRope; ++d) x[kRank + d] = float(load<__half>(row + 288 + 2 * d));
}

void mla(int mode) {
    std::printf("MLA KV mode %d\n", mode);
    Memory m;
    auto* slots = m.get<SlotRow>(B);
    const int bytes = mode == kKvModeNvfp4 ? kKvNvfp4RowBytes : mode == kKvModeFp8 ? kCache : 2 * kCache;
    constexpr int N = B * H, splits = 96;
    const float scale = 1.f / std::sqrt(float(K + kRope));
    float* q = m.random(N * (K + kRope)), *kv = m.random(B * kCache), *w = m.random(kRank);
    float* absorbed = m.random(N * kRank);
    auto* work = m.get<uint8_t>(mla_decode_workspace_bytes(B, H, kRank, splits));
    uint8_t* cache[2];
    float *scales[2], *nope[2], *rope[2], *out[2];
    for (int j = 0; j < 2; ++j) {
        cache[j] = m.get<uint8_t>(B * C * bytes);
        scales[j] = m.get<float>(B * C);
        nope[j] = m.get<float>(N * K);
        rope[j] = m.get<float>(N * kRope);
        out[j] = m.get<float>(N * kRank);
    }
    auto pos = [](int i) { return ((B - 1 - i) * 13) % C; };
    for (int i = 0; i < B; ++i) {
        slots[i].kv[L] = cache[1] + (B - 1 - i) * C * bytes;
        slots[i].scales[L] = scales[1] + (B - 1 - i) * C;
        slots[i].pos = pos(i);
    }
    auto run = [&](int j, int i, bool attend) {
        const SlotBatch batch{j ? slots : nullptr, L};
        const int offset = (B - 1 - i) * C;
        auto* dst = cache[j] + offset * bytes;
        auto* sc = scales[j] + offset;
        auto* qr = rope[j] + i * H * kRope;
        if (!attend)
            mla_prepare_kv_and_rope(q + i * H * (K + kRope), kv + i * kCache, w, dst, sc, nope[j] + i * D, qr,
                                    nullptr, pos(i), C, j ? B : 1, H, kRank, K, kRope, kEps, kTheta, mode, nullptr, batch);
        else
            mla_decode_attend(absorbed + i * H * kRank, qr, dst, sc, nullptr, pos(i), C, j ? B : 1, H, kRank,
                              kRope, scale, mode, work, splits, out[j] + i * H * kRank, nullptr, batch);
    };
    for (int i = 0; i < B; ++i) {
        run(0, i, false);
        run(0, i, true);
    }
    run(1, 0, false);
    run(1, 0, true);
    check(cudaDeviceSynchronize());
    exact("cache vs solo", cache[1], cache[0], B * C * bytes);
    exact("scales vs solo", scales[1], scales[0], B * C);
    exact("nope vs solo", nope[1], nope[0], N * K);
    exact("rope vs solo", rope[1], rope[0], N * kRope);
    exact("attention vs solo", out[1], out[0], N * kRank);
    Error query, attention;
    size_t read = 0;
    for (int i = 0; i < B; ++i) {
        const int row = (B - 1 - i) * C + pos(i);
        read += (pos(i) + 1) * bytes;
        double x[kCache];
        unpack(x, mode, cache[1] + row * bytes, scales[1][row]);
        for (int h = i * H; h < (i + 1) * H; ++h) {
            const float* raw = q + h * (K + kRope);
            double dot = 0;
            for (int d = 0; d < K; ++d) query.add(nope[1][h * K + d], raw[d]);
            for (int d = 0; d < kRope / 2; ++d) {
                const double t = pos(i) * std::pow(double(kTheta), -2. * d / kRope);
                const double a = raw[K + 2 * d], b = raw[K + 2 * d + 1];
                const double u = a * std::cos(t) - b * std::sin(t), v = b * std::cos(t) + a * std::sin(t);
                query.add(rope[1][h * kRope + d], u);
                query.add(rope[1][h * kRope + d + kRope / 2], v);
                dot += u * x[kRank + d] + v * x[kRank + d + kRope / 2];
            }
            for (int d = 0; d < kRank; ++d) dot += absorbed[h * kRank + d] * x[d];
            // Every earlier row was zero, so its contribution to the denominator is one.
            const double weight = 1 / (1 + pos(i) * std::exp(-dot * scale));
            for (int d = 0; d < kRank; ++d) attention.add(out[1][h * kRank + d], weight * x[d]);
        }
    }
    query.report("query vs double", 5.e-6);
    attention.report("attention vs double", 2.e-3);
    profile("prepare", sizeof(float) * (2 * N * (K + kRope) + B * kCache + kRank) + B * bytes,
            [&] { run(1, 0, false); });
    profile("attention", sizeof(float) * N * (2 * kRank + kRope) + read, [&] { run(1, 0, true); });
}
}  // namespace

int main() {
    try {
        kda();
        for (int mode : {kKvModeFp16, kKvModeFp8, kKvModeNvfp4}) mla(mode);
    } catch (const std::exception& e) {
        std::printf("FAIL %s\n", e.what());
        return 1;
    }
    std::printf("%s bailing_hybrid slots\n", failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}
