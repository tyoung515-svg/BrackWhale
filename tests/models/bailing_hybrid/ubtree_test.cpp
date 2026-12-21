// Run with a pack, block width and fresh diagnostic directory or --tree. stdin holds a prefix and anchor.
#include "models/bailing_hybrid/session.hpp"
#include "models/bailing_hybrid/kernels/dflash2.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/platform/file.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>

using namespace basalt;
using namespace basalt::models::bailing_hybrid;

namespace {

void require(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error(msg);
}
void check(cudaError_t e) { require(e == cudaSuccess, cudaGetErrorString(e)); }
void check(model::Result r) { require(r.ok(), r.message); }

// Exact allocations keep the sanitizer guard after each tensor.
struct Buffers {
    std::vector<void*> ptrs;
    void* alloc(size_t bytes) {
        void* p = nullptr;
        check(cudaMalloc(&p, bytes));
        ptrs.push_back(p);
        return p;
    }
    ~Buffers() {
        for (auto* p : ptrs) cudaFree(p);
    }
};

template<class T>
T* upload(Buffers& a, const std::vector<T>& v) {
    auto* addr = static_cast<T*>(a.alloc(v.size() * sizeof(T)));
    check(cudaMemcpy(addr, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return addr;
}

template<class T>
std::vector<T> fetch(const T* src, size_t n) {
    std::vector<T> v(n);
    check(cudaMemcpy(v.data(), src, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}

uint16_t bf16(float x) {
    const auto u = std::bit_cast<uint32_t>(x);
    return (uint16_t) ((u + 32767 + ((u >> 16) & 1)) >> 16);
}

template<class F>
void time_kernel(const char* name, int width, int rows, size_t bytes, F launch) {
    cudaEvent_t first, last;
    check(cudaEventCreate(&first));
    check(cudaEventCreate(&last));
    const int reps = rows > 16 ? 100 : 1000;
    for (int i = 0; i < 10; ++i) launch();
    check(cudaEventRecord(first));
    for (int i = 0; i < reps; ++i) launch();
    check(cudaEventRecord(last));
    check(cudaEventSynchronize(last));
    float ms;
    check(cudaEventElapsedTime(&ms, first, last));
    check(cudaEventDestroy(first));
    check(cudaEventDestroy(last));
    const double us = 1000. * ms / reps;
    require(us > 0., "invalid kernel timing");
    std::cout << name << " block=" << width << " rows=" << rows << " us=" << us
              << " logical_GB/s=" << bytes / (1000. * us) << "\n";
}

void kernel_checks(bool profile = false) {
    std::mt19937 rng(35);
    std::uniform_real_distribution<float> dist(-2.f, 2.f);
    for (auto g : {kLite, kUbTree.runtime(4096, 8), kUbTree}) {
        Buffers a;
        std::vector<float> x(2048 * kHidden + g.taps - 1);
        for (auto& v : x) v = dist(rng);
        const auto* input = upload(a, x);
        for (int n : {1, g.block, 2048}) {
            auto* taps = static_cast<uint16_t*>(a.alloc(n * g.tap_width() * sizeof(uint16_t)));
            for (int t = 0; t < g.taps; ++t)
                df2_capture_tap_bf16(input + t, taps, n, t, g.tap_width(), nullptr);
            auto result = fetch(taps, n * g.tap_width());
            if (profile)
                time_kernel(g.ubtree() ? "UBTree tap" : "Lite tap", g.block, n, n * kHidden * 6,
                            [&] { df2_capture_tap_bf16(input, taps, n, 0, g.tap_width(), nullptr); });
            for (int i = 0; i < n; ++i)
                for (int t = 0; t < g.taps; ++t)
                    for (int j = 0; j < kHidden; ++j)
                        if (result[i * g.tap_width() + t * kHidden + j] != bf16(x[i * kHidden + j + t]))
                            throw std::runtime_error("tap mismatch");
        }
        std::vector<uint16_t> embed(2 * kHidden);
        std::transform(x.begin(), x.begin() + embed.size(), embed.begin(), bf16);
        auto* block = static_cast<float*>(a.alloc(g.block * kHidden * sizeof(float)));
        const auto* embedding = upload(a, embed);
        const auto* anchor = upload(a, std::vector<int32_t>{1});
        auto init = [&] {
            df2_init_block(embedding, anchor, g.ubtree() ? nullptr : input, block, kHidden, g.block, 0, nullptr);
        };
        init();
        if (profile)
            time_kernel(g.ubtree() ? "UBTree init" : "Lite init", g.block, g.block,
                        kHidden * (6 + (g.block - 1) * (g.ubtree() ? 6 : 8)), init);
        auto result = fetch(block, g.block * kHidden);
        for (int j = 0; j < g.block * kHidden; ++j) {
            const float expected = j >= kHidden && !g.ubtree() ? x[j - kHidden] :
                std::bit_cast<float>((uint32_t) embed[(j < kHidden ? kHidden : 0) + j % kHidden] << 16);
            if (result[j] != expected) throw std::runtime_error("embedding mismatch");
        }
    }
    std::cout << "PASS tap and block kernels, random Lite/B8/B16 max abs and rel vs CPU 0\n";
}

// Uniform scores turn visibility into a count. Mark cells on both sides of the prefix and block.
void window_checks() {
    for (int window : {2048, 4096}) for (int width : {8, 16}) {
        auto g = kUbTree.runtime(kContext, width);
        g.window = window;
        const int cap = g.capacity(), stride = g.kv_width(), count = width * stride;
        Buffers a;
        auto* q = upload(a, std::vector<float>(count));
        auto* k = upload(a, std::vector<uint16_t>(cap * stride));
        auto* v = static_cast<uint16_t*>(a.alloc(cap * stride * sizeof(uint16_t)));
        auto* out = static_cast<float*>(a.alloc(count * sizeof(float)));
        auto* pos_dev = static_cast<int32_t*>(a.alloc(sizeof(int32_t)));
        const int cells = window + width;
        const auto n = kernels::gqa_decode_scratch_floats(cells, width, g.heads, kDf2HeadDim);
        auto* scratch = static_cast<float*>(a.alloc(n * sizeof(float)));
        kernels::GqaWindowSeg seg;
        seg.k_cache = k;
        seg.v_cache = v;
        seg.T = seg.hi = width;
        seg.window = g.attention_window();
        seg.cap = cap;
        seg.block = true;
        seg.pos_dev = pos_dev;
        std::vector<uint16_t> values(cap * stride);
        for (int pos : {window - 1, window, window + 1, cap - 1, cap, cap + 1, 2 * cap + 31, kContext - 1}) {
            std::fill(values.begin(), values.end(), 0);
            const int lo = std::max(0, pos - window);
            const int marks[] = {lo, pos - 1, pos, pos + width - 1, lo - 1, pos + width};
            for (int d = 0; d < 6; ++d)
                for (int h = 0; h < g.heads; ++h)
                    values[((marks[d] + cap) % cap) * stride + h * kDf2HeadDim + d] = 0x3c00; // fp16 one
            check(cudaMemcpy(v, values.data(), values.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
            check(cudaMemcpy(pos_dev, &pos, sizeof(pos), cudaMemcpyHostToDevice));
            kernels::gqa_window_attn_segs(q, g.heads, g.kv_heads, kDf2HeadDim, &seg, 1, scratch, cells, out, nullptr);
            const auto result = fetch(out, count);
            for (int i = 0; i < count; ++i) {
                const float expected = i % kDf2HeadDim < 4 ? 1.f / (pos - lo + width) : 0.f;
                require(std::abs(result[i] - expected) < 1.e-9f, "wrong prefix or block at " + std::to_string(pos));
            }
        }
        std::cout << "PASS GQA prefix boundaries W" << window << " B" << width << "\n";
    }
}

struct Chain {
    std::vector<int32_t> ids;
    std::vector<float> conf;
    bool operator==(const Chain&) const = default;
};

Chain proposal(Session& s, int pos, int32_t anchor, int count) {
    Chain c;
    c.ids.resize(count);
    c.conf.resize(count);
    int n = 0;
    check(s.draft_begin(anchor, pos, count));
    check(s.draft_end(c.ids.data(), c.conf.data(), count, n, {}));
    require(n > 0 && n <= count, "invalid proposal width");
    c.ids.resize(n);
    c.conf.resize(n);
    return c;
}

Chain draft(Session& s, int pos, int32_t anchor, int count) {
    auto c = proposal(s, pos, anchor, count);
    require((int) c.ids.size() == count, "short chain");
    for (int i = 0; i < count; ++i)
        require(c.ids[i] >= 0 && c.ids[i] < kVocab && c.conf[i] > 0 && c.conf[i] <= 1, "invalid proposal");
    return c;
}

void tree_replay(Session& s, int width, const std::vector<int32_t>& ids) {
    require(s.preserve_draft_tree(), "expected tree mode");
    model::PrefillRequest prefix;
    prefix.tokens = ids.data();
    prefix.n_tokens = (int) ids.size() - 1;
    const int pos = prefix.n_tokens;
    auto tree = [&](int p, int32_t anchor) {
        auto c = proposal(s, p, anchor, width - 1);
        require(c.conf.front() == 2.f, "missing tree marker");
        return c;
    };
    std::vector<int32_t> picks(width);
    std::vector<float> bias(kVocab), reference(kVocab), actual(kVocab);
    // Force a miss, then the first child twice, then probe for a non-first child.
    bool branched = false;
    for (int i = -2; i < width - 1; ++i) {
        check(s.prefill_chunk(prefix));
        auto c = tree(pos, ids.back());
        if (i >= (int) c.ids.size()) break;
        int32_t force = c.ids[std::max(i, 0)];
        if (i == -2) {
            force = 0;
            while (force == ids.back() || std::find(c.ids.begin(), c.ids.end(), force) != c.ids.end()) ++force;
        }
        require(force >= 0 && force < kVocab, "bad draft ID");
        bias[force] = 1.e5f;
        check(s.set_logit_bias(bias.data()));
        int accepted = -1;
        c.ids.insert(c.ids.begin(), ids.back());
        model::DecodeRequest r;
        r.tokens = c.ids.data();
        r.n_tokens = (int) c.ids.size();
        r.pos = pos;
        r.row_tokens = picks.data();
        r.tree_accepted = &accepted;
        check(s.decode_window(r));
        check(s.set_logit_bias(nullptr));
        bias[force] = 0;
        require(accepted >= 0 && accepted < r.n_tokens && picks[0] == force, "tree walk failed");
        if (i == -1 || i == 0) {
            require(accepted > 0, "first child rejected");
            const int keep = 1;
            model::ModelSession* sessions[] = {&s};
            if (i == -1) check(s.decode_kept(sessions, &keep, 1));
            model::DecodeRequest next;
            next.tokens = picks.data();
            next.n_tokens = 1;
            next.pos = pos + keep;
            next.logits = i == -1 ? reference.data() : actual.data();
            check(s.decode_window(next));
            if (i == 0) require(actual == reference, "implicit tree rollback differs from decode_kept");
            continue;
        }
        if (i == -2) require(accepted == 0, "unexpected child on a miss");
        else if (!accepted || force == c.ids[1]) continue;
        else branched = true;
        auto consumed = ids;
        consumed.insert(consumed.end(), picks.begin(), picks.begin() + accepted);
        const int end = (int) consumed.size();
        const auto after = tree(end, picks[accepted]);
        check(s.set_history(consumed.data(), end));
        require(tree(end, picks[accepted]) == after, "tree draft differs after restoring consumed inputs");
        if (branched) break;
    }
    require(!s.running_restored(pos, nullptr).ok(), "accepted target-only restore");
    check(s.running_restored(0, nullptr));
    check(s.set_history(nullptr, 0));
    std::cout << "PASS tree replay B" << width << " non-first child exercised=" << branched << "\n";
}

// Replay the same device inputs through the sequential implementation of candidate_path.
void serial(const Model& m, const Chain& expected, int32_t anchor, const std::string& dir) {
    const int n = (int) expected.ids.size();
    auto read = [&](const char* file, int count) {
        std::vector<float> data(count);
        std::FILE* f = platform::open_file_utf8(dir + "/" + file, "rb");
        require(f != nullptr, file);
        const size_t nr = std::fread(data.data(), sizeof(float), count, f);
        std::fclose(f);
        require(nr == data.size(), file);
        return data;
    };
    Buffers arena;
    auto* ids = static_cast<int32_t*>(arena.alloc(n * sizeof(int32_t)));
    auto* conf = static_cast<float*>(arena.alloc(n * sizeof(float)));
    auto* lp = upload(arena, read("unary", n * kernels::kLogprobStride));
    auto* proj = upload(arena, read("projected", n * kDf2SelRank));
    const auto& w = m.dflash2_weights();
    kernels::candidate_path(lp, kernels::kLogprobStride, 64, proj, w.pred, w.succ, kDf2SelRank,
                            upload(arena, std::vector<int32_t>{anchor}), n, ids, conf, {}, nullptr,
                            w.unary_scale, w.correction_scale);
    require(Chain{fetch(ids, n), fetch(conf, n)} == expected, "pair and serial walk differ");
}

void replay(Session& s, int width) {
    std::vector<int32_t> tokens(width + 1), picks(width);
    for (int i = 0; i <= width; ++i) tokens[i] = 312 + 37 * i;
    auto verify = [&](int pos, int n) {
        model::DecodeRequest r;
        r.tokens = tokens.data() + pos;
        r.n_tokens = n;
        r.pos = pos;
        r.row_tokens = picks.data();
        check(s.decode_window(r));
    };
    auto read = [&](int row) {
        std::vector<float> logits(kVocab);
        check(s.copy_logits(row, logits.data()));
        return logits;
    };
    model::ModelSession* sessions[] = {&s};
    for (int keep = 0; keep <= width; ++keep) {
        verify(0, width);
        check(s.decode_kept(sessions, &keep, 1));
        const auto after = draft(s, keep, tokens[keep], width - 1);
        verify(keep, 1);
        const auto actual = read(0);
        for (int i = 0; i < keep; ++i) verify(i, 1);
        if (keep) require(draft(s, keep, tokens[keep], width - 1) == after, "stale draft cells");
        verify(keep, 1);
        require(read(0) == actual, "replay failed at keep " + std::to_string(keep));
    }
    verify(0, width);
    std::vector<std::vector<float>> rows;
    for (int i = 0; i < width; ++i) rows.push_back(read(i));
    draft(s, width, tokens.back(), width - 1);
    for (int i = 0; i < width; ++i) {
        require(read(i) == rows[i], "draft overwrote logits");
        int32_t token = -1;
        check(s.resample_row(i, nullptr, nullptr, token));
        require(token == picks[i], "resample mismatch");
    }
    const auto reference = picks;
    for (int n = 1; n <= width; ++n) {
        for (int pass = 0; pass < 3; ++pass) {   // warm, capture, replay
            verify(0, n);
            require(std::equal(picks.begin(), picks.begin() + n, reference.begin()),
                    "target picks changed at width " + std::to_string(n));
        }
    }
    require(!s.running_restored(width, nullptr).ok(), "accepted target-only restore");
    std::vector<int32_t> long_prompt(4095, 11);
    model::PrefillRequest r;
    r.tokens = long_prompt.data();
    r.n_tokens = (int) long_prompt.size();
    check(s.prefill_chunk(r));
    draft(s, 4095, tokens.front(), 1);
    std::cout << "PASS all widths and keeps through " << width
              << ", retained rows, restore refusal, 2048 boundary and context tail\n";
}
}  // namespace

int main(int argc, char** argv) try {
    if (argc == 2 && std::string(argv[1]) == "--windows") {
        check(cudaSetDevice(0));
        window_checks();
        return 0;
    }
    if (argc == 2 && (std::string(argv[1]) == "--kernels" || std::string(argv[1]) == "--time")) {
        check(cudaSetDevice(0));
        kernel_checks(std::string(argv[1]) == "--time");
        return 0;
    }
    require(argc == 4 || argc == 5, "expected pack, width, dump directory or --tree [full]");
    const int width = std::stoi(argv[2]);
    require(width == 8 || width == 16, "invalid block width");
    check(cudaSetDevice(0));
    kernel_checks();
    Model m(true, argc == 5 ? "none" : "data/draft-vocab/bailing_hybrid-49k.txt");
    model::LoadRequest req;
    req.paths = {argv[1]};
    req.max_context = 4096;
    req.spec = width;
    req.kv = "nvfp4";
    req.draft = true;
    const bool tree = std::string(argv[3]) == "--tree";
    if (!tree) req.diag_dump = argv[3];
    std::vector<std::unique_ptr<model::ModelSession>> sessions;
    core::Loader loader;
    core::LoadPlan plan;
    std::string err;
    require(loader.prepare({0}, err), err);
    check(m.plan(req, plan, sessions));
    require(loader.run(plan, err), err);
    loader.release_staging();
    check(m.attach(req, sessions));
    require(m.df2_geometry().block == width && m.draft_vocab_size() == (argc == 5 ? kVocab : 49152), "geometry");
    auto& s = static_cast<Session&>(*sessions.at(0));
    std::vector<int32_t> ids;
    for (int32_t id; std::cin >> id;) ids.push_back(id);
    require(ids.size() >= 2 && ids.size() <= 2049, "expected a one-chunk prefix and anchor");
    if (tree) {
        tree_replay(s, width, ids);
        check(cudaDeviceSynchronize());
        return 0;
    }
    model::PrefillRequest r;
    r.tokens = ids.data();
    r.n_tokens = (int) ids.size() - 1;
    check(s.prefill_chunk(r));
    serial(m, draft(s, r.n_tokens, ids.back(), width - 1), ids.back(), req.diag_dump);
    std::cout << "PASS first block and serial vs pair chain B" << width << "\n";
    if (argc == 4) replay(s, width);
    check(cudaDeviceSynchronize());
    return 0;
} catch (const std::exception& e) {
    std::cout << "FAIL " << e.what() << "\n";
    return 1;
}
