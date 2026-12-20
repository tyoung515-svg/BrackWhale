// Host-only. Optional arguments are real UBTree, Lite or self-draft packs.
#include "models/bailing_hybrid/session.hpp"
#include "basalt/core/alloc_granule.hpp"
#include "basalt/program/options.hpp"

#include <cstdio>
#include <stdexcept>

namespace basalt::models::bailing_hybrid {
std::unique_ptr<model::ModelAdapter> make_adapter();

namespace {
constexpr uint64_t kPage = 2ull << 20;
constexpr size_t kTarget = 200 * kPage;  // supplied in place of the device-dependent GEMM and target scratch

void check(bool ok, const std::string& why) {
    if (!ok) throw std::runtime_error(why);
}

model::CardMemory boundary(const Pack& p, int slots, int spec, int64_t floor = 0, uint64_t page = kPage) {
    model::LoadRequest req;
    req.sessions = slots;
    req.spec = spec;
    req.draft = spec >= 2;
    req.kv_floor = floor;
    req.vram_reserve_given = true;
    req.vram_reserve_mib = 64;
    model::CardMemory c;
    auto plan = [&] { return plan_card(p, req, kContext, kKvModeNvfp4, 49152, page, kTarget, c); };
    check(!plan().empty(), "empty card must refuse");
    check(c.reserve == 64ull << 20 && c.experts == kRouted && c.expert_bytes == kExpertBytes, "reserve and experts");
    c.free = c.weights + c.expert_bytes + c.kv + c.workspace + c.runtime + c.reserve;
    check(plan().empty(), "exact fit refused");
    --c.free;
    check(plan().find("bytes including reserve") != std::string::npos, "one byte short accepted");
    return c;
}

void slots(const Pack& p) {
    const auto solo = boundary(p, 1, 0);
    const auto cells = Session::kv_per_token(kKvModeNvfp4) * kContext;
    const auto one = core::kv_pages(Session::recurrent_bytes(), kPage) +
                     kMlaLayers * core::kv_pages(cells / kMlaLayers, kPage);
    check(solo.workspace == kTarget && solo.kv == core::cuda_malloc_bytes(Session::recurrent_bytes() + cells),
          "raw target cache");
    for (int n : {2, 16}) {
        const auto elastic = boundary(p, n, 16);
        const auto full = boundary(p, n, 16, core::kKvFloorFull);
        check(elastic.kv == one && elastic.kv_full == n * one && full.kv == n * one, "elastic and full pool");
        check(boundary(p, n, 16, 2 * kContext).kv == 2 * one, "two-context floor");
        check(boundary(p, n, 16, 0, 0).kv == n * (Session::recurrent_bytes() + cells), "without VMM");
        check(elastic.weights == solo.weights && elastic.workspace == kTarget &&
              full.weights == solo.weights && full.workspace == kTarget, "pooled load retained a drafter");
    }
}

void real_pack(const char* path) {
    Pack p;
    std::string err;
    if (!p.open(path, err)) throw std::runtime_error(err);
    slots(p);
    auto adapter = make_adapter();
    const int width = p.has_dflash2 ? p.df2_default_block : kSelfRows;
    for (int n : {1, 16}) {
        for (int spec : {-1, 0, 1, 8, 16}) {
            auto o = adapter->make_options();
            o->model = path;
            o->kv = "nvfp4";
            o->batch = n > 1 ? n : 0;
            o->spec_given = spec >= 0;
            o->spec = spec;
            o->suffix_draft = 3;
            o->prompt_cache = 2;
            check(!adapter->finish_flags(*o), "flags rejected");
            const int limit = p.has_dflash2 ? p.df2.block : kSelfRows;
            const int expected = n > 1 ? 0 : spec < 0 ? width : std::min(limit, spec);
            check(o->spec == expected && o->suffix_draft == (n > 1 ? 0 : 3), "slot draft policy");
            check(o->prompt_cache == (p.df2.ubtree() && expected >= 2 ? 0 : 2), "cache policy");
        }
    }
    const auto raw = boundary(p, 1, 1);
    const auto solo = boundary(p, 1, width);
    check(raw.workspace == kTarget && solo.weights > raw.weights && solo.kv == raw.kv, "solo weight and target KV");
    const auto kind = p.has_dflash2 ? DraftKind::DFlash2 : DraftKind::Self;
    const auto g = p.df2.runtime(kContext, width);
    const size_t extra = Session::draft_workspace_bytes(kind, g, p.dflash2_has_selector ? 49152 : 0);
    check(extra && solo.workspace == kTarget + extra, "solo draft allocation");
    if (p.has_dflash2)
        check(extra >= size_t(g.capacity()) * g.kv_width() * 2 * kDf2Layers * sizeof(uint16_t), "missing draft KV");
    std::printf("PASS admission %s, draft arena %zu bytes\n", path, extra);
}
}  // namespace
}  // namespace basalt::models::bailing_hybrid

int main(int argc, char** argv) {
    using namespace basalt::models::bailing_hybrid;
    slots(Pack{});
    for (int spec : {8, 16}) {
        const auto bytes = [=](int ctx) {
            return Session::draft_workspace_bytes(DraftKind::DFlash2, kUbTree.runtime(ctx, spec), 49152);
        };
        check(bytes(4096) - bytes(2048) == 2048ull * 40960, "UBTree ring growth");
        check(bytes(kContext) > (5ull << 30), "full prefix and guard");
    }
    for (int i = 1; i < argc; ++i) real_pack(argv[i]);
    std::puts("PASS cache budgets");
}
