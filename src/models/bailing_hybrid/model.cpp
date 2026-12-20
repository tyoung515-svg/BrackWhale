#include "models/bailing_hybrid/model.hpp"
#include "models/bailing_hybrid/kernels/draft_ops.hpp"
#include "models/bailing_hybrid/session.hpp"

#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/log.hpp"
#include "basalt/model/memory_plan.hpp"
#include "basalt/models/vram_reserve.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/program/flag_rules.hpp"
#include "basalt/program/options.hpp"

#include <algorithm>
#include <charconv>
#include <string_view>

namespace basalt::models::bailing_hybrid {
namespace {

constexpr char kLog[] = "basalt bailing_hybrid";
constexpr uint64_t kRuntimeBytes = 512ull << 20;   // graphs, lazy kernel loads and sampler

model::Result fail(const std::string& why) { return {model::Status::Error, "bailing_hybrid: " + why}; }

program::VramReserve reserve(const model::LoadRequest& req) {
    return program::resolve_vram_reserve(req.vram_reserve_given, req.vram_reserve_mib, kBailingHybridReserve.mib, 0);
}

std::string shipped_draft_vocab() {
    constexpr char file[] = "data/draft-vocab/bailing_hybrid-49k.txt";
    uint64_t bytes = 0;
    if (platform::file_size(file, bytes)) return file;
    const std::string exe = platform::module_path();
    const std::string beside = exe.substr(0, exe.find_last_of("/\\") + 1) + file;
    if (platform::file_size(beside, bytes)) return beside;
    const std::string root = platform::install_root();
    const std::string installed = root + "/" + file;
    return !root.empty() && platform::file_size(installed, bytes) ? installed : "";
}

// Keep file order for ties. The list may use commas as well as whitespace.
std::string load_draft_vocab(const std::string& option, bool enabled, std::vector<int32_t>& ids) {
    ids.clear();
    if (option == "none" || (!enabled && option.empty())) return {};
    const std::string path = option.empty() ? shipped_draft_vocab() : option;
    if (path.empty()) return {};
    std::string err;
    const auto file = platform::MappedFile::open_ro(path, &err);
    if (!file) return "--draft-vocab: " + err;
    const std::string prefix = "--draft-vocab " + path + ": ";
    std::string_view text(reinterpret_cast<const char*>(file->data()), file->size());
    std::vector<char> seen(kVocab);
    constexpr char separators[] = " \t\r\n\v\f,";
    while (!text.empty()) {
        const size_t start = text.find_first_not_of(separators);
        if (start == text.npos) break;
        text.remove_prefix(start);
        if (text.front() == '#') {
            text.remove_prefix(std::min(text.find('\n'), text.size()));
            continue;
        }
        const size_t len = std::min(text.find_first_of(separators), text.size());
        int32_t id;
        const auto [end, ec] = std::from_chars(text.data(), text.data() + len, id);
        if (ec != std::errc{} || end != text.data() + len) return prefix + "invalid token ID";
        if (id < 0 || id >= kVocab) return prefix + "token out of range: " + std::to_string(id);
        if (seen[id]) return prefix + "duplicate token: " + std::to_string(id);
        seen[id] = 1;
        ids.push_back(id);
        text.remove_prefix(len);
    }
    if (ids.empty() || ids.size() > kVocab || ids.size() % 64)
        return prefix + "expected a positive multiple of 64 tokens up to " + std::to_string(kVocab);
    if (!enabled || ids.size() == kVocab) ids.clear();
    return {};
}

struct DraftPlan {
    DraftKind kind;
    int window;
};

DraftPlan draft_plan(const Pack& pack, const model::LoadRequest& req) {
    if (req.sessions > 1) return {DraftKind::None, 1};
    if (pack.has_dflash2) {
        const int width = std::clamp(req.spec, 1, pack.df2.block);
        return {width > 1 ? DraftKind::DFlash2 : DraftKind::None, width};
    }
    if (pack.has_draft && req.spec >= 2) return {DraftKind::Self, std::min(req.spec, kSelfRows)};
    return {DraftKind::None, 1};
}

uint64_t draft_bytes(const Pack& pack, DraftKind kind) {
    if (kind == DraftKind::DFlash2) return pack.dflash2_weight_bytes();
    return kind == DraftKind::Self ? pack.draft_weight_bytes() : 0;
}

uint64_t model_weight_bytes(const Pack& pack, DraftKind kind, int vocab) {
    uint64_t bytes = pack.weight_bytes() + Model::kMlaSplitBytes;
    if (kind == DraftKind::None) return bytes;
    // The dense section starts at the next arena boundary after the drafter's scales.
    bytes += (draft_bytes(pack, kind) + 255) & ~uint64_t(255);
    if (vocab == kVocab) return bytes;
    // At attach, only the last plane (BF16 scales) can end between arena boundaries.
    return ((bytes + 255) & ~uint64_t(255)) + vocab * (kHidden + sizeof(float) + sizeof(int32_t) + sizeof(uint16_t));
}

// One fixed recurrent region and one contiguous range per MLA layer and
// scale plane. Each range maps whole pages independently (Session::init).
core::KvFloorShape pool_shape(int slots, int context, int mode, uint64_t granule) {
    return {"", {slots, context, [=](int64_t positions) {
        const uint64_t cache = core::kv_pages(positions * Session::row_bytes(mode), granule);
        const uint64_t scales = mode == kKvModeFp8 ? core::kv_pages(positions * sizeof(float), granule) : 0;
        return core::kv_pages(Session::recurrent_bytes(), granule) + kMlaLayers * (cache + scales);
    }}};
}

// Query device-dependent sizes only on the real plan and load paths.
std::string budget(const Pack& pack, const model::LoadRequest& req, int context, int kv_mode, int draft_vocab,
                   model::CardMemory& c) {
    const auto plan = draft_plan(pack, req);
    const auto g = pack.df2.runtime(context, plan.window);
    const auto target = Session::target_workspace_bytes(context, plan.kind, g, req.sessions);
    const auto granule = req.sessions > 1 && core::vmm::supported() ? core::vmm::granularity() : 0;
    return plan_card(pack, req, context, kv_mode, draft_vocab, granule, target, c);
}

std::string check_request(const model::LoadRequest& req, int64_t ctx, const std::string& kv) {
    if (req.paths.size() != 1) return "expected one .basalt pack";
    if (req.gpus.cards.size() > 1) return "requires one GPU";
    if (req.sessions < 1 || req.sessions > kMaxSlots) return "expected 1 to " + std::to_string(kMaxSlots) + " slots";
    if (ctx < 1 || ctx > kContext) return "context must be between 1 and " + std::to_string(kContext);
    if (Session::kv_mode(kv) < 0) return "expected fp16, fp8 or nvfp4 KV";
    return {};
}

}  // namespace

std::string plan_card(const Pack& pack, const model::LoadRequest& req, int context, int kv_mode, int draft_vocab,
                      uint64_t granule, size_t target_workspace, model::CardMemory& c) {
    const auto plan = draft_plan(pack, req);
    const auto kind = plan.kind;
    c.role = "main";
    c.reserve = (uint64_t) reserve(req).mib << 20;
    c.experts = c.experts_full = kRouted;
    c.expert_bytes = kExpertBytes;
    c.weights = core::cuda_malloc_bytes(kExpertBytes + model_weight_bytes(pack, kind, draft_vocab)) - kExpertBytes;
    c.kv_per_token = Session::kv_per_token(kv_mode);
    c.kv = c.kv_full = core::cuda_malloc_bytes(Session::recurrent_bytes() + c.kv_per_token * context);
    if (req.sessions > 1) {
        const auto shape = pool_shape(req.sessions, context, kv_mode, granule);
        c.kv_full = shape.plan.bytes(core::kKvFloorFull);
        c.kv = granule ? std::max(shape.plan.conv(context), shape.plan.bytes(req.kv_floor)) : c.kv_full;
    }
    c.workspace = target_workspace + Session::draft_workspace_bytes(kind, pack.df2.runtime(context, plan.window),
                                                                   pack.dflash2_has_selector ? draft_vocab : 0);
    c.runtime = kRuntimeBytes;
    const auto need = c.used() + c.reserve;
    if (need <= c.free) return {};
    return "all weights, experts, cache and workspace require " + std::to_string(need) +
           " bytes including reserve, " + std::to_string(c.free) + " free";
}

uint64_t Model::weight_bytes() const { return model_weight_bytes(pack_, draft_kind_, draft_vocab_size()); }

void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& out, const std::string& draft_vocab) {
    out.context = ask.context ? ask.context : program::kDefaultContext;
    out.longest = kContext;
    out.kv = ask.kv.empty() ? "fp16" : ask.kv;
    if (ask.cards.size() != 1) {
        out.reason = "bailing_hybrid requires one GPU";
        return;
    }
    out.why = check_request(ask.req, out.context, out.kv);
    if (!out.why.empty()) return;
    struct Read {
        Pack pack;
        std::string err;
        int vocab = kVocab;
    };
    const auto& r = ask.reads->get<Read>([&](Read& read) {
        if (!read.pack.open(ask.req.paths.front(), read.err)) return;
        const auto kind = draft_plan(read.pack, ask.req).kind;
        std::vector<int32_t> ids;
        read.err = load_draft_vocab(draft_vocab, kind != DraftKind::None, ids);
        if (!read.err.empty()) return;
        if (!ids.empty()) read.vocab = (int) ids.size();
        // Check the directory once for the dry run, without retaining or reading the payload.
        if (kind == DraftKind::Self && read.pack.file.find("draft/donor")) {
            DonorTable donor;
            donor.open(read.pack.file, read.err);
        }
    });
    if (!r.err.empty()) {
        out.reason = r.err;
        return;
    }
    const auto& room = ask.cards.front();
    auto& c = out.cards.emplace_back();
    c.device = room.device;
    c.visible = room.visible;
    c.total = room.total;
    c.free = room.free;
    c.reclaimed = room.reclaimed;
    out.why = budget(r.pack, ask.req, (int) out.context, Session::kv_mode(out.kv), r.vocab, c);
    out.experts_total = c.experts;
    out.experts_total_bytes = c.expert_bytes;
}

model::Result Model::plan(const model::LoadRequest& req, core::LoadPlan& reads,
                          std::vector<std::unique_ptr<model::ModelSession>>&) {
    const int64_t ctx = req.max_context ? req.max_context : program::kDefaultContext;
    std::string err = check_request(req, ctx, req.kv);
    if (!err.empty()) return fail(err);
    context_ = (int) ctx;
    slots_ = req.sessions;
    batch_.set_slots(slots_);
    if (slots_ > 1) log::info(kLog, "%d slots, speculative decoding disabled", slots_);
    const int kv_mode = Session::kv_mode(req.kv);
    fp8_ = kv_mode == kKvModeFp8;
    if (!pack_.open(req.paths.front(), err)) return fail(err);
    const auto plan = draft_plan(pack_, req);
    draft_kind_ = plan.kind;
    spec_window_ = plan.window;
    err = load_draft_vocab(draft_vocab_file_, draft_on(), draft_ids_host_);
    if (!err.empty()) return fail(err);
    output_draft_.rows = (int) draft_ids_host_.size();
    if (draft_kind_ == DraftKind::Self && pack_.file.find("draft/donor") && !donor_table_.open(pack_.file, err))
        return fail(err);

    int dev = 0;
    size_t free = 0, total = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || core::gpu_mem_info(&free, &total) != cudaSuccess)
        return fail("cannot query device memory");
    model::CardMemory c;
    c.free = free;
    err = budget(pack_, req, context_, kv_mode, draft_vocab_size(), c);
    program::log_vram_reserve(kLog, reserve(req));
    log::info(kLog, "weight_bytes=%llu expert_bytes=%llu kv_bytes=%llu workspace_bytes=%llu runtime_bytes=%llu "
                    "host_weight_bytes=0 host_embedding_bytes=0 spill_bytes=0",
              (unsigned long long) weight_bytes(), (unsigned long long) kExpertBytes, (unsigned long long) c.kv,
              (unsigned long long) c.workspace, (unsigned long long) c.runtime);
    log::info(kLog, "draft_weight_bytes=%llu donor_ram_bytes=%llu draft_vocab=%d",
              (unsigned long long) (weight_bytes() - pack_.weight_bytes() - kMlaSplitBytes),
              (unsigned long long) donor_table_.bytes(), draft_vocab_size());
    if (draft_kind_ == DraftKind::DFlash2) {
        const auto g = df2_geometry();
        log::info(kLog, "dflash2_version=%d block=%d window=%d ring=%d selector_top_k=%d",
                  g.version, g.block, g.window, g.capacity(), pack_.dflash2_has_selector ? g.top_k : 0);
    }
    if (!err.empty()) return {model::Status::Refused, "bailing_hybrid: " + err};
    try {
        arena_ = std::make_unique<core::DeviceArena>(kExpertBytes + weight_bytes(), dev);
        auto* experts = static_cast<uint8_t*>(arena_->alloc(kExpertBytes));
        auto* split = static_cast<uint16_t*>(arena_->alloc(kMlaSplitBytes));
        auto* draft = static_cast<uint8_t*>(arena_->alloc(draft_bytes(pack_, draft_kind_)));
        auto* dense = static_cast<uint8_t*>(arena_->alloc(pack_.weight_bytes()));
        if (!pack_.bind(weights_, dense, err)) return fail(err);
        // Keep the pack's interleaved projections intact. Decode reads contiguous K and V planes.
        for (int i = 0; i < kMlaLayers; ++i) {
            auto& a = weights_.layers[(i + 1) * kPeriod - 1].mla;
            kv_b_[i] = a.uk;
            a.uk = split + i * 2 * kInner * kRank;
            a.uv = a.uk + kInner * kRank;
        }
        auto* table = reinterpret_cast<unsigned long long*>(dense + pack_.dense_bytes + 2 * pack_.scale_count);
        core::LoadItem item;
        item.file = reads.file(pack_.file.path());
        item.device = dev;
        item.off = pack_.file.find("gguf")->offset;
        item.bytes = pack_.dense_bytes;
        item.dev = dense;
        reads.add(item);
        if (draft_on()) {
            const bool df2 = draft_kind_ == DraftKind::DFlash2;
            if (df2) {
                if (!pack_.bind_dflash2(dflash2_weights_, draft, err)) return fail(err);
            } else if (!pack_.bind_draft(draft_weights_, draft, err)) return fail(err);
            const auto* section = pack_.file.find(df2 ? "dflash2/weights" : "draft/weights");
            item.off = section->offset;
            item.bytes = section->bytes;
            item.dev = draft;
            reads.add(item);
        }
        item.bytes = kBlob * kExperts;
        for (int i = 1; i < kLayers; ++i) {
            auto& w = weights_.layers[i];
            const size_t off = (i - 1) * item.bytes;
            item.off = pack_.file.find("experts")->offset + off;
            item.dev = experts + off;
            reads.add(item);
            w.experts = experts + off;
            w.expert_ptrs = table + (i - 1) * kExperts;
        }
    } catch (const core::CudaError& e) {
        return fail(e.what());
    }
    return {};
}

model::Result Model::attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    if (!arena_) return fail("no weight plan");
    try {
        constexpr size_t plane = kDim * kRank * sizeof(uint16_t);
        std::array<unsigned long long, kRouted> ptrs;
        size_t converted = 0;
        auto convert = [&](const Fp8Matrix& m) {
            if (!m.codes || !m.row_scales || !m.w_scales_bf16 || m.rows <= 0) return false;
            kernels::to_bf16(m.row_scales, m.w_scales_bf16, m.rows, nullptr);
            converted += m.rows;
            return true;
        };
        if (!convert(weights_.output)) return fail("missing output scales");
        if (!draft_ids_host_.empty()) {
            const int n = draft_vocab_size();
            auto* codes = static_cast<uint8_t*>(arena_->alloc((size_t) n * kHidden));
            auto* scales = static_cast<float*>(arena_->alloc(n * sizeof(float)));
            auto* ids = static_cast<int32_t*>(arena_->alloc(n * sizeof(int32_t)));
            auto* bf16 = static_cast<uint16_t*>(arena_->alloc(n * sizeof(uint16_t)));
            if (cudaMemcpy(ids, draft_ids_host_.data(), n * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess)
                return fail("cannot upload draft vocabulary");
            const auto& src = weights_.output;
            gather_fp8_rows(src.codes, src.row_scales, src.w_scales_bf16, ids, codes, scales, bf16, n, kHidden, nullptr);
            if (cudaGetLastError() != cudaSuccess) return fail("cannot gather draft head");
            output_draft_ = {codes, scales, bf16, n, kHidden};
            draft_vocab_ids_ = ids;
            std::vector<int32_t>().swap(draft_ids_host_);
        }
        for (int i = 0; i < kLayers; ++i) {
            const auto& l = weights_.layers[i];
            if (!convert(l.gate) || !convert(l.up) || !convert(l.down)) return fail("missing FFN scales");
            if (is_mla(i)) {
                const auto& a = l.mla;
                const auto* src = reinterpret_cast<const uint8_t*>(kv_b(i / kPeriod));
                if (!src || !a.uk || a.uv != a.uk + kInner * kRank ||
                    cudaMemcpy2D(a.uk, plane, src, 2 * plane, plane, kHeads, cudaMemcpyDeviceToDevice) != cudaSuccess ||
                    cudaMemcpy2D(a.uv, plane, src + plane, 2 * plane, plane, kHeads, cudaMemcpyDeviceToDevice) != cudaSuccess)
                    return fail("cannot split mla_kv_b at layer " + std::to_string(i));
            } else {
                const auto& a = l.kda;
                for (const auto* m : {&a.q, &a.k, &a.v, &a.f, &a.g, &a.o})
                    if (!convert(*m)) return fail("missing KDA scales");
            }
            if (i)
                for (int e = 0; e < kExperts; ++e)
                    ptrs[(i - 1) * kExperts + e] = reinterpret_cast<uintptr_t>(l.experts + e * kBlob);
        }
        size_t expected = pack_.scale_count;
        if (draft_kind_ == DraftKind::DFlash2) {
            expected += pack_.dflash2_scale_count;
            if (!convert(dflash2_weights_.fc)) return fail("missing dflash2 projection scales");
            for (const auto& l : dflash2_weights_.layers)
                for (const auto* matrix : {&l.q, &l.k, &l.v, &l.o, &l.gate, &l.up, &l.down})
                    if (!convert(*matrix)) return fail("missing dflash2 layer scales");
            if (dflash2_weights_.has_selector && !convert(dflash2_weights_.sel_h))
                return fail("missing dflash2 selector scales");
        }
        if (converted != expected ||
            cudaMemcpy(weights_.layers[1].expert_ptrs, ptrs.data(), sizeof(ptrs), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaStreamSynchronize(nullptr) != cudaSuccess || cudaGetLastError() != cudaSuccess)
            return fail("cannot prepare FP8 scales, MLA projections and expert pointers");
    } catch (const core::CudaError& e) {
        return fail(e.what());
    }
    const int mode = Session::kv_mode(req.kv);
    Session* first = nullptr;
    for (int i = 0; i < slots_; ++i) {
        auto session = std::make_unique<Session>(*this, mode, req.diag_dump);
        if (auto r = session->init(first, i); !r.ok()) return r;
        if (!first) first = session.get();
        sessions.push_back(std::move(session));
    }
    if (slots_ > 1 && core::vmm::supported()) {
        size_t free = 0, total = 0;
        if (core::gpu_mem_info(&free, &total) != cudaSuccess) return fail("cannot size the KV pool");
        const auto keep = ((uint64_t) reserve(req).mib << 20) + kRuntimeBytes;
        const uint64_t room = free > keep ? free - keep : 0;
        const auto shape = pool_shape(slots_, context_, mode, core::vmm::granularity());
        std::string err = core::kv_pool_context_refusal("", shape.plan, room);
        if (!err.empty()) return {model::Status::Refused, err};
        pool_.pool.set_budget(room);
        if (!core::hold_kv_floor(pool_, req.kv_floor, shape, room, err)) return {model::Status::Refused, err};
        log::info(kLog, "KV pool %llu MiB for %d slots", (unsigned long long) (room >> 20), slots_);
    }
    return {};
}

}  // namespace basalt::models::bailing_hybrid
