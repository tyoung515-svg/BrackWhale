#include "models/bailing_hybrid/model.hpp"
#include "models/bailing_hybrid/session.hpp"

#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/log.hpp"
#include "basalt/model/memory_plan.hpp"
#include "basalt/models/vram_reserve.hpp"
#include "basalt/program/flag_rules.hpp"
#include "basalt/program/options.hpp"

#include <algorithm>

namespace basalt::models::bailing_hybrid {
namespace {

constexpr char kLog[] = "basalt bailing_hybrid";

model::Result fail(const std::string& why) { return {model::Status::Error, "bailing_hybrid: " + why}; }

program::VramReserve reserve(const model::LoadRequest& req) {
    return program::resolve_vram_reserve(req.vram_reserve_given, req.vram_reserve_mib, kBailingHybridReserve.mib, 0);
}

// The dry run and load budget the same arenas, including the optional draft workspace.
void budget(const Pack& pack, const model::LoadRequest& req, int context, int kv_mode, model::CardMemory& c) {
    const bool draft_enabled = pack.has_draft && req.spec >= 2;
    const uint64_t draft_bytes = draft_enabled ? pack.draft_weight_bytes() : 0;
    c.role = "main";
    c.reserve = (uint64_t) reserve(req).mib << 20;
    c.experts = c.experts_full = kRouted;
    c.expert_bytes = kExpertBytes;
    c.weights = core::cuda_malloc_bytes(kExpertBytes + Model::kMlaSplitBytes + pack.weight_bytes() + draft_bytes) - kExpertBytes;
    c.kv_per_token = Session::kv_per_token(kv_mode);
    c.kv = c.kv_full = core::cuda_malloc_bytes(Session::recurrent_bytes() + c.kv_per_token * context);
    c.workspace = Session::workspace_bytes(context, draft_enabled);
    c.runtime = 512ull << 20;   // graphs, lazy kernel loads and sampler
}

std::string check_request(const model::LoadRequest& req, int64_t ctx, const std::string& kv) {
    if (req.paths.size() != 1) return "expected one .basalt pack";
    if (req.sessions > 1 || req.gpus.cards.size() > 1) return "requires one GPU and one slot";
    if (ctx < 1 || ctx > kContext) return "context must be between 1 and " + std::to_string(kContext);
    if (Session::kv_mode(kv) < 0) return "expected fp16, fp8 or nvfp4 KV";
    return {};
}

std::string shortfall(const model::CardMemory& c) {
    const auto need = c.used() + c.reserve;
    if (need <= c.free) return {};
    return "all weights, experts, cache and workspace require " + std::to_string(need) +
           " bytes including reserve, " + std::to_string(c.free) + " free";
}

}  // namespace

void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& out) {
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
    };
    const auto& r = ask.reads->get<Read>([&](Read& read) {
        if (!read.pack.open(ask.req.paths.front(), read.err)) return;
        // Check the directory once for the dry run, without retaining or reading the payload.
        if (read.pack.has_draft && ask.req.spec >= 2 && read.pack.file.find("draft/donor")) {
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
    budget(r.pack, ask.req, (int) out.context, Session::kv_mode(out.kv), c);
    out.experts_total = c.experts;
    out.experts_total_bytes = c.expert_bytes;
    out.why = shortfall(c);
}

model::Result Model::plan(const model::LoadRequest& req, core::LoadPlan& reads,
                          std::vector<std::unique_ptr<model::ModelSession>>&) {
    const int64_t ctx = req.max_context ? req.max_context : program::kDefaultContext;
    std::string err = check_request(req, ctx, req.kv);
    if (!err.empty()) return fail(err);
    context_ = (int) ctx;
    const int kv_mode = Session::kv_mode(req.kv);
    fp8_ = kv_mode == kKvModeFp8;
    if (!pack_.open(req.paths.front(), err)) return fail(err);
    const bool draft_enabled = pack_.has_draft && req.spec >= 2;
    spec_window_ = draft_enabled ? std::min(req.spec, kDecodeMax) : 1;
    if (draft_enabled && pack_.file.find("draft/donor") && !donor_table_.open(pack_.file, err)) return fail(err);

    int dev = 0;
    size_t free = 0, total = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || core::gpu_mem_info(&free, &total) != cudaSuccess)
        return fail("cannot query device memory");
    model::CardMemory c;
    c.free = free;
    budget(pack_, req, context_, kv_mode, c);
    program::log_vram_reserve(kLog, reserve(req));
    log::info(kLog, "weight_bytes=%llu expert_bytes=%llu kv_bytes=%llu workspace_bytes=%llu runtime_bytes=%llu "
                    "host_weight_bytes=0 host_embedding_bytes=0 spill_bytes=0",
              (unsigned long long) weight_bytes(), (unsigned long long) kExpertBytes, (unsigned long long) c.kv,
              (unsigned long long) c.workspace, (unsigned long long) c.runtime);
    log::info(kLog, "draft_weight_bytes=%llu donor_ram_bytes=%llu",
              (unsigned long long) (draft_enabled ? pack_.draft_weight_bytes() : 0),
              (unsigned long long) donor_table_.bytes());
    if (err = shortfall(c); !err.empty()) return {model::Status::Refused, "bailing_hybrid: " + err};
    try {
        arena_ = std::make_unique<core::DeviceArena>(kExpertBytes + weight_bytes(), dev);
        auto* experts = static_cast<uint8_t*>(arena_->alloc(kExpertBytes));
        auto* split = static_cast<uint16_t*>(arena_->alloc(kMlaSplitBytes));
        auto* draft = draft_enabled ? static_cast<uint8_t*>(arena_->alloc(pack_.draft_weight_bytes())) : nullptr;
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
        if (draft_enabled) {
            if (!pack_.bind_draft(draft_weights_, draft, err)) return fail(err);
            item.off = pack_.file.find("draft/weights")->offset;
            item.bytes = pack_.draft_weight_bytes();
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
        if (converted != pack_.scale_count ||
            cudaMemcpy(weights_.layers[1].expert_ptrs, ptrs.data(), sizeof(ptrs), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaStreamSynchronize(nullptr) != cudaSuccess || cudaGetLastError() != cudaSuccess)
            return fail("cannot prepare FP8 scales, MLA projections and expert pointers");
    } catch (const core::CudaError& e) {
        return fail(e.what());
    }
    auto session = std::make_unique<Session>(*this, Session::kv_mode(req.kv));
    if (auto r = session->init(); !r.ok()) return r;
    sessions.push_back(std::move(session));
    return {};
}

}  // namespace basalt::models::bailing_hybrid
