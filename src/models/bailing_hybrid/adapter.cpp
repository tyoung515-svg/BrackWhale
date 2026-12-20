#include "models/bailing_hybrid/model.hpp"
#include "basalt/log.hpp"
#include "basalt/model/flag_table.hpp"
#include "basalt/program/options.hpp"
#include "program/tokenizer/unicode_flags.hpp"

#include <utility>

namespace basalt::models::bailing_hybrid {
namespace {

struct Options final : program::CommonOptions {
    bool capture = true;
};

class Adapter final : public model::ModelAdapter {
public:
    const char* arch() const override { return kArch; }
    std::string validate(const GgufFile& g) const override { return validate_meta(g); }
    model::ModelDesc describe(const GgufFile& g) const override { return describe_meta(g); }
    int max_slots() const override { return 1; }
    bool pooled_slots(const program::CommonOptions&) const override { return false; }
    program::GpuModes gpu_modes() const override { return {0, 0, 0}; }
    model::KvFormats kv_formats() const override { return {{"fp16"}, {"fp8"}, {"nvfp4"}}; }

    std::unique_ptr<program::CommonOptions> make_options() const override { return std::make_unique<Options>(); }
    bool apply_flag(const model::FlagRow& row, const model::FlagValue&, model::FlagArgs&, program::CommonOptions& o,
                    int&) const override {
        if (row.id != model::Flag::no_capture) return false;
        static_cast<Options&>(o).capture = false;
        return true;
    }
    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        core::ModelFile file;
        std::string err;
        const bool present = !o.model.empty() && file.open(o.model, err) && file.load_meta(err) &&
                             file.find("draft/weights") && file.meta().get("draft");
        if (!o.spec_given) o.spec = present ? kDecodeMax : 0;
        if (o.spec >= 2 && !present) {
            log::warn("basalt bailing_hybrid", "--spec %d off: the pack has no drafter", o.spec);
            o.spec = 0;
        }
        if (o.spec > kDecodeMax) {
            log::warn("basalt bailing_hybrid", "--spec %d limited to %d", o.spec, kDecodeMax);
            o.spec = kDecodeMax;
        }
        return model::check_kv(kv_formats(), o.kv, "basalt bailing_hybrid");
    }

    // The CLI calls run then start on the same thread. LoadRequest has no model-specific options.
    std::optional<int> run(program::CommonOptions& o, std::vector<program::GpuCard>&) const override {
        capture_ = static_cast<const Options&>(o).capture;
        return std::nullopt;
    }
    std::unique_ptr<model::LoadedModel> make_model() const override {
        return std::make_unique<Model>(std::exchange(capture_, true));
    }
    void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& out) const override {
        bailing_hybrid::plan_memory(ask, out);
    }

    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", kArch}; }
    PreTokenizer pretokenizer() const override { return {kArch, program::tokenizer::pretok_bailing_hybrid}; }
    model::TokenNames token_names() const override {
        // The template opens a turn with <role>. ASSISTANT tokenizes as ASS, IST, ANT.
        return {{"<|role_end|>"}, "<role>", "", "", "ASS", "SYSTEM"};
    }
    program::grammar::ToolForm tool_form() const override {
        program::grammar::ToolForm f;
        f.call_open = f.trigger = "<tool_call>";
        f.call_close = "\n</tool_call>";
        f.param_open = "\n<arg_key>";
        f.param_mid_text = f.param_mid_value = "</arg_key>\n<arg_value>";
        f.param_close = f.text_end = "</arg_value>";
        return f;
    }

private:
    inline static thread_local bool capture_ = true;
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() { return std::make_unique<Adapter>(); }

}  // namespace basalt::models::bailing_hybrid
