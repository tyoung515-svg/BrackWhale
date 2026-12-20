#include "models/bailing_hybrid/model.hpp"
#include "basalt/log.hpp"
#include "basalt/model/flag_table.hpp"
#include "basalt/model/memory_plan.hpp"
#include "basalt/program/options.hpp"
#include "program/tokenizer/unicode_flags.hpp"

#include <utility>

namespace basalt::models::bailing_hybrid {
namespace {

struct Options final : program::CommonOptions {
    bool capture = true;
    std::string draft_vocab;
};

class Adapter final : public model::ModelAdapter {
public:
    const char* arch() const override { return kArch; }
    std::string validate(const GgufFile& g) const override { return validate_meta(g); }
    model::ModelDesc describe(const GgufFile& g) const override { return describe_meta(g); }
    int max_slots() const override { return kMaxSlots; }
    bool pooled_slots(const program::CommonOptions& o) const override { return o.max_running > 1; }
    program::GpuModes gpu_modes() const override { return {0, 0, 0}; }
    model::KvFormats kv_formats() const override { return {{"fp16"}, {"fp8"}, {"nvfp4"}}; }

    std::unique_ptr<program::CommonOptions> make_options() const override { return std::make_unique<Options>(); }
    bool apply_flag(const model::FlagRow& row, const model::FlagValue& value, model::FlagArgs&, program::CommonOptions& o,
                    int&) const override {
        auto& options = static_cast<Options&>(o);
        if (row.id == model::Flag::no_capture) options.capture = false;
        else if (row.id == model::Flag::draft_vocab) options.draft_vocab = value.text;
        else return false;
        return true;
    }
    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        if (o.batch > 1) {
            o.spec = 0;
            o.suffix_draft = 0;
            return model::check_kv(kv_formats(), o.kv, "basalt bailing_hybrid");
        }
        Pack pack;
        std::string err;
        const bool loaded = !o.model.empty() && pack.open(o.model, err);
        const bool present = loaded && (pack.has_dflash2 || pack.has_draft);
        const int max_spec = pack.has_dflash2 ? pack.df2.block : kSelfRows;
        if (!o.spec_given) o.spec = !present ? 0 : pack.has_dflash2 ? pack.df2_default_block : kSelfRows;
        if (o.spec >= 2 && !present) {
            log::warn("basalt bailing_hybrid", "--spec %d off: the pack has no drafter", o.spec);
            o.spec = 0;
        }
        if (o.spec > max_spec) {
            log::warn("basalt bailing_hybrid", "--spec %d limited to %d", o.spec, max_spec);
            o.spec = max_spec;
        }
        if (loaded && pack.df2.ubtree() && o.spec >= 2 && o.prompt_cache) {
            log::info("basalt bailing_hybrid", "prompt cache disabled for UBTree");
            o.prompt_cache = 0;
        }
        return model::check_kv(kv_formats(), o.kv, "basalt bailing_hybrid");
    }

    // The CLI calls run then start on the same thread. LoadRequest has no model-specific options.
    std::optional<int> run(program::CommonOptions& o, std::vector<program::GpuCard>&) const override {
        const auto& options = static_cast<const Options&>(o);
        capture_ = options.capture;
        draft_vocab_ = options.draft_vocab;
        return std::nullopt;
    }
    std::unique_ptr<model::LoadedModel> make_model() const override {
        return std::make_unique<Model>(std::exchange(capture_, true), std::exchange(draft_vocab_, {}));
    }
    void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& out) const override {
        const auto* options = dynamic_cast<const Options*>(ask.o);
        bailing_hybrid::plan_memory(ask, out, options ? options->draft_vocab : "");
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
    inline static thread_local std::string draft_vocab_;
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() { return std::make_unique<Adapter>(); }

}  // namespace basalt::models::bailing_hybrid
