// Host only. With a pack argument, check both the solo and multi-slot draft policy.
#include "models/bailing_hybrid/session.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/program/flag_rules.hpp"
#include "basalt/program/options.hpp"

#include <cstdio>

namespace basalt::models::bailing_hybrid {
std::unique_ptr<model::ModelAdapter> make_adapter();
}

int main(int argc, char** argv) {
    using namespace basalt;
    using namespace models::bailing_hybrid;
    auto a = make_adapter();
    int failures = 0;
    auto check = [&](bool ok, const char* what) {
        if (!ok) std::printf("FAIL %s\n", what);
        failures += !ok;
    };
    check(a->max_slots() == 16, "slot cap");
    for (int slots : {0, 1, 2, 4, 8, 16}) {
        auto o = a->make_options();
        o->serve = true;
        o->max_running = slots;
        o->batch = program::resolve_batch_slots(slots, true, a->pooled_slots(*o));
        check(o->batch == (slots > 1 ? slots : 0), "unchanged solo protocol");
        if (argc > 1) o->model = argv[1];
        o->spec_given = true;
        o->spec = 8;
        o->kv = "nvfp4";
        check(!a->finish_flags(*o), "flags accepted");
        if (slots > 1) check(o->spec == 0 && o->suffix_draft == 0, "no drafting across slots");
        else if (argc > 1) check(o->spec == 8, "solo drafter");
        else check(o->spec == 0, "no pack, no drafter");
    }
    check(Session::recurrent_bytes() == 20201472, "KDA matrices and convolution rings");
    check(Session::kv_per_token(kKvModeNvfp4) == 2592 && Session::kv_per_token(kKvModeFp8) == 3480 &&
          Session::kv_per_token(kKvModeFp16) == 6912, "six MLA caches with their scales");
    auto model = a->make_model();
    model::LoadRequest req;
    req.paths = {"unused"};
    req.sessions = 17;
    core::LoadPlan reads;
    std::vector<std::unique_ptr<model::ModelSession>> sessions;
    check(model->plan(req, reads, sessions).message.find("1 to 16") != std::string::npos, "load cap before pack or GPU");
    std::printf("Tiny slot policy %s\n", failures ? "FAIL" : "PASS");
    return failures != 0;
}
