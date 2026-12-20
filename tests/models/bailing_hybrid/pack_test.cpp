// CPU integration test with a UBTree, Lite, Lite+selector, self-draft and bare pack, in that order.
#include "models/bailing_hybrid/pack.hpp"

#include <iostream>
#include <stdexcept>

using namespace basalt::models::bailing_hybrid;

void check(bool ok, const std::string& why) {
    if (!ok) throw std::runtime_error(why);
}

int main(int argc, char** argv) {
    int window = kContext, block = kUbTree.block;
    if (argc >= 4 && std::string(argv[1]) == "--window") {
        window = std::stoi(argv[2]);
        block = std::stoi(argv[3]);
        argc -= 3;
        argv += 3;
    }
    check(argc >= 6, "expected UBTree Lite Lite+selector self bare [invalid packs...]");
    for (int i = 1; i < argc; ++i) {
        Pack p;
        std::string err;
        const bool ok = p.open(argv[i], err);
        if (i > 5) {
            check(!ok && err.find("dflash2") != std::string::npos, "wrong rejection: " + err);
            std::cout << "rejected " << argv[i] << " " << err << "\n";
            continue;
        }
        check(ok, err);
        check(p.has_draft == (i == 4) && p.has_dflash2 == (i <= 3), "draft kind");
        check(p.df2.ubtree() == (i == 1) && p.dflash2_has_selector == (i == 1 || i == 3), "selector");
        if (p.has_dflash2) {
            const auto bytes = p.dflash2_weight_bytes();
            std::vector<uint8_t> buffer(bytes);
            Df2Weights w;
            check(p.bind_dflash2(w, buffer.data(), err), err);
            check((w.mask_rows == nullptr) == p.df2.ubtree(), "mask source");
            check(bool(w.unary_scale) == p.df2.ubtree() && bool(w.correction_scale) == p.df2.ubtree(), "depth scales");
            const auto& last = w.has_selector ? w.sel_h : w.layers.back().down;
            check(reinterpret_cast<uint8_t*>(last.w_scales_bf16 + last.rows) == buffer.data() + bytes, "scales");
            check(p.df2_default_block == (i == 1 ? block : 8), "default block");
            check(p.df2.block == (i == 1 ? 16 : 8), "trained block");
            for (int context : {1, 2047, 2048, 2049, 4095, 4096, 4097, kContext}) {
                for (int spec : {2, 7, 8, 9, 15, 16}) {
                    const auto g = p.df2.runtime(context, spec);
                    check(g.block == (i == 1 && spec > 8 ? 16 : 8), "block");
                    check(g.window == (i == 1 ? std::min(context, window) : 2048), "visible prefix");
                    check(g.attention_window() == (i == 1 ? g.window + 1 : 2048), "anchor");
                    check(g.capacity() % 32 == 0 && g.capacity() >= g.window + 16, "KV guard");
                    if (i == 1 && window < kContext && context == kContext) {
                        check(g.capacity() == window + 32, "bounded ring");
                        for (int pos : {window - 1, window, window + 1, g.capacity() - 1, kContext - 1}) {
                            const int lo = std::max(0, pos - g.attention_window() + 1);
                            check(pos - lo == std::min(pos, window), "committed count");
                            // Even after rejecting every row of a verify, the oldest live KV survives.
                            check(pos + kDecodeMax - 1 - g.capacity() < lo, "verify alias");
                        }
                    }
                    check(w.fc.k == g.tap_width() && w.layers.back().o.k == g.q_width() &&
                          w.layers[0].k.rows == g.kv_width(), "matrix widths");
                }
            }
        }
        std::cout << "opened " << argv[i] << " draft bytes " << p.dflash2_weight_bytes() + p.draft_weight_bytes() << "\n";
    }
    std::cout << "PASS pack binding and geometry\n";
}
