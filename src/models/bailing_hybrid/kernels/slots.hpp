#pragma once

#include "models/bailing_hybrid/meta.hpp"

namespace basalt::models::bailing_hybrid {

// One token per active session. Upload the addresses with the positions each
// round so a graph depends only on the number of rows, even after slot reuse.
struct SlotRow {
    float *state, *rings;
    uint8_t* kv[kMlaLayers];
    float* scales[kMlaLayers];
    int32_t pos;
};

struct SlotBatch {
    const SlotRow* rows = nullptr;
    int layer = 0;  // index within the KDA or MLA layers
};

}  // namespace basalt::models::bailing_hybrid
