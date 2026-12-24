#pragma once

#include "basalt/core/expert_compute.hpp"

#include <memory>

namespace basalt::core {
class ExpertStore;

/// Packed native gate/up/down layout for a homogeneous expert layer. Zero bytes marks a dense layer.
struct NativeWorkerLayer {
    int gu_type = 0, down_type = 0;
    uint64_t bytes = 0;
    float swiglu_limit = 0.0f;
};

struct NativeWorkerSpec {
    int width = 0, hidden = 0, picks = 0, experts = 0;
    std::vector<NativeWorkerLayer> layers;
    bool gpu_prefill = false;
};

/// `swap_homes`: RAM experts that generation uses often trade homes with card experts it does not. Which processor computes
/// an expert, and with it the last bits of its rows, then depends on the requests before.
std::unique_ptr<ExpertWorkerExecutor> make_native_expert_worker(
    NativeWorkerSpec spec, ExpertStore& store, bool swap_homes, std::string& err);
}
