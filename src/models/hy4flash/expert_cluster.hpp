#pragma once

#include "basalt/core/native_expert_worker.hpp"

namespace basalt::core {
struct ExpertCatalog;
}

namespace basalt::models::hy4flash {
struct Pack;

bool cluster_expert_catalog(const Pack& pack, core::ExpertCatalog& out, std::string& err);
std::unique_ptr<core::ExpertWorkerExecutor> make_expert_worker(
    const std::string& path, core::ExpertStore& store, bool swap_homes, std::string& err);
}
