#pragma once
#include "basalt/core/expert_load_plan.hpp"
#include <atomic>
#include <memory>

namespace basalt::core {

class ExpertWeightLoader {
public:
    virtual ~ExpertWeightLoader() = default;
    virtual bool load(const std::atomic<bool>& cancel,ExpertLoadReport& report,std::string& err)=0;
    virtual void unload() noexcept=0;
};

/// A worker's immutable main-expert homes. Allocations are published only after loading and admission succeed.
/// RAM is page-locked; failed pins and budgets are refusals. No file-backed fallback exists.
class ExpertStore final : public ExpertWeightLoader {
public:
    ExpertStore(std::string path,ExpertLoadPlan plan);
    ~ExpertStore();
    ExpertStore(const ExpertStore&)=delete;
    ExpertStore& operator=(const ExpertStore&)=delete;
    bool load(const std::atomic<bool>& cancel,ExpertLoadReport& report,std::string& err) override;
    void unload() noexcept override;
    bool ready() const;
    /// A process-local pointer only, on the pool's device or in pinned RAM. Null until the whole load succeeds.
    const uint8_t* blob(ExpertKey key) const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}
