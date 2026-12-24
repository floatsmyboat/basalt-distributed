#pragma once
#include "basalt/core/expert_load_plan.hpp"
#include <atomic>
#include <memory>

namespace basalt::core {
struct ExpertResidentBlob {
    const uint8_t* data=nullptr;
    uint64_t bytes=0;
    int32_t gpu=-1;
    uint64_t split=0; ///< RAM: where a new registration starts inside the blob, 0 for nowhere. No copy may cross it.
};

class ExpertWeightLoader {
public:
    virtual ~ExpertWeightLoader() = default;
    virtual bool load(const std::atomic<bool>& cancel,ExpertLoadReport& report,std::string& err)=0;
    virtual void unload() noexcept=0;
};

/// A worker's main-expert homes. Allocations are published only after loading and admission succeed.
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
    ExpertResidentBlob expert(ExpertKey key) const;
    /// Trades the homes of a RAM expert and a card expert of the same size. `arrived`: the RAM expert's weights, already on
    /// that card. The copies are queued on `stream`; until they are done nothing may read either expert or write `arrived`.
    bool exchange(ExpertKey ram,ExpertKey card,const uint8_t* arrived,void* stream,std::string& err);
    const ExpertLoadPlan& plan() const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}
