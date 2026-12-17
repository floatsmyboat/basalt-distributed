#pragma once
#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core {
inline constexpr uint32_t kExpertComputeTokens=16,kExpertComputePicks=8,kExpertComputeRows=kExpertComputeTokens*kExpertComputePicks;
struct ExpertRoute { uint32_t expert=0,row=0; };
struct ExpertComputeRequest {
    uint32_t layer=0,width=0,tokens=0,picks=0;
    std::vector<ExpertRoute> routes;
    std::vector<float> activations; ///< Token-major canonical FP32, before native quantization.
};
struct ExpertComputeResult {
    uint32_t width=0;
    std::vector<uint32_t> rows; ///< In request order; global token-major routed-row IDs.
    std::vector<float> values; ///< Unweighted FP32 rows; the coordinator owns the reduction.
    uint64_t total_us=0,prepare_us=0,submit_us=0,drain_us=0;
    uint32_t cpu_rows=0,gpu_rows=0;
};
bool validate_expert_compute(const ExpertComputeRequest&,std::string& err);
bool validate_expert_result(const ExpertComputeRequest&,const ExpertComputeResult&,std::string& err);
std::vector<uint8_t> encode_expert_compute(const ExpertComputeRequest&);
bool decode_expert_compute(const std::vector<uint8_t>&,ExpertComputeRequest&,std::string& err);
std::vector<uint8_t> encode_expert_result(const ExpertComputeResult&);
bool decode_expert_result(const std::vector<uint8_t>&,ExpertComputeResult&,std::string& err);

class ExpertWorkerExecutor {
public:
    virtual ~ExpertWorkerExecutor()=default;
    /// One driver; no result is published until all CPU/GPU writers are drained. Cancellation is cooperative.
    virtual bool execute(const ExpertComputeRequest&,const std::atomic<bool>& cancel,ExpertComputeResult&,std::string& err)=0;
};
}
