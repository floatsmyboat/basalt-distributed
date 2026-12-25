#pragma once
#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core {
inline constexpr uint32_t kExpertComputeTokens = 16;
inline constexpr uint32_t kExpertComputePicks = 16;
inline constexpr uint32_t kExpertComputeRows = kExpertComputeTokens * kExpertComputePicks;
inline constexpr uint32_t kExpertPrefillTokens = 4096; ///< The widest prompt block a worker takes; a model may send less.
inline constexpr uint32_t kExpertPrefillPicks = 8;
/// MMQ q8_1 wire shape: 128 activation codes and 16 scale/sum bytes, with the input padded to 512 values.
inline constexpr uint64_t expert_prefill_q8_bytes(uint32_t width, uint32_t tokens) {
    return ((uint64_t(width) + 511) / 512) * 4 * 144 * tokens;
}
struct ExpertRoute { uint32_t expert=0,row=0; };
struct ExpertComputeRequest {
    uint32_t layer=0,width=0,tokens=0,picks=0;
    std::vector<ExpertRoute> routes;
    std::vector<float> activations; ///< Token-major canonical FP32, before native quantization.
    std::vector<float> weights; ///< Prefill only: one routing weight per route. Empty for decode.
    std::vector<uint8_t> q8; ///< Optional packed activation matrix in the layer's gate/up MMQ format.
};
struct ExpertComputeResult {
    uint32_t width=0;
    std::vector<uint32_t> rows; ///< In request order; global token-major routed-row IDs.
    std::vector<float> values; ///< Decode: unweighted expert rows. Prefill: weighted FP32 partial sum per token.
    uint64_t total_us=0,prepare_us=0,submit_us=0,drain_us=0;
    uint32_t cpu_rows=0,gpu_rows=0;
};
/// Requests are checked where they enter a process: by the coordinator that builds one and by the decoder that receives
/// one. Everything after that takes a valid request.
bool validate_expert_compute(const ExpertComputeRequest&,std::string& err);
/// Whether a result covers `routes` of `request`, all of its values finite.
bool validate_expert_result(const ExpertComputeRequest&,const ExpertComputeResult&,std::string& err);
/// The same without the values, which decode_expert_result has checked. `routes`: the ones one worker was sent.
bool match_expert_result(const ExpertComputeRequest&,const std::vector<ExpertRoute>& routes,
                         const ExpertComputeResult&,std::string& err);
bool all_finite(const float* values,size_t count);
std::vector<uint8_t> encode_expert_compute(const ExpertComputeRequest&);
/// `request` with only the routes and weights of one worker.
std::vector<uint8_t> encode_expert_compute(const ExpertComputeRequest&,const std::vector<ExpertRoute>& routes,
                                           const std::vector<float>& weights);
/// The decoders reuse the storage of `out` and leave it empty on failure.
bool decode_expert_compute(const std::vector<uint8_t>&,ExpertComputeRequest&,std::string& err,bool prefill=false,bool q8=false);
std::vector<uint8_t> encode_expert_result(const ExpertComputeResult&);
/// Into `out`, whose storage is reused: a wide block's result is tens of MiB, past what the heap keeps between two.
void encode_expert_result(const ExpertComputeResult&,std::vector<uint8_t>& out);
bool decode_expert_result(const std::vector<uint8_t>&,ExpertComputeResult&,std::string& err,bool prefill=false);

class ExpertWorkerExecutor {
public:
    virtual ~ExpertWorkerExecutor()=default;
    /// One driver; no result is published until all CPU/GPU writers are drained. Cancellation is cooperative.
    /// The request is valid and the result comes empty; the caller checks what is returned in it.
    virtual bool execute(const ExpertComputeRequest&,const std::atomic<bool>& cancel,ExpertComputeResult&,std::string& err)=0;
};
}
