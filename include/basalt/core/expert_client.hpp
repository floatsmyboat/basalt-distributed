#pragma once
#include "basalt/core/expert_connection.hpp"
#include <map>

namespace basalt::core {
/// One I/O driver. The stream's handle stays stable until that driver has joined; shutdown may wake it.
class ExpertClient {
public:
    explicit ExpertClient(platform::TcpStream& stream) : stream_(stream) {}
    bool hello(const ExpertWorkerIdentity&, std::string& err);
    bool load(ExpertLoadReport&, std::string& err);
    /// Sends the part of a valid `request` one worker owns: `routes` and their `weights`, with all of its activations.
    /// Reuses the storage of the result, which is empty after a failure.
    bool execute(const ExpertComputeRequest& request, const std::vector<ExpertRoute>& routes,
                 const std::vector<float>& weights, ExpertComputeResult&, std::string& err);
    bool ping(const std::vector<uint8_t>& payload, std::string& err);
    bool close(std::string& err);
    std::function<void(const ExpertTelemetry&)> telemetry;
    uint64_t tx_bytes() const {return tx_;}
    uint64_t rx_bytes() const {return rx_;}
private:
    bool exchange(expert_wire::Kind, expert_wire::Kind, std::vector<uint8_t>,
                  expert_wire::Frame&, std::chrono::seconds budget, std::string& err);
    bool fail(std::string& err);
    platform::TcpStream& stream_;
    ExpertWorkerIdentity identity_{};
    expert_wire::Session session_{};
    expert_wire::Frame reply_;   ///< the last reply; a wide result's storage serves the next one
    uint64_t ticket_=0;
    bool welcomed_=false, loaded_=false, terminal_=false;
    uint64_t sequence_=0,tx_=0,rx_=0;
    std::map<uint32_t,ExpertGpuTelemetry> inventory_;
};
}
