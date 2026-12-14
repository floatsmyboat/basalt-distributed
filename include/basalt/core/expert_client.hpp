#pragma once
#include "basalt/core/expert_connection.hpp"

namespace basalt::core {
/// One I/O driver. The stream's handle stays stable until that driver has joined; shutdown may wake it.
class ExpertClient {
public:
    explicit ExpertClient(platform::TcpStream& stream) : stream_(stream) {}
    bool hello(const ExpertWorkerIdentity&, std::string& err);
    bool load(ExpertLoadReport&, std::string& err);
    bool execute(const ExpertComputeRequest&, ExpertComputeResult&, std::string& err);
    bool ping(const std::vector<uint8_t>& payload, std::string& err);
    bool close(std::string& err);
private:
    bool exchange(expert_wire::Kind, expert_wire::Kind, const std::vector<uint8_t>&,
                  expert_wire::Frame&, std::chrono::seconds budget, std::string& err);
    bool fail(std::string& err);
    platform::TcpStream& stream_;
    ExpertWorkerIdentity identity_{};
    expert_wire::Session session_{};
    uint64_t ticket_=0;
    bool welcomed_=false, loaded_=false, terminal_=false;
};
}
