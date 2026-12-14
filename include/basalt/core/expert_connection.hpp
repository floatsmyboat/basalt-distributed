#pragma once
#include "basalt/core/expert_identity.hpp"
#include "basalt/core/expert_wire.hpp"

namespace basalt::core {
struct ExpertControlSample { uint64_t bytes = 0; double round_trip_us = 0; };
struct ExpertControlReport { std::vector<ExpertControlSample> samples; };
/// Bootstrap control channel only. These functions allocate no expert weights and expose no inference readiness.
bool serve_expert_control(platform::TcpStream& stream, const ExpertWorkerIdentity& identity, std::string& err);
bool check_expert_control(platform::TcpStream& stream, const ExpertWorkerIdentity& identity,
                           ExpertControlReport& out, std::string& err);
}
