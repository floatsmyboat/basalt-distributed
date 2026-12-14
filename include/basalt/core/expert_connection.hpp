#pragma once
#include "basalt/core/expert_identity.hpp"
#include "basalt/core/expert_wire.hpp"
#include "basalt/core/expert_store.hpp"

namespace basalt::core {
struct ExpertControlSample { uint64_t bytes = 0; double round_trip_us = 0; };
struct ExpertControlReport { std::vector<ExpertControlSample> samples; ExpertLoadReport load; };
/// Bounded control channel with optional resident loading; it exposes no inference readiness.
bool serve_expert_control(platform::TcpStream& stream, const ExpertWorkerIdentity& identity, std::string& err,
                           ExpertWeightLoader* loader = nullptr);
bool check_expert_control(platform::TcpStream& stream, const ExpertWorkerIdentity& identity,
                           ExpertControlReport& out, std::string& err, bool load = false);
}
