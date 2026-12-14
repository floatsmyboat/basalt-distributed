#include "expert_plan.hpp"

#include "basalt/core/expert_placement.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/log.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/program/community_row.hpp"

#include <cstdio>
#include <limits>
#include <sstream>

namespace basalt::program::cli {
namespace {
using core::Json;

bool keys(const Json& j, std::initializer_list<const char*> names, std::string& err) {
    if (!j.is_object() || j.members.size() != names.size()) {
        err = "resource object has missing or unknown fields";
        return false;
    }
    for (const char* name : names) {
        if (!j.get(name)) {
            err = std::string("resource object is missing ") + name;
            return false;
        }
    }
    return true;
}

bool integer(const Json& j, uint64_t& out, std::string& err) {
    if (j.type != Json::Type::Int || j.neg) {
        err = "resource IDs and byte counts must be nonnegative integers";
        return false;
    }
    out = j.u;
    return true;
}

bool array(const Json& j, std::string& err) {
    if (!j.is_array() || j.count != j.items.size()) {
        err = "resource lists must be arrays of at most 64 entries";
        return false;
    }
    return true;
}

bool memory(const Json& j, core::ExpertMemoryBudget& out, std::string& err) {
    return keys(j, {"available", "reserved"}, err) && integer(*j.get("available"), out.available, err) &&
           integer(*j.get("reserved"), out.reserved, err);
}

bool resources(const std::string& path, std::vector<core::ExpertHostBudget>& out, std::string& err) {
    const uint64_t size = core::FileRange(path).size();
    if (size == 0 || size > (1u << 20)) {
        err = "resource snapshot must be a readable JSON file of 1 byte to 1 MiB";
        return false;
    }
    std::vector<uint8_t> bytes;
    Json root;
    if (!core::read_range(core::FileRange(path, 0, size), bytes, err) ||
        !core::parse_json((const char*) bytes.data(), bytes.size(), root, err) ||
        !keys(root, {"schema", "hosts"}, err)) return false;
    uint64_t schema = 0;
    if (!integer(*root.get("schema"), schema, err)) return false;
    if (schema != 1) { err = "unsupported resource snapshot schema"; return false; }
    const auto& hosts = *root.get("hosts");
    if (!array(hosts, err)) return false;
    for (const auto& item : hosts.items) {
        core::ExpertHostBudget host;
        uint64_t id = 0;
        if (!keys(item, {"host", "ram", "gpus"}, err) || !integer(*item.get("host"), id, err) ||
            !memory(*item.get("ram"), host.ram, err) || !array(*item.get("gpus"), err)) return false;
        if (id > std::numeric_limits<uint32_t>::max()) { err = "host ID exceeds uint32"; return false; }
        host.host = (uint32_t) id;
        for (const auto& card : item.get("gpus")->items) {
            core::ExpertGpuBudget gpu;
            if (!keys(card, {"gpu", "memory"}, err) || !integer(*card.get("gpu"), id, err) ||
                !memory(*card.get("memory"), gpu.memory, err)) return false;
            if (id > (uint64_t) std::numeric_limits<int32_t>::max()) { err = "GPU ID exceeds int32"; return false; }
            gpu.gpu = (int32_t) id;
            host.gpus.push_back(gpu);
        }
        out.push_back(std::move(host));
    }
    return true;
}

std::string report(const std::string& path, const core::ExpertCatalog& catalog, uint64_t draft_count,
                    uint64_t draft_bytes, const std::vector<core::ExpertHostBudget>& hosts,
                    const core::ExpertPlacement& placement) {
    std::ostringstream out;
    uint64_t raw = 0;
    for (const auto& e : catalog.experts) raw += e.bytes; // The planner checked the total for overflow.
    out << "{\"schema\":1,\"kind\":\"expert-capacity-plan\",\"runtime_ready\":false,\"model\":" << json_quote(path)
        << ",\"policy\":\"gpu-first-least-used-rank-across-layers\",\"expert_set\":\"main\",\"expert_count\":"
        << catalog.experts.size() << ",\"expert_bytes\":" << raw << ",\"excluded_draft_count\":" << draft_count
        << ",\"excluded_draft_bytes\":" << draft_bytes << ",\"pools\":[";
    bool first = true;
    for (const auto& use : placement.usage) {
        core::ExpertMemoryBudget budget;
        for (const auto& host : hosts) if (host.host == use.location.host) {
            if (use.location.gpu == -1) budget = host.ram;
            else for (const auto& gpu : host.gpus) if (gpu.gpu == use.location.gpu) budget = gpu.memory;
        }
        if (!first) out << ',';
        first = false;
        const uint64_t capacity = budget.available - budget.reserved;
        out << "{\"host\":" << use.location.host << ",\"gpu\":" << use.location.gpu
            << ",\"available_bytes\":" << budget.available << ",\"reserved_bytes\":" << budget.reserved
            << ",\"capacity_bytes\":" << capacity << ",\"expert_bytes\":" << use.bytes
            << ",\"remaining_bytes\":" << capacity - use.bytes << ",\"copies\":" << use.copies << '}';
    }
    out << "],\"owners\":[";
    first = true;
    for (const auto& home : placement.owners) {
        if (!first) out << ',';
        first = false;
        out << "{\"set\":\"main\",\"layer\":" << home.key.layer << ",\"expert\":" << home.key.expert
            << ",\"host\":" << home.location.host << ",\"gpu\":" << home.location.gpu << '}';
    }
    out << "],\"replicas\":[]}\n";
    return out.str();
}

int error(int code, const std::string& err) {
    basalt::log::error("plan-experts", "%s", err.c_str());
    return code;
}
}  // namespace

int expert_plan_subcommand(int argc, char** argv) {
    std::string path, snapshot;
    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            std::printf("basalt plan-experts --model FILE.basalt --resources FILE.json\n"
                        "Metadata-only capacity diagnostic; writes main-expert ownership JSON to stdout.\n"
                        "Reserves are explicit snapshots, not measured runtime requirements.\n");
            return 0;
        }
        std::string* dest = arg == "--model" ? &path : arg == "--resources" ? &snapshot : nullptr;
        if (!dest || !dest->empty() || i + 1 >= argc) return error(2, "expected --model FILE.basalt --resources FILE.json");
        *dest = argv[++i];
    }
    if (path.empty() || snapshot.empty()) return error(2, "--model and --resources are required");
    std::string err;
    std::vector<core::ExpertHostBudget> hosts;
    if (!resources(snapshot, hosts, err)) return error(2, err);
    core::ModelFile file;
    if (!file.open(path, err) || !file.load_meta(err)) return error(2, err);
    const Json* kv = file.meta().get("gguf_kv");
    const Json* arch = kv ? kv->get("general.architecture") : nullptr;
    const auto* adapter = model::find_adapter(arch && arch->is_string() ? arch->s : "");
    if (!adapter) return error(2, "model architecture is unavailable in this build");
    core::ExpertCatalog all, main;
    const auto read = adapter->expert_catalog(path, all);
    if (!read.ok()) return error(2, read.message);
    uint64_t draft_count = 0, draft_bytes = 0;
    for (const auto& e : all.experts) {
        if (e.key.set == core::ExpertSet::Main) main.experts.push_back(e);
        else {
            if (e.bytes > std::numeric_limits<uint64_t>::max() - draft_bytes) return error(2, "draft size overflow");
            ++draft_count;
            draft_bytes += e.bytes;
        }
    }
    if (main.experts.empty()) return error(2, "model contains no main experts");
    core::ExpertPlacement placement;
    if (!core::plan_experts(main, hosts, placement, err)) return error(1, err);
    const std::string json = report(path, main, draft_count, draft_bytes, hosts, placement);
    if (std::fwrite(json.data(), 1, json.size(), stdout) != json.size()) return error(2, "could not write capacity report");
    return 0;
}

}  // namespace basalt::program::cli
