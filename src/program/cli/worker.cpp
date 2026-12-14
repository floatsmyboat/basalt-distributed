#include "worker.hpp"
#include "basalt/core/expert_connection.hpp"
#include "basalt/core/expert_resources.hpp"
#include "basalt/log.hpp"
#include "basalt/model/adapter.hpp"

#include <charconv>
#include <cstdio>
#include <map>

namespace basalt::program::cli {
namespace {
int fail(const std::string& err) { basalt::log::error("worker", "%s", err.c_str()); return 2; }
}
int worker_subcommand(int argc,char** argv,bool check) {
    std::map<std::string,std::string> args;
    for (int i=2;i<argc;++i) {
        const std::string arg=argv[i];
        if (arg=="--help" || arg=="-h") {
            std::printf("basalt worker --listen IPv4:PORT --model PACK --resources JSON --host ID\n"
                        "basalt worker-check --connect IPv4:PORT --model PACK --resources JSON --host ID\n"
                        "Bootstrap identity/framing checks only; no expert loading or inference readiness.\n");
            return 0;
        }
        if ((arg!="--model" && arg!="--resources" && arg!="--host" && arg!=(check?"--connect":"--listen")) ||
            args.count(arg) || i+1==argc) return fail("invalid, duplicate or incomplete worker option");
        args[arg]=argv[++i];
    }
    if (args.size()!=4) return fail("worker requires endpoint, --model, --resources and --host");
    uint32_t host=0;
    const auto& text=args["--host"];
    const auto parsed=std::from_chars(text.data(),text.data()+text.size(),host);
    if (parsed.ec!=std::errc{} || parsed.ptr!=text.data()+text.size()) return fail("invalid worker host ID");
    std::string err;
    platform::TcpEndpoint endpoint;
    if (!platform::parse_tcp_endpoint(args[check?"--connect":"--listen"],endpoint,err)) return fail(err);
    std::vector<core::ExpertHostBudget> resources;
    if (!core::read_expert_resources(args["--resources"],resources,err)) return fail(err);
    core::ModelFile file;
    if (!file.open(args["--model"],err)) return fail(err);
    if (file.range("meta").size()>(16u<<20)) return fail("worker metadata exceeds 16 MiB");
    if (!file.load_meta(err)) return fail(err);
    const auto* kv=file.meta().get("gguf_kv");
    const auto* arch=kv?kv->get("general.architecture"):nullptr;
    const auto* adapter=model::find_adapter(arch && arch->is_string()?arch->s:"");
    if (!adapter) return fail("worker model architecture unavailable");
    core::ExpertCatalog catalog;
    const auto read=adapter->expert_catalog(args["--model"],catalog);
    if (!read.ok()) return fail(read.message);
    core::ExpertWorkerIdentity identity;
    if (!core::expert_worker_identity(file,catalog,resources,host,identity,err)) return fail(err);
    try {
        platform::TcpStream stream;
        const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(30);
        if (check) {
            if (!stream.connect(endpoint,deadline,err)) return fail(err);
            core::ExpertControlReport report;
            if (!core::check_expert_control(stream,identity,report,err)) return fail(err);
            std::printf("{\"event\":\"worker-check\",\"handshake_ok\":true,\"runtime_ready\":false,\"host\":%u,\"pack_sha256\":\"%s\",\"owners_sha256\":\"%s\",\"owned_experts\":%llu,\"owned_bytes\":%llu,\"samples\":[",
                host,core::sha256_hex(identity.pack).c_str(),core::sha256_hex(identity.owners).c_str(),
                (unsigned long long)identity.expert_count,(unsigned long long)identity.expert_bytes);
            for (size_t i=0;i<report.samples.size();++i) std::printf("%s{\"bytes\":%llu,\"round_trip_us\":%.3f}",i?",":"",(unsigned long long)report.samples[i].bytes,report.samples[i].round_trip_us);
            std::printf("]}\n");
        } else {
            platform::TcpListener listener;
            if (!listener.open(endpoint,err)) return fail(err);
            std::printf("{\"event\":\"listening\",\"port\":%u,\"host\":%u,\"runtime_ready\":false}\n",(unsigned)listener.port(),host);
            if (!listener.accept(stream,deadline,err) || !core::serve_expert_control(stream,identity,err)) return fail(err);
            std::printf("{\"event\":\"closed\",\"runtime_ready\":false}\n");
        }
    } catch (const std::exception& e) { return fail(std::string("worker control failed: ")+e.what()); }
    return 0;
}
}  // namespace basalt::program::cli
