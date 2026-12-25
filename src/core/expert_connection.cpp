#include "basalt/core/expert_connection.hpp"
#include "basalt/core/expert_client.hpp"
#include "basalt/platform/compiler.hpp"
#include <thread>
#include <functional>
#include <condition_variable>
#include <mutex>
#include "basalt/core/expert_load_wire.hpp"

namespace basalt::core {
namespace {
using namespace expert_wire;
auto deadline() { return std::chrono::steady_clock::now()+std::chrono::seconds(30); }
enum class Error : uint32_t { Identity=1, Session, Sequence, Message, Execution };
/// Watches the connection while its own thread is busy with a request. The request runs on the thread that received it:
/// handing it to another would wake a sleeping core first, which can take longer than a token's rows.
class Watch {
public:
    using Sample=std::function<bool(std::string&)>;
    Watch(platform::TcpStream& stream,const Sample& sample):stream_(stream),sample_(sample),thread_([this]{loop();}) {}
    ~Watch() {
        {std::lock_guard<std::mutex> lock(mutex_);stopping_=true;}
        stop_.notify_one();thread_.join();
    }
    /// Runs `call`, which returns early once its argument turns true: after a disconnect, pipelined input or the deadline.
    bool run(std::chrono::seconds budget,const std::function<void(const std::atomic<bool>&)>& call,std::string& err) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            limit_=std::chrono::steady_clock::now()+budget;cancel_.store(false);busy_=true;look();
        }
        std::exception_ptr failure;
        if(!cancel_.load()) try {call(cancel_);} catch(...) {failure=std::current_exception();}
        std::lock_guard<std::mutex> lock(mutex_);
        busy_=false;
        if(!cancel_.load() && std::chrono::steady_clock::now()>=limit_) cancel("worker control: operation deadline expired");
        if(cancel_.load()) {err=reason_;return false;}
        if(failure) std::rethrow_exception(failure);
        return true;
    }
private:
    void loop() {
        std::unique_lock<std::mutex> lock(mutex_);
        while(!stop_.wait_for(lock,std::chrono::milliseconds(10),[&]{return stopping_;})) if(busy_ && !cancel_.load()) look();
    }
    void look() {
        std::string detail;bool input=false;
        if(!sample_(detail)) cancel(detail);
        else if(!stream_.probe_input(input,detail) || input || std::chrono::steady_clock::now()>=limit_)
            cancel("worker control: operation cancelled after disconnect, pipelined input or deadline");
    }
    void cancel(const std::string& reason) {reason_=reason;cancel_.store(true);stream_.shutdown();}
    platform::TcpStream& stream_;const Sample& sample_;
    std::mutex mutex_;std::condition_variable stop_;   // the mutex guards all below but `cancel_`, and the stream while busy
    bool stopping_=false,busy_=false;std::chrono::steady_clock::time_point limit_;std::string reason_;
    std::atomic<bool> cancel_{false};
    std::thread thread_;
};
/// Between two layers of a token the next request is a moment away, and a core that sleeps wakes later than it arrives.
/// Watches for it without sleeping, for longer than that moment and no longer.
void await_next_layer(platform::TcpStream& stream) {
    const auto until=std::chrono::steady_clock::now()+std::chrono::milliseconds(3);
    bool ready=false;std::string ignored;   // the read that follows reports a broken stream
    while(!ready && std::chrono::steady_clock::now()<until && stream.probe_input(ready,ignored))
        for(int i=0;i<32;++i) platform::cpu_relax();
}
bool reject(platform::TcpStream& stream,const Frame& request,Error code,std::string& err) {
    Frame reply{{Kind::Error,4,request.header.session,request.header.ticket},{}};
    append_u32(reply.payload,(uint32_t)code);
    std::string ignored;
    send(stream,reply,deadline(),ignored);
    err="worker control: rejected identity, session, sequence or message (code "+std::to_string((uint32_t)code)+")";
    return false;
}

}
bool serve_expert_control(platform::TcpStream& stream,const ExpertWorkerIdentity& identity,std::string& err,ExpertWeightLoader* loader,ExpertWorkerExecutor* executor,const ExpertTelemetryProvider& telemetry) {
    struct Cleanup { ExpertWeightLoader* p; ~Cleanup(){if(p) p->unload();} } cleanup{loader};
    Frame request;
    if (!receive(stream,request,deadline(),err)) return false;
    if (request.header.kind!=Kind::Hello) return reject(stream,request,Error::Message,err);
    const auto encoded=encode_expert_identity(identity);
    if (request.payload!=encoded) return reject(stream,request,Error::Identity,err);
    const auto session=request.header.session;
    Frame welcome{{Kind::Welcome,kIdentityBytes,session,0},encoded};
    if (!send(stream,welcome,deadline(),err)) return false;
    uint64_t previous=0;
    bool weights=false;
    auto next_sample=std::chrono::steady_clock::now();
    uint64_t last_sample=0;
    ExpertComputeRequest compute;ExpertComputeResult result;Frame reply;   // their storage serves every block
    const Watch::Sample sample=[&](std::string& err) {
        const auto now=std::chrono::steady_clock::now();
        if(!telemetry || now<next_sample) return true;
        next_sample=now+std::chrono::seconds(1);
        ExpertTelemetry reading;
        try {reading=telemetry();} catch(...) {return true;}
        if(reading.sequence<=last_sample) return true;
        auto bytes=encode_expert_telemetry(reading);ExpertTelemetry checked;
        std::string detail;
        if(reading.host!=identity.host || !decode_expert_telemetry(bytes,checked,detail)) return true;
        last_sample=reading.sequence;
        Frame update{{Kind::Telemetry,(uint32_t)bytes.size(),session,request.header.ticket},std::move(bytes)};
        return send(stream,update,now+std::chrono::seconds(1),err);
    };
    Watch watch(stream,sample);
    bool generating=false;
    for (;;) {
        if (generating) await_next_layer(stream);
        if (!receive(stream,request,deadline(),err)) return false;
        generating=request.header.kind==Kind::Execute;
        if (request.header.session!=session) return reject(stream,request,Error::Session,err);
        if (!request.header.ticket || request.header.ticket<=previous) return reject(stream,request,Error::Sequence,err);
        previous=request.header.ticket;
        if(!sample(err)) return false;
        if (request.header.kind==Kind::Ping) {
            request.header.kind=Kind::Pong;
            if (!send(stream,request,deadline(),err)) return false;
        } else if (request.header.kind==Kind::Close) {
            if(loader) loader->unload();
            request.header.kind=Kind::Closed;
            return send(stream,request,deadline(),err);
        } else if(request.header.kind==Kind::Load && loader && !weights) {
            ExpertLoadReport report;
            std::string load_error;
            bool ok=false;
            if(!watch.run(std::chrono::minutes(15),[&](const std::atomic<bool>& cancel) {
                try { ok=loader->load(cancel,report,load_error); }
                catch(const std::exception& e) { report.status=ExpertLoadStatus::Failed; load_error=e.what(); }
            },err)) return false;
            Frame loaded{{Kind::Loaded,0,session,request.header.ticket},encode_expert_load_report(report)};
            loaded.header.bytes=(uint32_t)loaded.payload.size();
            if(!send(stream,loaded,deadline(),err)) return false;
            if(!ok || report.status!=ExpertLoadStatus::Loaded) { err=load_error.empty()?"worker control: weights refused":load_error; return false; }
            weights=true;
        } else if((request.header.kind==Kind::Execute || request.header.kind==Kind::Prefill ||
                   request.header.kind==Kind::PrefillQ8) && weights && executor) {
            const bool prefill = request.header.kind != Kind::Execute;
            result.rows.clear();result.values.clear();
            if(!decode_expert_compute(request.payload,compute,err,prefill,request.header.kind==Kind::PrefillQ8))
                return reject(stream,request,Error::Message,err);
            std::string detail;bool ok=false;
            try {
                if(!watch.run(std::chrono::seconds(30),[&](const std::atomic<bool>& cancel){ok=executor->execute(compute,cancel,result,detail);},err)) return false;
            } catch(const std::exception& e) {detail=e.what();}
            if(!ok || !validate_expert_result(compute,result,detail)) {
                reject(stream,request,Error::Execution,err);
                err=detail.empty()?"worker control: execution failed":detail;return false;
            }
            encode_expert_result(result,reply.payload);
            reply.header={prefill ? Kind::Prefilled : Kind::Result,0,session,request.header.ticket};
            reply.header.bytes=(uint32_t)reply.payload.size();
            if(!send(stream,reply,deadline(),err)) return false;
        } else return reject(stream,request,Error::Message,err);
    }
}
bool check_expert_control(platform::TcpStream& stream,const ExpertWorkerIdentity& identity,
                           ExpertControlReport& out,std::string& err,bool load,const std::vector<ExpertComputeRequest>& requests,const ExpertComputeObserver& observe) {
    out={};
    if(!requests.empty() && !load) {err="worker control: execution requires a resident load";return false;}
    for(const auto& r:requests) if(!validate_expert_compute(r,err)) return false;
    ExpertControlReport report;
    ExpertClient client(stream);
    client.telemetry=[&](const ExpertTelemetry& sample) {report.telemetry=sample;report.sampled=true;};
    if(!client.hello(identity,err)) return false;
    if(load && !client.load(report.load,err)) {out.load=report.load;return false;}
    for(const auto& r:requests) {
        ExpertComputeSample sample;sample.request=r;
        const auto begin=std::chrono::steady_clock::now();
        if(!client.execute(r,r.routes,r.weights,sample.result,err)) return false;
        sample.round_trip_us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-begin).count();
        if(observe && !observe(sample,err)) {stream.shutdown();return false;}
    }
    uint64_t ticket=0;
    for (uint32_t size : {0u,1u,131072u,1048576u,kMaxPayload}) {
        std::vector<uint8_t> ping(size);++ticket;
        for (uint32_t i=0;i<size;++i) ping[i]=(uint8_t)(i*131u+ticket);
        const auto start=std::chrono::steady_clock::now();
        if(!client.ping(ping,err)) return false;
        const double us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();
        report.samples.push_back({size,us});
    }
    if(!client.close(err)) return false;
    out=std::move(report);
    return true;
}
}  // namespace basalt::core
