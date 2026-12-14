#include "basalt/core/expert_connection.hpp"
#include <random>

namespace basalt::core {
namespace {
using namespace expert_wire;
auto deadline() { return std::chrono::steady_clock::now()+std::chrono::seconds(30); }
enum class Error : uint32_t { Identity=1, Session, Sequence, Message };
bool reject(platform::TcpStream& stream,const Frame& request,Error code,std::string& err) {
    Frame reply{{Kind::Error,4,request.header.session,request.header.ticket},{}};
    append_u32(reply.payload,(uint32_t)code);
    std::string ignored;
    send(stream,reply,deadline(),ignored);
    err="worker control: rejected identity, session, sequence or message (code "+std::to_string((uint32_t)code)+")";
    return false;
}
bool response(platform::TcpStream& stream,Kind kind,const Session& session,uint64_t ticket,Frame& frame,std::string& err) {
    if (!receive(stream,frame,deadline(),err)) return false;
    if (frame.header.session!=session || frame.header.ticket!=ticket) { err="worker control: foreign or stale reply"; return false; }
    if (frame.header.kind==Kind::Error) {
        const auto& p=frame.payload;
        const uint32_t code=uint32_t(p[0])|(uint32_t(p[1])<<8)|(uint32_t(p[2])<<16)|(uint32_t(p[3])<<24);
        err="worker control: peer rejected request (code "+std::to_string(code)+")";
        return false;
    }
    if (frame.header.kind!=kind) { err="worker control: unexpected reply kind"; return false; }
    return true;
}
}
bool serve_expert_control(platform::TcpStream& stream,const ExpertWorkerIdentity& identity,std::string& err) {
    Frame request;
    if (!receive(stream,request,deadline(),err)) return false;
    if (request.header.kind!=Kind::Hello) return reject(stream,request,Error::Message,err);
    const auto encoded=encode_expert_identity(identity);
    if (request.payload!=encoded) return reject(stream,request,Error::Identity,err);
    const auto session=request.header.session;
    Frame welcome{{Kind::Welcome,kIdentityBytes,session,0},encoded};
    if (!send(stream,welcome,deadline(),err)) return false;
    uint64_t previous=0;
    for (;;) {
        if (!receive(stream,request,deadline(),err)) return false;
        if (request.header.session!=session) return reject(stream,request,Error::Session,err);
        if (!request.header.ticket || request.header.ticket<=previous) return reject(stream,request,Error::Sequence,err);
        previous=request.header.ticket;
        if (request.header.kind==Kind::Ping) {
            request.header.kind=Kind::Pong;
            if (!send(stream,request,deadline(),err)) return false;
        } else if (request.header.kind==Kind::Close) {
            request.header.kind=Kind::Closed;
            return send(stream,request,deadline(),err);
        } else return reject(stream,request,Error::Message,err);
    }
}
bool check_expert_control(platform::TcpStream& stream,const ExpertWorkerIdentity& identity,
                           ExpertControlReport& out,std::string& err) {
    out={};
    Session session{};
    std::random_device random;
    do {
        for (size_t i=0;i<session.size();i+=4) {
            const auto value=random();
            for (int j=0;j<4;++j) session[i+(size_t)j]=(uint8_t)(value>>(8*j));
        }
    } while (session==Session{});
    const auto encoded=encode_expert_identity(identity);
    Frame hello{{Kind::Hello,kIdentityBytes,session,0},encoded},reply;
    if (!send(stream,hello,deadline(),err) || !response(stream,Kind::Welcome,session,0,reply,err)) return false;
    if (reply.payload!=encoded) { err="worker control: welcome identity mismatch"; return false; }
    ExpertControlReport report;
    uint64_t ticket=0;
    for (uint32_t size : {0u,1u,131072u,1048576u,kMaxPayload}) {
        Frame ping{{Kind::Ping,size,session,++ticket},std::vector<uint8_t>(size)};
        for (uint32_t i=0;i<size;++i) ping.payload[i]=(uint8_t)(i*131u+ticket);
        const auto start=std::chrono::steady_clock::now();
        if (!send(stream,ping,deadline(),err) || !response(stream,Kind::Pong,session,ticket,reply,err)) return false;
        const double us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();
        if (reply.payload!=ping.payload) { err="worker control: echo payload mismatch"; return false; }
        report.samples.push_back({size,us});
    }
    Frame close{{Kind::Close,0,session,++ticket},{}};
    if (!send(stream,close,deadline(),err) || !response(stream,Kind::Closed,session,ticket,reply,err)) return false;
    out=std::move(report);
    return true;
}
}  // namespace basalt::core
