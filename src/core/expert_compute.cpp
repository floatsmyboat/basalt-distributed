#include "basalt/core/expert_compute.hpp"
#include "basalt/core/expert_wire.hpp"
#include <array>
#include <bit>
#include <bitset>
#include <cstring>

namespace basalt::core {
namespace {
bool fail(std::string& e,const char* why) {e=std::string("expert compute: ")+why; return false;}
bool shape(uint32_t width,uint64_t rows) {
    return width>0 && width<=16384 && rows>0 && rows<=kExpertComputeRows && 48+rows*4+rows*width*4<=expert_wire::kMaxPayload;
}
bool prefill_shape(uint32_t width, uint32_t tokens, uint32_t picks, uint32_t rows) {
    return width && width <= 16384 && tokens && tokens <= kExpertPrefillTokens && picks &&
           picks <= kExpertPrefillPicks && rows && rows <= tokens * picks &&
           20 + uint64_t(rows) * 12 + uint64_t(tokens) * width * 4 <= expert_wire::kMaxPrefillPayload;
}
constexpr uint32_t kMaxRows = kExpertPrefillTokens * kExpertPrefillPicks;
static_assert(kExpertComputeRows <= kMaxRows);

struct Reader {
    const std::vector<uint8_t>& b; size_t at=0;
    uint64_t get(size_t n) {uint64_t v=0; for(size_t i=0;i<n;++i) v|=uint64_t(b[at++])<<(8*i); return v;}

    // Call only after checking the exact frame length.
    void read_floats(std::vector<float>& values, size_t count) {
        values.resize(count);
        if constexpr (std::endian::native == std::endian::little) {
            const size_t bytes = count * sizeof(float);
            std::memcpy(values.data(), b.data() + at, bytes);
            at += bytes;
        } else {
            for (float& value : values) value = std::bit_cast<float>((uint32_t)get(4));
        }
    }
};

void append_floats(std::vector<uint8_t>& bytes, const std::vector<float>& values) {
    if (values.empty()) return;
    if constexpr (std::endian::native == std::endian::little) {
        const auto* data = reinterpret_cast<const unsigned char*>(values.data());
        bytes.insert(bytes.end(), data, data + values.size() * sizeof(float));
    } else {
        for (float value : values) expert_wire::append_u32(bytes, std::bit_cast<uint32_t>(value));
    }
}
}
bool all_finite(const float* values,size_t count) {
    // No early exit, so the scan vectorizes: a wide result is tens of MiB.
    constexpr uint32_t exponent=0x7f800000u;
    uint32_t bad=0;
    for(size_t i=0;i<count;++i) bad|=(std::bit_cast<uint32_t>(values[i])&exponent)==exponent;
    return !bad;
}
bool validate_expert_compute(const ExpertComputeRequest& r,std::string& err) {
    const bool prefill = !r.weights.empty();
    const bool valid = prefill
        ? r.routes.size() <= kExpertPrefillTokens * kExpertPrefillPicks && r.weights.size() == r.routes.size() &&
          prefill_shape(r.width, r.tokens, r.picks, (uint32_t)r.routes.size())
        : r.tokens >= 1 && r.tokens <= kExpertComputeTokens && r.picks >= 1 && r.picks <= kExpertComputePicks &&
          shape(r.width, r.routes.size()) && r.routes.size() <= uint64_t(r.tokens) * r.picks;
    const bool activations_ok = r.q8.empty() ? r.activations.size() == uint64_t(r.tokens) * r.width
        : prefill && r.activations.empty() && r.q8.size() == expert_prefill_q8_bytes(r.width, r.tokens);
    if (!valid || !activations_ok) return fail(err, "invalid bounded request geometry");
    if (!all_finite(r.weights.data(), r.weights.size())) return fail(err, "nonfinite route weight");
    std::bitset<kMaxRows> seen;
    std::array<uint32_t,kMaxRows> expert;
    for(const auto& route:r.routes) {
        if(route.row>=r.tokens*r.picks || seen[route.row]) return fail(err,"duplicate or invalid routed row");
        const uint32_t first=route.row/r.picks*r.picks;
        for(uint32_t row=first;row<first+r.picks;++row)
            if(seen[row] && expert[row]==route.expert) return fail(err,"duplicate or invalid routed row");
        seen[route.row]=true;expert[route.row]=route.expert;
    }
    if(!all_finite(r.activations.data(),r.activations.size())) return fail(err,"nonfinite activation");
    return true;
}
bool match_expert_result(const ExpertComputeRequest& request,const std::vector<ExpertRoute>& routes,
                         const ExpertComputeResult& r,std::string& err) {
    const bool prefill = !request.weights.empty();
    const size_t rows = prefill ? request.tokens : routes.size();
    if (r.width != request.width || r.rows.size() != rows || r.values.size() != rows * r.width ||
        uint64_t(r.cpu_rows) + r.gpu_rows != routes.size())
        return fail(err, "result geometry disagrees with request");
    if (prefill && r.cpu_rows) return fail(err, "prefill must run on GPUs");
    for (size_t i=0; i < rows; ++i)
        if (r.rows[i] != (prefill ? i : routes[i].row)) return fail(err, "result row coverage or order mismatch");
    return true;
}
bool validate_expert_result(const ExpertComputeRequest& request,const ExpertComputeResult& r,std::string& err) {
    if(!match_expert_result(request,request.routes,r,err)) return false;
    return all_finite(r.values.data(),r.values.size()) || fail(err,"nonfinite expert result");
}
std::vector<uint8_t> encode_expert_compute(const ExpertComputeRequest& r) {return encode_expert_compute(r,r.routes,r.weights);}
std::vector<uint8_t> encode_expert_compute(const ExpertComputeRequest& r,const std::vector<ExpertRoute>& routes,
                                           const std::vector<float>& weights) {
    std::vector<uint8_t> b;
    b.reserve(20 + routes.size() * 8 + (r.activations.size() + weights.size()) * sizeof(float) + r.q8.size());
    for(uint32_t v:{r.layer,r.width,r.tokens,r.picks,(uint32_t)routes.size()}) expert_wire::append_u32(b,v);
    for(const auto& e:routes) {expert_wire::append_u32(b,e.expert);expert_wire::append_u32(b,e.row);}
    append_floats(b,r.activations);
    b.insert(b.end(), r.q8.begin(), r.q8.end());
    append_floats(b,weights);
    return b;
}
namespace {
bool read_expert_compute(const std::vector<uint8_t>& b,ExpertComputeRequest& r,std::string& err,bool prefill,bool q8) {
    if(b.size()<20 || b.size()>(prefill ? expert_wire::kMaxPrefillPayload : expert_wire::kMaxPayload))
        return fail(err,"invalid request size");
    Reader in{b};
    r.layer=(uint32_t)in.get(4);r.width=(uint32_t)in.get(4);r.tokens=(uint32_t)in.get(4);r.picks=(uint32_t)in.get(4);
    const uint32_t rows=(uint32_t)in.get(4);
    const bool valid = prefill ? prefill_shape(r.width,r.tokens,r.picks,rows)
        : shape(r.width,rows) && r.tokens && r.tokens <= kExpertComputeTokens && r.picks && r.picks <= kExpertComputePicks;
    const uint64_t activation_bytes = q8 ? expert_prefill_q8_bytes(r.width, r.tokens) : uint64_t(r.tokens)*r.width*4;
    if(!valid || (q8 && !prefill) || b.size()!=20+uint64_t(rows)*(prefill ? 12 : 8)+activation_bytes)
        return fail(err,"malformed request length");
    r.routes.resize(rows);
    for(auto& route:r.routes) {route.expert=(uint32_t)in.get(4);route.row=(uint32_t)in.get(4);}
    r.q8.clear();r.activations.clear();
    if (q8) {
        r.q8.assign(b.data() + in.at, b.data() + in.at + activation_bytes);
        in.at += (size_t)activation_bytes;
    } else {
        in.read_floats(r.activations, (size_t)r.tokens * r.width);
    }
    in.read_floats(r.weights, prefill ? rows : 0);
    return validate_expert_compute(r,err);
}
}
bool decode_expert_compute(const std::vector<uint8_t>& b,ExpertComputeRequest& out,std::string& err,bool prefill,bool q8) {
    if(read_expert_compute(b,out,err,prefill,q8)) return true;
    out={};return false;
}
std::vector<uint8_t> encode_expert_result(const ExpertComputeResult& r) {
    std::vector<uint8_t> b;
    encode_expert_result(r,b);
    return b;
}
void encode_expert_result(const ExpertComputeResult& r,std::vector<uint8_t>& b) {
    b.clear();
    b.reserve(48 + r.rows.size() * 4 + r.values.size() * sizeof(float));
    expert_wire::append_u32(b,r.width);expert_wire::append_u32(b,(uint32_t)r.rows.size());
    for(uint64_t v:{r.total_us,r.prepare_us,r.submit_us,r.drain_us}) expert_wire::append_u64(b,v);
    expert_wire::append_u32(b,r.cpu_rows);expert_wire::append_u32(b,r.gpu_rows);
    for(uint32_t row:r.rows) expert_wire::append_u32(b,row);
    append_floats(b,r.values);
}
namespace {
bool read_expert_result(const std::vector<uint8_t>& b,ExpertComputeResult& r,std::string& err,bool prefill) {
    if(b.size()<48 || b.size()>(prefill ? expert_wire::kMaxPrefillPayload : expert_wire::kMaxPayload))
        return fail(err,"invalid result size");
    Reader in{b};r.width=(uint32_t)in.get(4);const uint32_t rows=(uint32_t)in.get(4);
    r.total_us=in.get(8);r.prepare_us=in.get(8);r.submit_us=in.get(8);r.drain_us=in.get(8);
    r.cpu_rows=(uint32_t)in.get(4);r.gpu_rows=(uint32_t)in.get(4);
    const bool valid = prefill ? prefill_shape(r.width, rows, 1, rows) && !r.cpu_rows &&
                       r.gpu_rows >= 1 && r.gpu_rows <= uint64_t(rows) * kExpertPrefillPicks
        : shape(r.width,rows) && uint64_t(r.cpu_rows)+r.gpu_rows==rows;
    if(!valid || b.size()!=48+uint64_t(rows)*4+uint64_t(rows)*r.width*4)
        return fail(err,"malformed result length or counts");
    std::bitset<kExpertComputeRows> seen;
    r.rows.resize(rows);
    for(uint32_t i=0;i<rows;++i) {
        const auto row=(uint32_t)in.get(4);
        if (prefill ? row != i : row >= kExpertComputeRows || seen[row])
            return fail(err,"duplicate or invalid result row");
        if(!prefill) seen[row]=true;
        r.rows[i]=row;
    }
    in.read_floats(r.values, (size_t)rows * r.width);
    return all_finite(r.values.data(),r.values.size()) || fail(err, "nonfinite result");
}
}
bool decode_expert_result(const std::vector<uint8_t>& b,ExpertComputeResult& out,std::string& err,bool prefill) {
    if(read_expert_result(b,out,err,prefill)) return true;
    out={};return false;
}
}
