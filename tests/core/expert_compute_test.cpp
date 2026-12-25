#include "basalt/core/expert_compute.hpp"
#include "basalt/core/expert_prefill_parts.hpp"
#include "basalt/core/expert_wire.hpp"
#include <algorithm>
#include <bit>
#include <cstdio>
#include <limits>
using namespace basalt::core;
namespace {
int errors=0;void check(bool ok,const char* what) {if(!ok){std::printf("FAIL: %s\n",what);++errors;}}
}
int main() {
    std::string err;
    ExpertComputeRequest r;r.layer=3;r.width=4096;r.tokens=8;r.picks=8;r.activations.resize(8*4096,0.25f);
    r.activations[0] = std::bit_cast<float>(0x3f123456u);
    for(uint32_t t=0;t<8;++t) for(uint32_t k=0;k<8;++k) r.routes.push_back({k,t*8+k});
    check(validate_expert_compute(r,err),"maximum decode shape");
    auto bytes=encode_expert_compute(r);ExpertComputeRequest decoded;
    const uint8_t float_bytes[] = {0x56, 0x34, 0x12, 0x3f};
    check(std::equal(std::begin(float_bytes), std::end(float_bytes), bytes.begin() + 20 + 64 * 8),
          "request activations use the established little-endian layout");
    check(decode_expert_compute(bytes,decoded,err) && encode_expert_compute(decoded)==bytes,"request exact round trip");
    for(size_t size:{0u,19u,20u,127u,131071u}) {
        auto b=bytes;b.resize(size);check(!decode_expert_compute(b,decoded,err) && decoded.activations.empty(),"truncated request is transactional");
    }
    for(int mode=0;mode<10;++mode) {
        auto bad=r;
        if(mode==0) bad.tokens=kExpertComputeTokens + 1;
        if(mode==1) bad.picks=kExpertComputePicks + 1;
        if(mode==2) bad.width=0;
        if(mode==3) bad.routes[1].row=0;
        if(mode==4) bad.routes[1].expert=0;
        if(mode==5) bad.routes[0].row=64;
        if(mode==6) bad.activations.pop_back();
        if(mode==7) bad.activations[0]=std::numeric_limits<float>::infinity();
        if(mode==8) bad.activations[0]=std::numeric_limits<float>::quiet_NaN();
        if(mode==9) {bad.width=16384;bad.activations.resize(8*16384);}
        check(!validate_expert_compute(bad,err),"invalid shape, route or input refused");
        check(!decode_expert_compute(encode_expert_compute(bad),decoded,err),"malformed request refused on wire");
    }
    auto sparse=r;sparse.routes={{7,63},{1,9},{2,2}};
    check(validate_expert_compute(sparse,err),"noncontiguous worker subset keeps global row IDs");
    ExpertComputeResult result;result.width=4096;result.rows={63,9,2};result.values.resize(3*4096,0.5f);
    result.values[0] = r.activations[0];
    result.cpu_rows=1;result.gpu_rows=2;result.total_us=10;result.prepare_us=1;result.submit_us=2;result.drain_us=7;
    ExpertComputeResult output;
    auto encoded=encode_expert_result(result);
    check(std::equal(std::begin(float_bytes), std::end(float_bytes), encoded.begin() + 48 + 3 * 4),
          "result values use the established little-endian layout");
    check(decode_expert_result(encoded,output,err) && encode_expert_result(output)==encoded && validate_expert_result(sparse,output,err),"sparse result exact round trip and coverage");
    for(int mode=0;mode<7;++mode) {
        auto bad=result;
        if(mode==0) bad.rows[0]=62;
        if(mode==1) std::swap(bad.rows[0],bad.rows[1]);
        if(mode==2) bad.rows.pop_back();
        if(mode==3) bad.values.pop_back();
        if(mode==4) bad.width=4095;
        if(mode==5) bad.cpu_rows=UINT32_MAX;
        if(mode==6) bad.values[0]=std::numeric_limits<float>::quiet_NaN();
        check(!validate_expert_result(sparse,bad,err),"bad output never passes request coverage");
    }
    for(size_t size:{0u,47u,48u,127u}) {
        auto b=encoded;b.resize(size);check(!decode_expert_result(b,output,err) && output.values.empty(),"truncated result is transactional");
    }
    for(size_t at:{4u,40u,48u}) {
        auto b=encoded;std::fill_n(b.begin()+at,4,255);check(!decode_expert_result(b,output,err),"bounded decoder rejects mutated lengths/counts/row IDs");
    }
    std::fill_n(encoded.begin() + 48 + 3 * 4, 4, 0xff);
    check(!decode_expert_result(encoded,output,err) && output.values.empty(),
          "nonfinite payload after a valid header is rejected transactionally");

    ExpertComputeRequest hy4;
    hy4.layer = 1;
    hy4.width = 1536;
    hy4.tokens = kExpertComputeTokens;
    hy4.picks = 16;
    hy4.activations.resize(size_t(hy4.width) * hy4.tokens, 0.25f);
    ExpertComputeResult hy4_result;
    hy4_result.width = hy4.width;
    for (uint32_t row = 0; row < hy4.tokens * hy4.picks; ++row) {
        hy4.routes.push_back({row, row});
        hy4_result.rows.push_back(row);
    }
    hy4_result.gpu_rows = (uint32_t)hy4_result.rows.size();
    hy4_result.values.resize(hy4_result.rows.size() * hy4.width, 0.5f);
    const auto hy4_request = encode_expert_compute(hy4);
    const auto hy4_response = encode_expert_result(hy4_result);
    check(decode_expert_compute(hy4_request, decoded, err) &&
          encode_expert_compute(decoded) == hy4_request, "HY4 16-pick native request round trip");
    check(decode_expert_result(hy4_response, output, err) &&
          validate_expert_result(hy4, output, err) && output.values == hy4_result.values,
          "HY4 result includes all 256 route IDs under the native payload limit");
    hy4.weights.resize(hy4.routes.size(), 0.5f);
    check(!validate_expert_compute(hy4, err) &&
          !decode_expert_compute(encode_expert_compute(hy4), decoded, err, true),
          "weighted wide prefill keeps its existing eight-pick limit");

    ExpertComputeRequest prompt;
    prompt.layer = 20;
    prompt.width = 5120;
    prompt.tokens = kExpertPrefillTokens;
    prompt.picks = 6;
    prompt.activations.resize(size_t(prompt.tokens) * prompt.width, 0.25f);
    for (uint32_t token = 0; token < prompt.tokens; ++token) {
        prompt.routes.push_back({token % 384, token * prompt.picks});
        prompt.weights.push_back(0.5f);
    }
    const auto request = encode_expert_compute(prompt);
    namespace wire = expert_wire;
    wire::Header header{wire::Kind::Prefill, (uint32_t)request.size(), {}, 1};
    header.session[0] = 5;
    wire::EncodedHeader frame;
    check(request.size() > wire::kMaxPayload && wire::encode_header(header, frame, err), "large bounded prefill frame");
    header.kind = wire::Kind::Execute;
    check(!wire::encode_header(header, frame, err), "decode cannot use the prefill frame cap");
    header.kind = wire::Kind::Prefill;
    header.bytes = wire::kMaxPrefillPayload + 4;
    check(!wire::encode_header(header, frame, err), "prefill cannot exceed its frame cap");
    check(decode_expert_compute(request, decoded, err, true) && decoded.weights == prompt.weights &&
          decoded.activations == prompt.activations, "prefill request round trip");
    check(!decode_expert_compute(request, decoded, err), "decode rejects the prefill payload");
    auto truncated = request;
    truncated.resize(truncated.size() - sizeof(float));
    check(!decode_expert_compute(truncated, decoded, err, true) && decoded.activations.empty(),
          "truncated prefill request is transactional");
    prompt.weights.back() = std::numeric_limits<float>::infinity();
    check(!validate_expert_compute(prompt, err), "nonfinite route weight is invalid");
    prompt.weights.back() = 0.5f;

    ExpertComputeResult sums;
    sums.width = prompt.width;
    sums.gpu_rows = (uint32_t)prompt.routes.size();
    for (uint32_t token = 0; token < prompt.tokens; ++token) sums.rows.push_back(token);
    sums.values.resize(prompt.activations.size(), 0.5f);
    auto partial = encode_expert_result(sums);
    check(decode_expert_result(partial, output, err, true) && validate_expert_result(prompt, output, err) &&
          output.values == sums.values, "one per-token partial per worker");
    check(!decode_expert_result(partial, output, err), "decode rejects the large partial result");
    sums.rows.back() = 0;
    check(!decode_expert_result(encode_expert_result(sums), output, err, true), "bad prefill result row coverage");
    sums.rows.back() = prompt.tokens - 1;
    sums.cpu_rows = 1;
    --sums.gpu_rows;
    check(!validate_expert_result(prompt, sums, err), "prefill result must report all routes ran on GPU");
    prompt.q8.resize((size_t)expert_prefill_q8_bytes(prompt.width, prompt.tokens), 0x08);
    prompt.activations.clear();
    const auto packed = encode_expert_compute(prompt);
    check(expert_prefill_q8_bytes(prompt.width, 1024) == 5898240 && prompt.q8.size() == 4 * 5898240 &&
          packed.size() < request.size(), "bounded packed matrix size");
    check(decode_expert_compute(packed, decoded, err, true, true) &&
          decoded.weights == prompt.weights && decoded.q8 == prompt.q8 && decoded.activations.empty(),
          "packed prefill request round trip");
    check(!decode_expert_compute(packed, decoded, err, true), "FP32 prefill rejects Q8 payload");
    check(!decode_expert_compute(request, decoded, err, true, true), "packed prefill rejects FP32 payload");
    check(!decode_expert_compute(packed, decoded, err, false, true), "decode rejects packed activations");
    prompt.q8.pop_back();
    check(!validate_expert_compute(prompt, err), "incorrect packed size is invalid");
    for (const uint32_t tokens : {1024u, 2048u, kExpertPrefillTokens, kExpertPrefillTokens + 1}) {
        ExpertComputeRequest block;
        block.layer = 20;
        block.width = 5120;
        block.tokens = tokens;
        block.picks = kExpertPrefillPicks;
        block.q8.resize((size_t)expert_prefill_q8_bytes(block.width, tokens), 0x08);
        for (uint32_t row = 0; row < tokens * block.picks; ++row) block.routes.push_back({row % 384, row});
        block.weights.resize(block.routes.size(), 0.5f);
        const bool fits = tokens <= kExpertPrefillTokens;
        const auto bytes = encode_expert_compute(block);
        header.kind = wire::Kind::PrefillQ8;
        header.bytes = (uint32_t)bytes.size();
        check(validate_expert_compute(block, err) == fits && decode_expert_compute(bytes, decoded, err, true, true) == fits,
              "every pick of a block up to the transport bound, and none past it");
        check(!fits || (decoded.routes.size() == block.routes.size() && decoded.q8 == block.q8 &&
                        wire::encode_header(header, frame, err)), "a full block keeps its routes and fits a frame");
    }
    std::vector<uint8_t> reused(encoded.size() + 9, 0xff);
    encode_expert_result(result, reused);
    check(reused == encode_expert_result(result), "a result encoded into used storage leaves nothing of the last one");
    for (const uint32_t tokens : {1u, 7u, 1000u, 4096u})
        for (uint32_t parts = 1; parts <= tokens; parts = parts < tokens ? std::min(parts * 2, tokens) : tokens + 1) {
            uint32_t next = 0;
            bool whole = true;
            for (uint32_t i = 0; i < parts; ++i) {
                const PrefillPart p = prefill_part(tokens, parts, i);
                whole = whole && p.first == next && p.tokens > 0 && p.tokens <= tokens / parts + 1;
                next = p.first + p.tokens;
            }
            check(whole && next == tokens, "a block's parts cover each token once, near-equal and none empty");
        }
    using Bytes = std::array<size_t, 2>;
    check(prefill_room(Bytes{10, 20}, Bytes{10, 25}, 0, 5) == PrefillRoom::Held, "large enough buffers need no room");
    check(prefill_room(Bytes{30, 20}, Bytes{10, 25}, 25, 5) == PrefillRoom::Grow, "a grown buffer gives its old memory back");
    check(prefill_room(Bytes{30, 10}, Bytes{10, 25}, 24, 5) == PrefillRoom::Rebuild, "memory held past the need counts once given back");
    check(prefill_room(Bytes{30, 25}, Bytes{10, 25}, 24, 5) == PrefillRoom::Short, "no room but by smaller parts");
    std::printf("expert compute codec: %d failures\n",errors);return errors?1:0;
}
