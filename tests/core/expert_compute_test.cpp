#include "basalt/core/expert_compute.hpp"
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
        if(mode==0) bad.tokens=9;
        if(mode==1) bad.picks=9;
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
    std::printf("expert compute codec: %d failures\n",errors);return errors?1:0;
}
