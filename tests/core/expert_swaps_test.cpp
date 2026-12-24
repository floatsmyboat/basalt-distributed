// Which experts trade homes, from counts alone: no device is touched.
#include "basalt/core/expert_swaps.hpp"

#include <cstdio>
#include <vector>

using namespace basalt::core;
namespace {
int fails=0;
void check(bool ok,const char* what) {if(!ok) {std::printf("FAIL: %s\n",what);++fails;}}
/// Six experts a layer: 0-2 on card 0, 3 and 4 in RAM, 5 another host's.
struct Layer {
    std::vector<int32_t> gpu{0,0,0,-1,-1,-1};
    uint8_t weights=0;
    ExpertResidentBlob operator()(uint32_t e) const {return {e==5 ? nullptr : &weights,1,gpu[e],0};}
};
}
int main() {
    ExpertSwaps swaps(2,6);
    Layer layer;
    const auto use=[&](uint32_t l,std::vector<uint32_t> experts) {
        std::vector<ExpertRoute> routes;
        for(uint32_t k=0;k<experts.size();++k) routes.push_back({experts[k],k});
        return swaps.next(l,1,routes,layer);
    };
    check(!use(0,{3}),"one use trades nothing");
    check(!use(1,{3}),"layers count apart");
    auto swap=use(0,{3,0});
    check(swap && swap->in==3 && swap->out==1,"the second use brings it in for the least used card expert, the first of equals");
    layer.gpu[3]=0;layer.gpu[1]=-1;
    check(!use(0,{3,0}),"card experts trade nothing");
    for(int i=0;i<40;++i) check(!(i%2 ? use(0,{0,2,3}) : use(0,{0,2,3,4})),"an expert used less than every card expert stays in RAM");
    // the text moves on: what it used before fades, and makes room
    Layer fresh;layer=fresh;ExpertSwaps shifted(1,6);
    const auto shift=[&](std::vector<uint32_t> experts) {
        std::vector<ExpertRoute> routes;
        for(uint32_t k=0;k<experts.size();++k) routes.push_back({experts[k],k});
        return shifted.next(0,1,routes,layer);
    };
    for(int i=0;i<400;++i) check(!shift({0,1,2}),"steady use of the card's own experts");
    int until=0;
    while(until<1000 && !shift({4})) ++until;
    check(until>50 && until<200,"an expert in use overtakes one that fell quiet, within a passage");
    // counts stay finite over any number of tokens
    for(int i=0;i<200000;++i) shift({0,1,2});
    swap={};
    for(int i=0;i<1000 && !swap;++i) swap=shift({4});
    check(swap && swap->in==4,"a long run still trades");
    std::printf("expert swaps: %d failures\n",fails);
    return fails ? 1 : 0;
}
