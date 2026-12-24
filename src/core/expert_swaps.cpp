#include "basalt/core/expert_swaps.hpp"

#include <cmath>

namespace basalt::core {
namespace {
constexpr double kHalfLife=200;   // tokens until a count has faded to half: a passage, not a sentence or a whole chat
constexpr double kMargin=1.5;     // recent uses the incoming expert is ahead by, so near equals do not trade back and forth
constexpr double kLargestUnit=1e100;
}

std::optional<ExpertSwap> ExpertSwaps::next(uint32_t layer,uint32_t tokens,const std::vector<ExpertRoute>& routes,const Homes& home) {
    double* counts=counts_.data()+layer*experts_;
    double& unit=unit_[layer];
    unit*=std::exp2(tokens/kHalfLife);
    if(unit>kLargestUnit) {
        for(size_t e=0;e<experts_;++e) counts[e]/=unit;
        unit=1;
    }
    for(const auto& route:routes) counts[route.expert]+=unit;
    std::optional<uint32_t> in,out;
    for(const auto& route:routes) if(home(route.expert).gpu<0 && (!in || counts[route.expert]>counts[*in])) in=route.expert;
    const double margin=kMargin*unit;
    if(!in || counts[*in]<=margin) return {};
    for(uint32_t e=0;e<experts_;++e) if(home(e).gpu>=0 && (!out || counts[e]<counts[*out])) out=e;
    if(!out || counts[*in]<=counts[*out]+margin) return {};
    return ExpertSwap{*in,*out};
}
}
