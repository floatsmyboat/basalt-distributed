#pragma once
#include "basalt/core/expert_compute.hpp"
#include "basalt/core/expert_store.hpp"

#include <functional>
#include <optional>

namespace basalt::core {
/// Two experts of one layer that trade homes: `in` leaves RAM for the card that holds `out`.
struct ExpertSwap { uint32_t in=0,out=0; };

/// Which experts of a worker trade homes as its routes shift, from counts alone: the same requests from the same start
/// make the same trades. A layer's counts fade as its tokens pass, so they follow the text now generated.
class ExpertSwaps {
public:
    using Homes=std::function<ExpertResidentBlob(uint32_t expert)>;
    ExpertSwaps(size_t layers,size_t experts):experts_(experts),counts_(layers*experts),unit_(layers,1.0) {}
    /// Counts the routes of a request and returns the trade they call for: its most used RAM expert, once that is used
    /// clearly more than the layer's least used card expert.
    std::optional<ExpertSwap> next(uint32_t layer,uint32_t tokens,const std::vector<ExpertRoute>& routes,const Homes& home);
private:
    size_t experts_;
    std::vector<double> counts_;   ///< [layer][expert], in units that grow with the layer's tokens instead of fading here
    std::vector<double> unit_;     ///< [layer]: what one route counts now
};
}
