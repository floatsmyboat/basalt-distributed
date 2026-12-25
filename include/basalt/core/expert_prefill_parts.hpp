// include/basalt/core/expert_prefill_parts.hpp - a prompt block in parts, for a card without room for all of its rows.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace basalt::core {

/// Tokens first .. first + tokens of a block.
struct PrefillPart { uint32_t first = 0, tokens = 0; };
/// Part `i` of `parts` near-equal ones (parts <= tokens). A part has the bits of a block of just its tokens. They differ
/// from the whole block's by rounding: MMQ cuts a product between processors where the row count puts it.
inline PrefillPart prefill_part(uint32_t tokens, uint32_t parts, uint32_t i) {
    const uint32_t first = (uint32_t)(uint64_t(tokens) * i / parts);
    return {first, (uint32_t)(uint64_t(tokens) * (i + 1) / parts) - first};
}

enum class PrefillRoom {
    Held,     ///< every buffer is large enough
    Grow,     ///< the short ones fit beside the others
    Rebuild,  ///< they fit once every buffer is given back: some hold more than this block needs
    Short,    ///< the block needs smaller parts
};
/// Whether buffers of `need` bytes fit on a card with `free` bytes left, `keep` of them for others. A buffer that grows
/// gives its old memory back first.
template <size_t N>
PrefillRoom prefill_room(const std::array<size_t, N>& need, const std::array<size_t, N>& held, uint64_t free, uint64_t keep) {
    uint64_t grow = 0, total = 0, owned = 0;
    for (size_t i = 0; i < N; ++i) {
        if (need[i] > held[i]) grow += need[i] - held[i];
        total += need[i];
        owned += held[i];
    }
    if (grow == 0) return PrefillRoom::Held;
    if (grow + keep <= free) return PrefillRoom::Grow;
    return total + keep <= free + owned ? PrefillRoom::Rebuild : PrefillRoom::Short;
}
}  // namespace basalt::core
