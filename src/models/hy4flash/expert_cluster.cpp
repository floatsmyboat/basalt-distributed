#include "models/hy4flash/expert_cluster.hpp"

#include "basalt/core/expert_cache.hpp"
#include "basalt/core/expert_wire.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/platform/file.hpp"
#include "models/hy4flash/session_internal.hpp"

#include <algorithm>
#include <cmath>

namespace basalt::models::hy4flash {
namespace {
bool native_worker_spec(const Pack& pack, core::NativeWorkerSpec& spec, std::string& err) {
    const auto& g = pack.geo;
    // Native FP32 requests preserve the NVFP4 gain trailer on both CPU and GPU workers.
    spec = {g.n_latent, g.n_ff_exp, g.n_used, g.n_expert, {}, false};
    spec.layers.resize(g.n_layers);
    const uint64_t section_bytes = pack.experts_range.bytes;
    std::vector<std::pair<uint64_t, uint64_t>> ranges;
    for (int l = g.n_dense; l < g.n_layers; ++l) {
        const auto& layer = pack.experts[l];
        const float clamp = g.clamp_exp[l];
        if (!layer.present ||
            !kernels::native_expert_supported(layer.gu_type, layer.d_type, g.n_latent, g.n_ff_exp) ||
            kernels::native_expert_layout(layer.gu_type, layer.d_type, g.n_latent, g.n_ff_exp, clamp).bytes
                != layer.blob_bytes ||
            layer.offset > section_bytes ||
            layer.blob_bytes > (section_bytes - layer.offset) / g.n_expert) {
            err = "hy4flash: invalid cluster expert layout at layer " + std::to_string(l);
            return false;
        }
        ranges.emplace_back(layer.offset, layer.offset + layer.blob_bytes * g.n_expert);
        spec.layers[l] = {layer.gu_type, layer.d_type, layer.blob_bytes, clamp};
    }
    std::sort(ranges.begin(), ranges.end());
    for (size_t i = 1; i < ranges.size(); ++i) {
        if (ranges[i].first < ranges[i - 1].second) {
            err = "hy4flash: overlapping expert layers";
            return false;
        }
    }
    return true;
}
}  // namespace

bool cluster_expert_catalog(const Pack& pack, core::ExpertCatalog& out, std::string& err) {
    out = {};
    core::NativeWorkerSpec spec;
    if (!native_worker_spec(pack, spec, err)) return false;
    const auto& g = pack.geo;
    core::ExpertCatalog catalog;
    catalog.width = spec.width;
    catalog.picks = spec.picks;
    for (int l = g.n_dense; l < g.n_layers; ++l) {
        const auto& layer = pack.experts[l];
        for (int expert = 0; expert < spec.experts; ++expert) {
            catalog.experts.push_back({{core::ExpertSet::Main, (uint32_t)l, (uint32_t)expert},
                                       layer.blob_bytes, pack.experts_range.offset + layer.offset +
                                                             layer.blob_bytes * expert});
        }
    }
    const int routed_layers = g.n_layers - g.n_dense;
    if (g.n_layers == 42 && g.n_dense == 1 && spec.experts == 512) {
        const core::FileRange profile(platform::install_root() + "/data/profiles/hy4flash-42x512.prof");
        if (profile.exists()) {
            std::vector<std::pair<int32_t, int32_t>> ranked;
            int64_t slots = 0;
            if (!core::read_expert_profile(core::FileRange(profile.path, 0, profile.size()),
                                           routed_layers, spec.experts, ranked, slots, err)) return false;
            for (uint32_t rank = 0; rank < ranked.size(); ++rank) {
                // The profile starts at the first MoE layer; the wire uses the global layer index.
                const auto [layer, expert] = ranked[rank];
                auto& blob = catalog.experts[(size_t)layer * spec.experts + expert];
                if (blob.priority != UINT32_MAX) {
                    err = "hy4flash: duplicate expert in cluster profile";
                    return false;
                }
                blob.priority = rank;
            }
        }
    }
    std::vector<uint8_t> layout;
    if (!pack.file.read("experts.layout", layout, err)) return false;
    catalog.layout_identity = core::sha256(layout.data(), layout.size());
    out = std::move(catalog);
    return true;
}

std::unique_ptr<core::ExpertWorkerExecutor> make_expert_worker(
    const std::string& path, core::ExpertStore& store, bool swap_homes, std::string& err) {
    Pack pack;
    core::NativeWorkerSpec spec;
    if (!open_pack(path, pack, err) || !native_worker_spec(pack, spec, err)) return nullptr;
    return core::make_native_expert_worker(std::move(spec), store, swap_homes, err);
}

bool Session::moe_cluster(int layer, int rows, std::string& err) {
    const size_t width = g_.n_latent, picks = g_.n_used;
    // Bound the worst case: a single worker owns every route in the window.
    const size_t wire_tokens = (core::expert_wire::kMaxPayload - 48) / (picks * (width + 1) * sizeof(float));
    const int chunk = std::min<size_t>(core::kExpertComputeTokens, wire_tokens);
    if (chunk == 0) {
        err = "expert cluster: an HY4 route window exceeds the wire payload";
        return false;
    }
    core::ExpertComputeRequest request;
    request.layer = layer;
    request.width = width;
    request.picks = picks;
    std::vector<int32_t> ids;
    std::vector<float> weights, expert_rows, reduced;
    for (int first = 0; first < rows; first += chunk) {
        const int tokens = std::min(chunk, rows - first);
        const size_t routes = (size_t)tokens * picks;
        request.tokens = tokens;
        request.activations.resize(tokens * width);
        ids.resize(routes);
        weights.resize(routes);
        const bool copied =
            cudaMemcpyAsync(request.activations.data(), xlat_ + first * width,
                            request.activations.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_) == cudaSuccess &&
            cudaMemcpyAsync(ids.data(), ids_ + first * picks, routes * sizeof(int32_t),
                            cudaMemcpyDeviceToHost, stream_) == cudaSuccess &&
            cudaMemcpyAsync(weights.data(), rw_ + first * picks, routes * sizeof(float),
                            cudaMemcpyDeviceToHost, stream_) == cudaSuccess;
        if (core::window_sync::host_sync(stream_) != cudaSuccess || !copied) {
            err = "expert cluster: cannot stage HY4 routes";
            return false;
        }
        request.routes.resize(routes);
        for (uint32_t i = 0; i < routes; ++i) request.routes[i] = {(uint32_t)ids[i], i};
        expert_rows.resize(routes * width);
        if (!m_.cluster()->execute(request, expert_rows, err)) return false;

        reduced.assign(tokens * width, 0.0f);
        for (size_t row = 0; row < routes; ++row) {
            float* token = reduced.data() + (row / picks) * width;
            const float* expert = expert_rows.data() + row * width;
            for (size_t col = 0; col < width; ++col)
                token[col] = std::fma(weights[row], expert[col], token[col]);
        }
        const auto copied_back = cudaMemcpyAsync(lat_out_ + first * width, reduced.data(),
                                                 reduced.size() * sizeof(float), cudaMemcpyHostToDevice, stream_);
        if (core::window_sync::host_sync(stream_) != cudaSuccess || copied_back != cudaSuccess) {
            err = "expert cluster: cannot upload the HY4 routed output";
            return false;
        }
        core::progress_beat();
    }
    return true;
}

}  // namespace basalt::models::hy4flash
