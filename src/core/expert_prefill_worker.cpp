#include "basalt/core/expert_prefill_worker.hpp"

#include "basalt/core/expert_prefill_gpu.hpp"
#include "basalt/core/expert_prefill_parts.hpp"
#include "basalt/core/expert_store.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/log.hpp"
#include "basalt/prefill/moe_mmq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <future>
#include <map>
#include <numeric>
#include <stdexcept>

namespace basalt::core {
namespace {
namespace mmq = basalt::prefill::mmq;
using Clock = std::chrono::steady_clock;
constexpr int kGroup = 8;
constexpr uint64_t kKeepFree = 128ull << 20;   // left on the card for the kernels' own scratch

uint64_t elapsed(Clock::time_point start) {
    return (uint64_t)std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - start).count();
}
void check(cudaError_t code) {
    if (code != cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}

struct Group {
    ExpertResidentBlob blob;
    std::vector<uint32_t> routes;
};

/// The rows a card runs for some tokens of a block, their experts in groups of kGroup.
struct Part {
    PrefillPart range;
    std::vector<Group> groups;           ///< the experts with a row here
    std::vector<int32_t> token_rows;     ///< row -> token of the block
    std::vector<int32_t> route_map;      ///< token and pick -> row, -1: another card's
    std::vector<float> route_weights;
    std::vector<std::array<int32_t, kGroup + 1>> boundaries;
    size_t group_rows = 0;               ///< the most rows of one group: its products' inputs and hidden rows
};
std::vector<Part> divide(const ExpertComputeRequest& req, const std::vector<Group>& groups, uint32_t n) {
    std::vector<Part> parts(n);
    for (uint32_t i = 0; i < n; ++i) {
        Part& part = parts[i];
        part.range = prefill_part(req.tokens, n, i);
        const uint32_t first = part.range.first * req.picks, last = first + part.range.tokens * req.picks;
        for (const Group& group : groups) {
            Group mine{group.blob, {}};
            for (const uint32_t route : group.routes)
                if (req.routes[route].row >= first && req.routes[route].row < last) mine.routes.push_back(route);
            if (!mine.routes.empty()) part.groups.push_back(std::move(mine));
        }
        part.route_map.assign(last - first, -1);
        part.route_weights.resize(last - first);
        part.boundaries.resize((part.groups.size() + kGroup - 1) / kGroup);
        for (size_t g = 0; g < part.groups.size(); ++g) {
            auto& bounds = part.boundaries[g / kGroup];
            for (const uint32_t route : part.groups[g].routes) {
                const auto row = req.routes[route].row;
                part.route_map[row - first] = (int32_t)part.token_rows.size();
                part.route_weights[row - first] = req.weights[route];
                part.token_rows.push_back((int32_t)(row / req.picks));
            }
            const size_t at = g % kGroup;
            bounds[at + 1] = bounds[at] + (int32_t)part.groups[g].routes.size();
            part.group_rows = std::max(part.group_rows, (size_t)bounds[at + 1]);
        }
    }
    return parts;
}

struct Device {
    int index;
    /// Memory that grows with the blocks sent: a card holds the rows of the experts it runs, not every row of a block.
    struct Buffer {
        void* data = nullptr;
        size_t bytes = 0;
    };
    enum { kToken, kMap, kIdent, kX, kWeight, kGu, kRows, kSum, kQToken, kQInput, kQHidden, kBuffers };
    using Sizes = std::array<size_t, kBuffers>;
    std::array<Buffer, kBuffers> buffers;
    int64_t numbered = 0;      ///< the rows kIdent numbers
    uint32_t most_parts = 1;   ///< the most parts a block needed so far
    float* host = nullptr;
    size_t host_bytes = 0;
    cudaStream_t compute = nullptr, copy = nullptr;
    std::unique_ptr<mmq::Context> mmq_context;
    std::vector<void*> allocations;
    struct Stage {
        uint8_t* blobs = nullptr;
        const void** matrix = nullptr;
        int32_t* bounds = nullptr;
        cudaEvent_t copied = nullptr, done = nullptr;
        size_t stride = 0;
    };
    std::array<Stage, 2> stages;
    explicit Device(int device) : index(device) {}
    ~Device() {
        OnDevice here(index);
        if (compute) cudaStreamSynchronize(compute);
        if (copy) cudaStreamSynchronize(copy);
        mmq_context.reset();
        for (auto& slot : stages) {
            if (slot.done) cudaEventDestroy(slot.done);
            if (slot.copied) cudaEventDestroy(slot.copied);
            if (slot.blobs) cudaFree(slot.blobs);
        }
        for (void* p : allocations) cudaFree(p);
        release();
        if (host) cudaFreeHost(host);
        if (compute) cudaStreamDestroy(compute);
        if (copy) cudaStreamDestroy(copy);
    }
    template<typename T>
    void alloc(T*& out, size_t bytes) {
        void* memory = nullptr;
        check(cudaMalloc(&memory, bytes));
        allocations.push_back(memory);
        out = static_cast<T*>(memory);
    }
    void release() {
        for (Buffer& b : buffers) {
            if (b.data) cudaFree(b.data);
            b = {};
        }
        numbered = 0;
    }
    template<typename T>
    T* at(int buffer) const { return static_cast<T*>(buffers[(size_t)buffer].data); }
    /// Buffers of at least `need` bytes, a quarter more where one grows and the card has it: the rows a card runs vary
    /// from layer to layer. False: they do not fit, and the block runs in smaller parts. Both streams are idle here.
    bool fit(const Sizes& need) {
        Sizes held;
        for (size_t i = 0; i < held.size(); ++i) held[i] = buffers[i].bytes;
        if (prefill_room(need, held, 0, 0) == PrefillRoom::Held) return true;
        size_t free = 0, total = 0;
        check(cudaMemGetInfo(&free, &total));
        const PrefillRoom room = prefill_room(need, held, free, kKeepFree);
        if (room == PrefillRoom::Short) return false;
        if (room == PrefillRoom::Rebuild) {
            release();
            held = {};
        }
        Sizes roomy = need;
        for (size_t i = 0; i < roomy.size(); ++i) roomy[i] = need[i] > held[i] ? need[i] + need[i] / 4 : held[i];
        const bool spare = room == PrefillRoom::Grow && prefill_room(roomy, held, free, kKeepFree) == PrefillRoom::Grow;
        for (size_t i = 0; i < need.size(); ++i) {
            Buffer& b = buffers[i];
            if (b.bytes >= need[i]) continue;
            if (b.data) check(cudaFree(b.data));
            b = {};
            if (i == kIdent) numbered = 0;
            const size_t bytes = spare ? roomy[i] : need[i];
            if (cudaMalloc(&b.data, bytes) != cudaSuccess) {   // the free memory lies in pieces
                b.data = nullptr;
                release();
                return false;
            }
            b.bytes = bytes;
        }
        return true;
    }
    void init() {
        OnDevice here(index);
        allocations.reserve(4);
        check(cudaStreamCreateWithFlags(&compute, cudaStreamNonBlocking));
        check(cudaStreamCreateWithFlags(&copy, cudaStreamNonBlocking));
        mmq_context = std::make_unique<mmq::Context>();
        for (auto& slot : stages) {
            alloc(slot.matrix, 3 * mmq::kGatherGroupMax * sizeof(void*));
            alloc(slot.bounds, (kGroup + 1) * sizeof(int32_t));
            check(cudaEventCreateWithFlags(&slot.copied, cudaEventDisableTiming));
            check(cudaEventCreateWithFlags(&slot.done, cudaEventDisableTiming));
        }
    }

    void run(const kernels::NativeExpertLayout& layout, const ExpertComputeRequest& req,
             const std::vector<Group>& groups, const std::atomic<bool>& cancel) {
        OnDevice here(index);
        const int width = int(req.width), hidden = int(layout.n_ff);
        const size_t activation_bytes = (size_t)req.tokens * req.width * sizeof(float);
        const size_t stride = (layout.bytes + 255) & ~size_t(255);
        if (!mmq::fits(layout.gu_type, 2 * hidden) || !mmq::fits(layout.d_type, width) ||
            mmq::read_past_bytes(layout.gu_type, width) || mmq::read_past_bytes(layout.d_type, hidden) ||
            layout.bytes != layout.down_off + size_t(width) * layout.d_row)
            throw std::runtime_error("prefill MMQ requires aligned native expert matrices without scale tails");

        for (auto& slot : stages) if (slot.stride < stride) {
            if (slot.blobs) {
                uint8_t* old = slot.blobs;
                slot.blobs = nullptr;
                check(cudaFree(old));
            }
            if (cudaMalloc((void**)&slot.blobs, stride * kGroup) != cudaSuccess) {
                release();   // the block's own buffers come back below, in parts if need be
                check(cudaMalloc((void**)&slot.blobs, stride * kGroup));
            }
            slot.stride = stride;
        }

        if (host_bytes < activation_bytes) {
            if (host) check(cudaFreeHost(host));
            host = nullptr;
            host_bytes = 0;
            check(cudaMallocHost((void**)&host, activation_bytes));
            host_bytes = activation_bytes;
        }
        std::vector<Part> parts;
        for (uint32_t n = 1;; n = std::min(2 * n, req.tokens)) {
            parts = divide(req, groups, n);
            Sizes need{};
            need[kQToken] = mmq::q8_bytes(req.tokens, width);
            need[kX] = req.q8.empty() ? activation_bytes : 0;
            const auto most = [&](int buffer, size_t bytes) { need[(size_t)buffer] = std::max(need[(size_t)buffer], bytes); };
            for (const Part& part : parts) {
                const size_t pairs = size_t(part.range.tokens) * req.picks, active = part.token_rows.size();
                most(kToken, active * sizeof(int32_t));
                most(kIdent, active * sizeof(int32_t));
                most(kMap, pairs * sizeof(int32_t));
                most(kWeight, pairs * sizeof(float));
                most(kRows, active * width * sizeof(float));
                most(kSum, size_t(part.range.tokens) * width * sizeof(float));
                most(kGu, part.group_rows * hidden * 2 * sizeof(float));
                most(kQInput, mmq::q8_bytes((int64_t)part.group_rows, width));
                most(kQHidden, mmq::q8_bytes((int64_t)part.group_rows, hidden));
            }
            if (fit(need)) break;
            if (n == req.tokens)
                throw std::runtime_error("GPU " + std::to_string(index) + " has no room for one token's prompt workspace");
        }
        if (parts.size() > most_parts) {
            most_parts = (uint32_t)parts.size();
            basalt::log::info("basalt worker", "GPU %d is short of memory: a prompt block of %u tokens runs in %u parts",
                              index, req.tokens, most_parts);
        }
        // Buffers above remain alive until both streams have drained, including on exception.
        struct Drain {
            Device& device;
            ~Drain() {
                cudaStreamSynchronize(device.copy);
                cudaStreamSynchronize(device.compute);
            }
        } drain{*this};
        if (const auto rows = (int64_t)(buffers[kIdent].bytes / sizeof(int32_t)); numbered != rows) {
            mmq::iota(at<int32_t>(kIdent), rows, compute);
            numbered = rows;
        }
        if (req.q8.empty()) {
            check(cudaMemcpyAsync(at<float>(kX), req.activations.data(), activation_bytes, cudaMemcpyHostToDevice, compute));
            mmq::quantize(at<float>(kX), nullptr, at<void>(kQToken), layout.gu_type, width, width, req.tokens, compute);
        } else {
            if (req.q8.size() != mmq::q8_payload_bytes(req.tokens, width))
                throw std::runtime_error("prefill q8 wire shape disagrees with MMQ");
            check(cudaMemcpyAsync(at<void>(kQToken), req.q8.data(), req.q8.size(), cudaMemcpyHostToDevice, compute));
        }
        for (const Part& part : parts) {
            if (cancel.load()) return;
            run_part(layout, req, part, cancel);
        }
    }

    void run_part(const kernels::NativeExpertLayout& layout, const ExpertComputeRequest& req, const Part& part,
                  const std::atomic<bool>& cancel) {
        const int width = int(req.width), hidden = int(layout.n_ff);
        const auto& groups = part.groups;
        const auto& token_rows = part.token_rows;
        const auto& boundaries = part.boundaries;
        auto* d_token = at<int32_t>(kToken);
        auto* d_map = at<int32_t>(kMap);
        auto* d_weight = at<float>(kWeight);
        auto* d_ident = at<int32_t>(kIdent);
        auto* d_rows = at<float>(kRows);
        auto* d_sum = at<float>(kSum);
        auto* d_gu = at<float>(kGu);
        auto* d_q_input = at<uint8_t>(kQInput);
        auto* d_q_hidden = at<uint8_t>(kQHidden);
        if (!token_rows.empty())
            check(cudaMemcpyAsync(d_token, token_rows.data(), token_rows.size() * sizeof(int32_t), cudaMemcpyHostToDevice, compute));
        check(cudaMemcpyAsync(d_map, part.route_map.data(), part.route_map.size() * sizeof(int32_t), cudaMemcpyHostToDevice, compute));
        check(cudaMemcpyAsync(d_weight, part.route_weights.data(), part.route_weights.size() * sizeof(float), cudaMemcpyHostToDevice, compute));

        size_t offset = 0;
        for (size_t i = 0; i < boundaries.size() && !cancel.load(); ++i) {
            auto& slot = stages[i % stages.size()];
            if (i >= stages.size()) check(cudaStreamWaitEvent(copy, slot.done, 0));
            const int count = (int)std::min<size_t>(kGroup, groups.size() - i * kGroup);
            const auto& bounds = boundaries[i];
            mmq::GatherGroup addresses;
            addresses.n = count;
            size_t max_rows = 0;
            for (int j = 0; j < count; ++j) {
                const Group& group = groups[i * kGroup + (size_t)j];
                const auto* source = (const uint8_t*)group.blob.data;
                if (group.blob.gpu >= 0) {
                    addresses.blob[j] = source;
                } else {
                    auto* target = slot.blobs + (size_t)j * slot.stride;
                    const size_t split = group.blob.split;
                    if (split) check(cudaMemcpyAsync(target, source, split, cudaMemcpyHostToDevice, copy));
                    check(cudaMemcpyAsync(target + split, source + split, layout.bytes - split, cudaMemcpyHostToDevice, copy));
                    addresses.blob[j] = target;
                }
                max_rows = std::max(max_rows, group.routes.size());
            }
            mmq::point_group(addresses, layout.up_off, layout.down_off, slot.matrix, copy);
            check(cudaMemcpyAsync(slot.bounds, bounds.data(), (size_t)(count + 1) * sizeof(int32_t), cudaMemcpyHostToDevice, copy));
            check(cudaEventRecord(slot.copied, copy));
            check(cudaStreamWaitEvent(compute, slot.copied, 0));
            const int active = bounds[(size_t)count];
            mmq::gather_q8(at<void>(kQToken), req.tokens, d_token + offset, d_q_input, active, width, compute);
            mmq::Product product;
            product.type = layout.gu_type;
            product.w_rows = 2 * hidden;
            product.w_cols = width;
            product.n = count;
            product.xq = d_q_input;
            product.bounds = slot.bounds;
            product.ids = d_ident;
            product.total_rows = active;
            product.max_rows = (int64_t)max_rows;
            product.dst = d_gu;
            product.ld_dst = product.w_rows;
            product.w_ptrs = slot.matrix;
            mmq_context->run(product, compute);
            mmq::swiglu_clamped_quantize(d_gu, nullptr, d_q_hidden, layout.d_type, active, hidden, layout.swiglu_limit, compute);
            product.type = layout.d_type;
            product.w_rows = width;
            product.w_cols = hidden;
            product.ld_dst = width;
            product.xq = d_q_hidden;
            product.ids = d_ident + offset;
            product.dst = d_rows;
            product.w_ptrs = slot.matrix + 2 * mmq::kGatherGroupMax;
            mmq_context->run(product, compute);
            check(cudaEventRecord(slot.done, compute));
            offset += (size_t)active;
        }
        if (cancel.load()) return;
        expert_prefill_partial(d_rows, d_map, d_weight, part.range.tokens, req.picks, req.width, d_sum, compute);
        check(cudaGetLastError());
        check(cudaMemcpyAsync(host + size_t(part.range.first) * width, d_sum, size_t(part.range.tokens) * width * sizeof(float),
                              cudaMemcpyDeviceToHost, compute));
        check(cudaStreamSynchronize(compute));
    }
};
}

struct ExpertPrefillWorker::State {
    std::map<int, std::unique_ptr<Device>> devices;
};

ExpertPrefillWorker::ExpertPrefillWorker() = default;
ExpertPrefillWorker::~ExpertPrefillWorker() = default;
bool ExpertPrefillWorker::execute(const ExpertStore& store, const kernels::NativeExpertLayout& layout,
                                  const ExpertComputeRequest& req, const std::atomic<bool>& cancel,
                                  ExpertComputeResult& out, std::string& err) {
    const auto start = Clock::now();
    try {
        if (!state_) {
            auto state = std::make_unique<State>();
            for (const auto& pool : store.plan().pools)
                if (pool.gpu >= 0) state->devices.emplace(pool.gpu, std::make_unique<Device>(pool.gpu));
            if (state->devices.empty()) throw std::runtime_error("no worker GPUs");
            for (const auto& [id, device] : state->devices) device->init();
            state_ = std::move(state);
        }
        std::map<uint32_t, Group> by_expert;
        for (uint32_t i = 0; i < req.routes.size(); ++i) {
            const uint32_t expert = req.routes[i].expert;
            auto [it, inserted] = by_expert.try_emplace(expert);
            if (inserted) {
                it->second.blob = store.expert({ExpertSet::Main, req.layer, expert});
                if (!it->second.blob.data || it->second.blob.bytes != layout.bytes)
                    throw std::runtime_error("prefill route names an unowned expert");
            }
            it->second.routes.push_back(i);
        }
        std::map<int, std::vector<Group>> work;
        std::map<int, uint64_t> cost;
        for (auto& [expert, group] : by_expert)
            if (group.blob.gpu >= 0) {
                cost[group.blob.gpu] += group.routes.size();
                work[group.blob.gpu].push_back(std::move(group));
            }
        for (const auto& [id, device] : state_->devices) cost.try_emplace(id, 0);
        for (auto& [expert, group] : by_expert)
            if (group.blob.gpu < 0) {
                auto least = std::min_element(cost.begin(), cost.end(), [](const auto& a, const auto& b) {
                    return a.second < b.second;
                });
                least->second += 32 + group.routes.size();
                work[least->first].push_back(std::move(group));
            }
        out.prepare_us = elapsed(start);
        const auto running = Clock::now();
        std::vector<std::future<void>> jobs;
        for (const auto& [id, groups] : work) {
            auto* device = state_->devices.at(id).get();
            jobs.push_back(std::async(std::launch::async, [&layout, &req, &groups, &cancel, device] {
                device->run(layout, req, groups, cancel);
            }));
        }
        for (auto& job : jobs) job.get();
        out.drain_us = elapsed(running);
        if (cancel.load()) throw std::runtime_error("cancelled");
        out.width = req.width;
        out.gpu_rows = (uint32_t)req.routes.size();
        out.cpu_rows = 0;
        out.submit_us = 0;
        out.rows.resize(req.tokens);
        std::iota(out.rows.begin(), out.rows.end(), 0);
        for (const auto& [id, groups] : work) {
            const float* partial = state_->devices.at(id)->host;
            const size_t count = (size_t)req.tokens * req.width;
            if (out.values.empty()) out.values.assign(partial, partial + count);
            else for (size_t i = 0; i < count; ++i) out.values[i] += partial[i];
        }
        out.total_us = elapsed(start);
        return true;
    } catch (const std::exception& e) {
        out = {};
        err = std::string("expert worker prefill: ") + e.what();
        return false;
    }
}
}
