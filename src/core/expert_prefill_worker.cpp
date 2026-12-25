#include "basalt/core/expert_prefill_worker.hpp"

#include "basalt/core/expert_prefill_gpu.hpp"
#include "basalt/core/expert_store.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/iq_kernels.hpp"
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

struct Device {
    int index;
    /// Memory that grows with the blocks sent: a card holds the rows of the experts it runs, not every row of a block.
    struct Buffer {
        void* data = nullptr;
        size_t bytes = 0;
    };
    Buffer token, map, ident, x, weight, gu, rows, sum, q_token, q_input, q_hidden;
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
        for (const Buffer* b : {&token, &map, &ident, &x, &weight, &gu, &rows, &sum, &q_token, &q_input, &q_hidden})
            if (b->data) cudaFree(b->data);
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
    /// `buffer` with room for `bytes`, a quarter more when it grows: the rows a card runs vary from layer to layer.
    /// Both streams are idle here.
    template<typename T>
    T* room(Buffer& buffer, size_t bytes) {
        if (buffer.bytes < bytes) {
            if (buffer.data) check(cudaFree(buffer.data));
            buffer = {};
            for (const size_t size : {bytes + bytes / 4, bytes}) {
                if (cudaMalloc(&buffer.data, size) == cudaSuccess) {
                    buffer.bytes = size;
                    break;
                }
                buffer.data = nullptr;
            }
            if (!buffer.data)
                throw std::runtime_error("GPU " + std::to_string(index) + " has no room for " +
                                         std::to_string((bytes + (1u << 20) - 1) >> 20) +
                                         " MiB of prompt workspace; use a smaller prompt block");
        }
        return static_cast<T*>(buffer.data);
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
        const size_t pairs = size_t(req.tokens) * req.picks;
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
            check(cudaMalloc((void**)&slot.blobs, stride * kGroup));
            slot.stride = stride;
        }

        std::vector<int32_t> token_rows;
        std::vector<int32_t> route_map(pairs, -1);
        std::vector<float> route_weights(pairs);
        std::vector<std::array<int32_t, kGroup + 1>> boundaries((groups.size() + kGroup - 1) / kGroup);
        for (size_t g = 0; g < groups.size(); ++g) {
            auto& bounds = boundaries[g / kGroup];
            for (uint32_t route_index : groups[g].routes) {
                const auto row = req.routes[route_index].row;
                route_map[row] = (int32_t)token_rows.size();
                route_weights[row] = req.weights[route_index];
                token_rows.push_back((int32_t)(row / req.picks));
            }
            const int at = (int)(g % kGroup);
            bounds[(size_t)at + 1] = bounds[(size_t)at] + (int32_t)groups[g].routes.size();
        }
        size_t group_rows = 0;   // the most rows of one group: its products' inputs and hidden rows
        for (const auto& bounds : boundaries)
            group_rows = std::max(group_rows, (size_t)*std::max_element(bounds.begin(), bounds.end()));
        if (host_bytes < activation_bytes) {
            if (host) check(cudaFreeHost(host));
            host = nullptr;
            host_bytes = 0;
            check(cudaMallocHost((void**)&host, activation_bytes));
            host_bytes = activation_bytes;
        }
        auto* d_token = room<int32_t>(token, token_rows.size() * sizeof(int32_t));
        auto* d_map = room<int32_t>(map, pairs * sizeof(int32_t));
        auto* d_weight = room<float>(weight, pairs * sizeof(float));
        auto* d_rows = room<float>(rows, token_rows.size() * width * sizeof(float));
        auto* d_sum = room<float>(sum, activation_bytes);
        auto* d_gu = room<float>(gu, group_rows * hidden * 2 * sizeof(float));
        auto* d_q_token = room<uint8_t>(q_token, mmq::q8_bytes(req.tokens, width));
        auto* d_q_input = room<uint8_t>(q_input, mmq::q8_bytes((int64_t)group_rows, width));
        auto* d_q_hidden = room<uint8_t>(q_hidden, mmq::q8_bytes((int64_t)group_rows, hidden));
        auto* d_x = req.q8.empty() ? room<float>(x, activation_bytes) : nullptr;
        const size_t numbered = ident.bytes;
        auto* d_ident = room<int32_t>(ident, token_rows.size() * sizeof(int32_t));
        // Buffers above remain alive until both streams have drained, including on exception.
        struct Drain {
            Device& device;
            ~Drain() {
                cudaStreamSynchronize(device.copy);
                cudaStreamSynchronize(device.compute);
            }
        } drain{*this};
        if (ident.bytes != numbered) mmq::iota(d_ident, (int64_t)(ident.bytes / sizeof(int32_t)), compute);

        if (req.q8.empty()) {
            check(cudaMemcpyAsync(d_x, req.activations.data(), activation_bytes, cudaMemcpyHostToDevice, compute));
            mmq::quantize(d_x, nullptr, d_q_token, layout.gu_type, width, width, req.tokens, compute);
        } else {
            if (req.q8.size() != mmq::q8_payload_bytes(req.tokens, width))
                throw std::runtime_error("prefill q8 wire shape disagrees with MMQ");
            check(cudaMemcpyAsync(d_q_token, req.q8.data(), req.q8.size(), cudaMemcpyHostToDevice, compute));
        }
        check(cudaMemcpyAsync(d_token, token_rows.data(), token_rows.size() * sizeof(int32_t), cudaMemcpyHostToDevice, compute));
        check(cudaMemcpyAsync(d_map, route_map.data(), pairs * sizeof(int32_t), cudaMemcpyHostToDevice, compute));
        check(cudaMemcpyAsync(d_weight, route_weights.data(), pairs * sizeof(float), cudaMemcpyHostToDevice, compute));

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
            mmq::gather_q8(d_q_token, req.tokens, d_token + offset, d_q_input, active, width, compute);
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
        expert_prefill_partial(d_rows, d_map, d_weight, req.tokens, req.picks, req.width, d_sum, compute);
        check(cudaGetLastError());
        check(cudaMemcpyAsync(host, d_sum, activation_bytes, cudaMemcpyDeviceToHost, compute));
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
