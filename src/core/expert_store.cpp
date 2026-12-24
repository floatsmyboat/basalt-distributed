#include "basalt/core/expert_store.hpp"
#include "basalt/core/device.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/platform/system.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <mutex>
#include <thread>

namespace basalt::core {
namespace {
bool check(cudaError_t e,const char* operation,std::string& err) {
    if(e==cudaSuccess) return true;
    err=std::string("expert store: ")+operation+": "+cudaGetErrorString(e); return false;
}
}
// The resident RAM pool is registered in slices of this size, whole huge pages.
constexpr uint64_t kRamSlice=1ull<<30;

struct ExpertStore::Impl {
    std::string path;
    ExpertLoadPlan plan;
    std::vector<uint8_t*> memory;   ///< each pool's base, in `ram` or on its device
    std::vector<RamAllocation> ram;
    std::vector<RamPin> pins;
    size_t experts=0;               ///< a row of `lookup`: the largest expert number and one
    std::vector<int32_t> lookup;    ///< [layer][expert] -> its entry of the plan, -1 for one this host does not own
    bool ready=false;
    Impl(std::string p,ExpertLoadPlan s):path(std::move(p)),plan(std::move(s)),memory(plan.pools.size(),nullptr),
        ram(plan.pools.size()),pins(plan.pools.size()) {
        size_t layers=0;
        for(const auto& entry:plan.entries) {
            layers=std::max<size_t>(layers,entry.key.layer+1);
            experts=std::max<size_t>(experts,entry.key.expert+1);
        }
        lookup.assign(layers*experts,-1);
        for(size_t i=0;i<plan.entries.size();++i) lookup[plan.entries[i].key.layer*experts+plan.entries[i].key.expert]=(int32_t)i;
    }
    ExpertLoadEntry* find(ExpertKey key) {
        const size_t at=key.layer*experts+key.expert;
        if(!ready || key.set!=ExpertSet::Main || key.expert>=experts || at>=lookup.size() || lookup[at]<0) return nullptr;
        return &plan.entries[(size_t)lookup[at]];
    }
    void release() noexcept {
        ready=false;
        for(size_t i=0;i<memory.size();++i) if(memory[i]) {
            const int gpu=plan.pools[i].gpu;
            if(gpu<0) {
                unpin_ram(memory[i],pins[i]);
                pins[i]={};
                ram[i].reset();
            } else if(cudaSetDevice(gpu)==cudaSuccess) cudaFree(memory[i]);
            memory[i]=nullptr;
        }
    }
    // Cards copy experts out of this memory for every wide block, and copy faster from huge pages.  A pinned page keeps
    // its size, so the fill comes first, and its faults may wait for the kernel to make huge pages: a load can.
    bool allocate_ram(size_t i,std::string& err) {
        const uint64_t bytes=plan.pools[i].bytes;
        const bool huge=!pin_reaches_cma(bytes);
        if(!ram[i].allocate(bytes,true,huge)) {err="expert store: resident RAM allocation: out of memory";return false;}
        memory[i]=ram[i].data();
        if(!ram[i].allocation_pinned()) {
            if(huge) platform::advise_hugepages_waiting(memory[i],ram[i].capacity());
            back_ram(memory[i],bytes);
        }
        std::vector<uint64_t> bounds;
        for(uint64_t at=0;at<ram[i].capacity();at+=kRamSlice) bounds.push_back(at);
        bounds.push_back(ram[i].capacity());
        pins[i]=pin_ram_slices(ram[i],bounds);
        if(pins[i].registered_bytes>=bytes) return true;
        err="expert store: resident RAM pin: "+pins[i].refused;
        return false;
    }
    std::vector<ExpertLiveMemory> snapshot() const {
        std::vector<ExpertLiveMemory> out{{-1,platform::pinnable_memory()}};
        for(const auto& pool:plan.pools) if(pool.gpu>=0) {
            size_t free=0,total=0;
            if(cudaSetDevice(pool.gpu)!=cudaSuccess || gpu_mem_info(&free,&total)!=cudaSuccess) free=0;
            out.push_back({pool.gpu,free});
        }
        return out;
    }
};
ExpertStore::ExpertStore(std::string path,ExpertLoadPlan plan):impl_(new Impl(std::move(path),std::move(plan))) {}
ExpertStore::~ExpertStore() { unload(); }
void ExpertStore::unload() noexcept { impl_->release(); }
bool ExpertStore::ready() const { return impl_->ready; }
const ExpertLoadPlan& ExpertStore::plan() const {return impl_->plan;}
ExpertResidentBlob ExpertStore::expert(ExpertKey key) const {
    const auto* entry=impl_->find(key);
    if(!entry) return {};
    const int32_t gpu=impl_->plan.pools[entry->pool].gpu;
    const uint64_t next=kRamSlice-entry->offset%kRamSlice;
    return {impl_->memory[entry->pool]+entry->offset,entry->bytes,gpu,gpu<0 && next<entry->bytes?next:0};
}
bool ExpertStore::exchange(ExpertKey ram,ExpertKey card,const uint8_t* arrived,void* stream,std::string& err) {
    const auto from=expert(ram),to=expert(card);
    if(!from.data || !to.data || from.gpu>=0 || to.gpu<0 || from.bytes!=to.bytes) {
        err="expert store: only a RAM expert and a card expert of one size trade homes";return false;
    }
    auto &in=*impl_->find(ram),&out=*impl_->find(card);
    auto* const host=impl_->memory[in.pool]+in.offset;
    auto* const slot=impl_->memory[out.pool]+out.offset;
    const auto queue=(cudaStream_t)stream;
    // A copy that fails part way leaves a home without its weights, and the store with nothing to compute from.
    impl_->ready=false;
    if((from.split && !check(cudaMemcpyAsync(host,slot,from.split,cudaMemcpyDeviceToHost,queue),"copy an expert to RAM",err)) ||
       !check(cudaMemcpyAsync(host+from.split,slot+from.split,from.bytes-from.split,cudaMemcpyDeviceToHost,queue),"copy an expert to RAM",err) ||
       !check(cudaMemcpyAsync(slot,arrived,to.bytes,cudaMemcpyDeviceToDevice,queue),"move an expert into its home",err)) return false;
    std::swap(in.pool,out.pool);
    std::swap(in.offset,out.offset);
    impl_->ready=true;
    return true;
}
bool ExpertStore::load(const std::atomic<bool>& cancel,ExpertLoadReport& report,std::string& err) {
    auto& m=*impl_;
    report={}; report.status=ExpertLoadStatus::Refused;
    if(m.ready) { err="expert store: weights already loaded"; return false; }
    m.release();
    const auto start=std::chrono::steady_clock::now();
    for(const auto& pool:m.plan.pools) report.pools.push_back({pool.gpu,(uint32_t)pool.experts,pool.bytes,pool.source_bytes,pool.reserved,0,0,UINT64_MAX});
    if(std::none_of(report.pools.begin(),report.pools.end(),[](const auto& p){return p.gpu<0;}))
        report.pools.insert(report.pools.begin(),{-1,0,0,0,m.plan.ram_reserved,0,0,UINT64_MAX});
    std::mutex report_mutex;
    const auto sample=[&] {
        const auto live=m.snapshot();
        std::lock_guard<std::mutex> lock(report_mutex);
        report.peak_rss_bytes=std::max<uint64_t>(report.peak_rss_bytes,platform::process_memory().rss_mib<<20);
        for(auto& pool:report.pools) for(const auto& memory:live) if(pool.gpu==memory.gpu) {
            if(!pool.before) pool.before=memory.available;
            pool.after=memory.available; pool.minimum=std::min(pool.minimum,memory.available);
        }
        return live;
    };
    const auto finish=[&](bool success) {
        if(!success) m.release();
        sample();
        report.elapsed_ms=(uint64_t)std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now()-start).count();
        return success;
    };
    if(cancel.load()) { report.status=ExpertLoadStatus::Cancelled; err="expert store: cancelled"; return finish(false); }
    try {
        if(!FileRange(m.path,0,m.plan.file_bytes).exists()) { err="expert store: source pack is missing or truncated"; return finish(false); }
        std::vector<int> devices;
        for(const auto& pool:m.plan.pools) if(pool.gpu>=0) devices.push_back(pool.gpu);
        // A private worker selects its first used device before the shared loader creates streams.
        const int primary=devices.empty()?0:devices.front();
        if(!check(cudaSetDevice(primary),"select worker device",err)) return finish(false);
        for(int device:devices) {
            if(!check(cudaSetDevice(device),"initialize worker device",err)) return finish(false);
            (void)device_info(device); // Reject cards this binary cannot execute on.
        }
        if(!check(cudaSetDevice(primary),"select primary worker device",err)) return finish(false);
        Loader loader;
        if(!loader.prepare(devices,err)) return finish(false);
        if(!admit_expert_load(m.plan,sample(),err)) return finish(false);
        if(cancel.load()) { report.status=ExpertLoadStatus::Cancelled; err="expert store: cancelled"; return finish(false); }
        report.status=ExpertLoadStatus::Failed;
        for(size_t i=0;i<m.plan.pools.size();++i) {
            const auto& pool=m.plan.pools[i];
            if(pool.gpu<0) {
                if(!check(cudaSetDevice(primary),"RAM allocation device",err) || !m.allocate_ram(i,err)) return finish(false);
            } else if(!check(cudaSetDevice(pool.gpu),"weight allocation device",err) ||
                      !check(cudaMalloc((void**)&m.memory[i],(size_t)pool.bytes),"resident GPU allocation",err)) return finish(false);
            sample();
        }
        LoadPlan reads;
        const int file=reads.file(m.path);
        for(const auto& entry:m.plan.entries) {
            const auto& pool=m.plan.pools[entry.pool];
            LoadItem item; item.file=file; item.off=entry.file_offset; item.bytes=entry.bytes;
            if(pool.gpu<0) item.host=m.memory[entry.pool]+entry.offset;
            else { item.dev=m.memory[entry.pool]+entry.offset; item.device=pool.gpu; }
            reads.add(item);
        }
        std::atomic<bool> stop{false},monitor_failed{false};
        std::thread monitor([&] {
            try {
                while(!stop.load()) { sample(); std::this_thread::sleep_for(std::chrono::milliseconds(50)); }
            } catch(...) { monitor_failed.store(true); }
        });
        bool loaded=false;
        try { loaded=loader.run(reads,err,&cancel); }
        catch(...) { stop.store(true); monitor.join(); throw; }
        stop.store(true); monitor.join();
        loader.release_staging();
        if(monitor_failed.load()) { err="expert store: memory sampling failed"; return finish(false); }
        if(!loaded || cancel.load()) {
            if(cancel.load()) { report.status=ExpertLoadStatus::Cancelled; err="expert store: cancelled"; }
            return finish(false);
        }
        report.source_bytes=reads.counted();
        // Verify full small blobs and deterministic positions in every large blob, including both ends.
        std::array<uint8_t,65536> expected{},actual{};
        for(const auto& entry:m.plan.entries) {
            if(cancel.load()) { report.status=ExpertLoadStatus::Cancelled; err="expert store: cancelled"; return finish(false); }
            const auto& pool=m.plan.pools[entry.pool];
            const uint64_t take=std::min<uint64_t>(entry.bytes,expected.size());
            const uint64_t positions[]={0,(entry.bytes-take)/2,entry.bytes-take};
            for(size_t j=0;j<(entry.bytes<=take?1:3);++j) {
                const uint64_t offset=positions[j];
                if(!read_range_at(FileRange(m.path,0,m.plan.file_bytes),entry.file_offset+offset,expected.data(),take,err)) return finish(false);
                const auto* source=m.memory[entry.pool]+entry.offset+offset;
                if(pool.gpu<0) std::memcpy(actual.data(),source,(size_t)take);
                else if(!check(cudaSetDevice(pool.gpu),"verification device",err) ||
                        !check(cudaMemcpy(actual.data(),source,(size_t)take,cudaMemcpyDeviceToHost),"weight readback",err)) return finish(false);
                if(std::memcmp(expected.data(),actual.data(),(size_t)take)) { err="expert store: weight copy verification mismatch"; return finish(false); }
                ++report.verified_samples;
            }
        }
        const auto live=sample();
        for(const auto& pool:report.pools) if(pool.minimum<pool.reserved) {
            err="expert store: reserve crossed during loading"; return finish(false);
        }
        for(const auto& memory:live) {
            uint64_t reserved=memory.gpu<0?m.plan.ram_reserved:0;
            for(const auto& pool:m.plan.pools) if(pool.gpu==memory.gpu) reserved=pool.reserved;
            if(memory.available<reserved) { err="expert store: reserve no longer available after loading"; return finish(false); }
        }
        report.status=ExpertLoadStatus::Loaded; m.ready=true;
        return finish(true);
    } catch(const std::exception& e) { err=std::string("expert store: ")+e.what(); return finish(false); }
}
}  // namespace basalt::core
