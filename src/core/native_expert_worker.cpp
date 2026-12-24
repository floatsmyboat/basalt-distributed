#include "basalt/core/native_expert_worker.hpp"
#include "basalt/core/expert_store.hpp"
#include "basalt/core/expert_swaps.hpp"
#include "basalt/core/expert_prefill_worker.hpp"
#include "basalt/core/device.hpp"
#include "basalt/log.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/prefill/cpu_split.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstring>
#include <limits>
#include <map>
#include <optional>

namespace basalt::core {
namespace {
using Clock=std::chrono::steady_clock;
uint64_t us(Clock::time_point begin) {return (uint64_t)std::chrono::duration_cast<std::chrono::microseconds>(Clock::now()-begin).count();}
void cu(cudaError_t e) {if(e!=cudaSuccess) throw core::CudaError(cudaGetErrorString(e),(int)e);}
struct Metadata {
    unsigned long long ptr[kExpertComputeRows]{};
    int32_t start[kExpertComputeRows + 1]{},count=0,dst[kExpertComputeRows]{},tok[kExpertComputeRows]{};
};
/// RAM experts one launch of a card reads from its staging slots. A request with more takes several launches in turn.
constexpr int kStagedExperts = 8;
/// One expert's rows on a card: its weights there, or in RAM and staged first.
struct CardGroup {
    core::ExpertResidentBlob blob;
    std::vector<size_t> routes;
    bool arriving=false;   ///< a RAM expert about to make its home on this card
};
struct Gpu {
    int device=0; cudaStream_t stream=nullptr;
    /// Experts arriving from RAM: each trades homes on `trades`, behind the requests, while its slot holds the weights.
    struct Arrival {
        uint8_t* weights=nullptr;
        cudaEvent_t done=nullptr;
        int64_t layer=-1;   ///< the layer whose trade may still run
    };
    std::array<Arrival,2> arrivals;
    size_t arrival=0;
    cudaStream_t trades=nullptr;
    cudaEvent_t computed=nullptr;
    std::vector<void*> memory;
    float *x=nullptr,*out=nullptr,*host=nullptr;
    void *act=nullptr,*scratch=nullptr;
    uint8_t* staged=nullptr;
    Metadata* meta=nullptr;
    explicit Gpu(int d):device(d) {}
    ~Gpu() {
        if(cudaSetDevice(device)!=cudaSuccess) return;
        if(stream) cudaStreamSynchronize(stream);
        if(trades) cudaStreamSynchronize(trades);
        for(auto* p:memory) cudaFree(p);
        if(host) cudaFreeHost(host);
        for(auto& slot:arrivals) if(slot.done) cudaEventDestroy(slot.done);
        if(computed) cudaEventDestroy(computed);
        if(trades) cudaStreamDestroy(trades);
        if(stream) cudaStreamDestroy(stream);
    }
    void* alloc(size_t bytes) {void* p=nullptr; cu(cudaMalloc(&p,bytes));memory.push_back(p);return p;}
    void init(int width,size_t act_bytes,size_t scratch_bytes,size_t max_rows) {
        memory.reserve(6+arrivals.size());
        cu(cudaSetDevice(device)); (void)core::device_info(device);
        cu(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        x=(float*)alloc((size_t)width*kExpertComputeTokens*sizeof(float));
        act=alloc(act_bytes*kExpertComputeTokens);scratch=alloc(scratch_bytes);
        size_t output_bytes=(size_t)width*max_rows*sizeof(float);
        out=(float*)alloc(output_bytes);meta=(Metadata*)alloc(sizeof(Metadata));
        cu(cudaHostAlloc((void**)&host,output_bytes,cudaHostAllocPortable));
    }
    /// Copies a RAM expert into staging slot `at`. The slots are made on first use: the load has filled the card up to the
    /// reserve that holds them.
    const uint8_t* stage(const core::ExpertResidentBlob& blob,int at,size_t stride) {
        if(!staged) staged=(uint8_t*)alloc(stride*kStagedExperts);
        return copy_in(blob,staged+(size_t)at*stride);
    }
    /// Copies a RAM expert into the next arrival slot, made on first use as the staging slots are, once the slot's last trade
    /// has read it.
    const uint8_t* arrive(const core::ExpertResidentBlob& blob,size_t stride) {
        if(!trades) {
            cu(cudaStreamCreateWithFlags(&trades,cudaStreamNonBlocking));
            cu(cudaEventCreateWithFlags(&computed,cudaEventDisableTiming));
        }
        auto& slot=arrivals[arrival=(arrival+1)%arrivals.size()];
        if(!slot.weights) {
            slot.weights=(uint8_t*)alloc(stride);
            cu(cudaEventCreateWithFlags(&slot.done,cudaEventDisableTiming));
        }
        settle(slot);
        return copy_in(blob,slot.weights);
    }
    /// The last arrival takes the home of `out`, whose weights go to RAM, once this card's launches have read both.
    bool trade(ExpertStore& store,core::ExpertKey in,core::ExpertKey out,std::string& err) {
        auto& slot=arrivals[arrival];
        cu(cudaEventRecord(computed,stream));
        cu(cudaStreamWaitEvent(trades,computed,0));
        if(!store.exchange(in,out,slot.weights,trades,err)) return false;
        cu(cudaEventRecord(slot.done,trades));
        slot.layer=in.layer;
        return true;
    }
    /// Waits for the trades of `layer`.
    void settle(uint32_t layer) {for(auto& slot:arrivals) if(slot.layer==(int64_t)layer) settle(slot);}
private:
    static void settle(Arrival& slot) {
        if(slot.layer<0) return;
        cu(cudaEventSynchronize(slot.done));
        slot.layer=-1;
    }
    const uint8_t* copy_in(const core::ExpertResidentBlob& blob,uint8_t* to) {
        if(blob.split) cu(cudaMemcpyAsync(to,blob.data,blob.split,cudaMemcpyHostToDevice,stream));
        cu(cudaMemcpyAsync(to+blob.split,blob.data+blob.split,blob.bytes-blob.split,cudaMemcpyHostToDevice,stream));
        return to;
    }
};
struct WaitTotals {
    uint64_t batches=0, cpu_submit_us=0, cpu_finish_us=0, gpu_sync_us=0;
};
size_t row_capacity(size_t rows) {
    return std::max(size_t{64}, std::bit_ceil(rows));
}
class Worker final:public core::ExpertWorkerExecutor {
public:
    Worker(NativeWorkerSpec spec, ExpertStore& store, bool swap_homes): spec_(std::move(spec)), store_(store) {
        if (swap_homes) swaps_.emplace(spec_.layers.size(), (size_t)spec_.experts);
    }
    ~Worker() override {
        for (size_t i=0;i<waits_.size();++i) {
            const auto& times=waits_[i];
            if (!times.batches) continue;
            basalt::log::info("basalt worker", "expert waits %s: batches %llu CPU submit %llu us CPU finish %llu us GPU sync %llu us",
                i ? "batched" : "single", (unsigned long long)times.batches, (unsigned long long)times.cpu_submit_us,
                (unsigned long long)times.cpu_finish_us, (unsigned long long)times.gpu_sync_us);
        }
        if (trades_) basalt::log::info("basalt worker", "experts that traded homes: %llu, waited for %llu us",
                                       (unsigned long long)trades_, (unsigned long long)settle_us_);
    }
    void init() {
        if (spec_.width <= 0 || spec_.width > 16384 || spec_.hidden <= 0 || spec_.picks <= 0 ||
            spec_.picks > (int)kExpertComputePicks || spec_.experts < spec_.picks || spec_.layers.empty())
            throw std::runtime_error("unsupported worker geometry");
        formats_.resize(spec_.layers.size());
        layouts_.resize(spec_.layers.size());
        const size_t max_rows = row_capacity(kExpertComputeTokens * (size_t)spec_.picks);
        size_t act = 0, scratch = 0;
        for (size_t i = 0; i < spec_.layers.size(); ++i) {
            const auto& layer = spec_.layers[i];
            if (!layer.bytes) continue;
            std::string err;
            if (!kernels::cpu::native_fmt(layer.gu_type, layer.down_type, spec_.width, spec_.hidden,
                                          formats_[i], err, layer.swiglu_limit))
                throw std::runtime_error(err);
            layouts_[i] = kernels::native_expert_layout(layer.gu_type, layer.down_type, spec_.width,
                                                        spec_.hidden, layer.swiglu_limit);
            if (layouts_[i].bytes != layer.bytes) throw std::runtime_error("expert layout mismatch");
            act = std::max(act, kernels::native_expert_act_bytes(formats_[i]));
            scratch = std::max(scratch, kernels::native_expert_scratch_bytes(layouts_[i], max_rows));
        }
        if (!act || !scratch) throw std::runtime_error("no routed expert layouts");
        const auto& pools=store_.plan().pools;
        if(std::any_of(pools.begin(),pools.end(),[](const auto& p) {return p.gpu<0;}))
            pool_=std::make_unique<kernels::cpu::ExpertPool>(kernels::cpu::start_pool_workers(0,false,kernels::cpu::PoolAffinity::All),kernels::cpu::PoolAffinity::All);
        for(const auto& layer:spec_.layers) staged_stride_=std::max<size_t>(staged_stride_,(layer.bytes+255)&~uint64_t(255));
        for(const auto& p:pools) if(p.gpu>=0) {
            auto gpu=std::make_unique<Gpu>(p.gpu);
            gpu->init(spec_.width,act,scratch,max_rows);
            gpus_.emplace(p.gpu,std::move(gpu));
        }
        price_shares();
    }
    bool execute(const core::ExpertComputeRequest& r,const std::atomic<bool>& cancel,core::ExpertComputeResult& out,std::string& err) override {
        const auto begin=Clock::now();
        if (!store_.ready() || r.width != (uint32_t)spec_.width || r.picks > (uint32_t)spec_.picks ||
            r.layer >= spec_.layers.size() || !spec_.layers[r.layer].bytes) {
            err = "expert worker: weights or geometry unavailable";
            return false;
        }
        try {
            const auto started=Clock::now();
            for(auto& [d,gpu]:gpus_) gpu->settle(r.layer);
            settle_us_+=us(started);
        } catch(const std::exception& e) {err=std::string("expert worker: ")+e.what();return false;}
        if (!r.weights.empty()) {
            if (!spec_.gpu_prefill) {err="expert worker: this model does not support GPU prefill";return false;}
            return prefill_.execute(store_, layouts_[r.layer], r, cancel, out, err);
        }
        core::ExpertComputeResult result;result.width=r.width;
        result.values.assign(r.routes.size()*r.width,std::numeric_limits<float>::quiet_NaN());
        std::map<uint32_t,core::ExpertResidentBlob> blobs;
        for(const auto& row:r.routes) {
            auto blob=store_.expert({core::ExpertSet::Main,r.layer,row.expert});
            if(row.expert>=(uint32_t)spec_.experts || !blob.data || blob.bytes!=layouts_[r.layer].bytes) {
                err="expert worker: request names an unowned expert";return false;
            }
            blobs.emplace(row.expert,blob);result.rows.push_back(row.row);
        }
        if(cancel.load()) {err="expert worker: cancelled";return false;}
        std::optional<ExpertSwap> swap;
        if(swaps_) swap=swaps_->next(r.layer,r.tokens,r.routes,[&](uint32_t expert) {return store_.expert({core::ExpertSet::Main,r.layer,expert});});
        const int swap_card=swap ? store_.expert({core::ExpertSet::Main,r.layer,swap->out}).gpu : -1;
        bool arrived=false;
        bool cpu_running=false;
        std::map<int,std::vector<size_t>> mapping;
        std::map<int,std::vector<CardGroup>> groups;
        std::map<int,std::vector<Metadata>> metadata;
        std::vector<uint8_t> quant;
        std::array<kernels::cpu::ExpertJobMulti,kExpertComputeRows> jobs{}; int njobs=0;
        auto& waits=waits_[r.tokens>1];
        const auto drain=[&] {
            if(cpu_running) {
                const auto started=Clock::now();
                pool_->finish_split_multi_native();cpu_running=false;
                waits.cpu_finish_us+=us(started);
            }
            const auto started=Clock::now();
            cudaError_t first=cudaSuccess;
            for(const auto& [d,m]:mapping) {
                auto e=cudaSetDevice(d);
                if(e==cudaSuccess) e=cudaStreamSynchronize(gpus_.at(d)->stream);
                if(first==cudaSuccess && e!=cudaSuccess) first=e;
            }
            waits.gpu_sync_us+=us(started);
            cu(first); // Every other device must drain even when one reports failure.
        };
        try {
            const auto& fmt=formats_[r.layer];
            if(pool_) {
                quant.resize((size_t)r.tokens*fmt.act_bytes);
                for(uint32_t t=0;t<r.tokens;++t) kernels::cpu::native_quant_act(fmt,r.activations.data()+(size_t)t*r.width,quant.data()+(size_t)t*fmt.act_bytes);
            }
            const auto on_card=card_routes(r,blobs,swap);
            std::map<int,int> copies;
            for(const auto& [d,gpu]:gpus_) copies[d]=0;
            for(const auto& [expert,blob]:blobs) {
                CardGroup group{blob,{}};
                kernels::cpu::ExpertJobMulti* job=nullptr;
                for(size_t i=0;i<r.routes.size();++i) if(r.routes[i].expert==expert) {
                    if(on_card[i]) {group.routes.push_back(i);++result.gpu_rows;continue;}
                    if(!job || job->nt==kernels::cpu::MAXT) {job=&jobs[njobs++];job->blob=blob.data;}
                    job->nact[job->nt]=quant.data()+(size_t)(r.routes[i].row/r.picks)*fmt.act_bytes;
                    job->out[job->nt]=result.values.data()+i*r.width;++job->nt;++result.cpu_rows;
                }
                if(group.routes.empty()) continue;
                if(blob.gpu>=0) {groups[blob.gpu].push_back(std::move(group));continue;}
                if(swap && expert==swap->in) {
                    group.arriving=true;++copies[swap_card];groups[swap_card].push_back(std::move(group));continue;
                }
                const auto card=std::min_element(copies.begin(),copies.end(),[](const auto& a,const auto& b) {return a.second<b.second;});
                ++card->second;groups[card->first].push_back(std::move(group));
            }
            result.prepare_us=us(begin); const auto submit=Clock::now();
            if(njobs) {
                cpu_running=pool_->start_split_multi_native(fmt,jobs.data(),njobs);
                waits.cpu_submit_us+=us(submit);
            }
            const size_t launch_rows = row_capacity(r.tokens * (size_t)r.picks);
            for(auto& [d,work]:groups) {
                if(cancel.load()) break;
                auto& gpu=*gpus_.at(d);auto& rows=mapping[d];cu(cudaSetDevice(d));
                cu(cudaMemcpyAsync(gpu.x,r.activations.data(),r.activations.size()*4,cudaMemcpyHostToDevice,gpu.stream));
                kernels::native_expert_act_rows(fmt,gpu.x,r.tokens,gpu.act,gpu.stream);
                auto& launches=metadata[d];launches.reserve(work.size());
                for(size_t next=0;next<work.size();) {
                    auto& m=launches.emplace_back();int entries=0;
                    for(int staged=0;next<work.size();++next) {
                        const auto& [blob,routes,arriving]=work[next];
                        const uint8_t* weights=blob.data;
                        if(arriving) {
                            weights=gpu.arrive(blob,staged_stride_);arrived=true;
                        } else if(blob.gpu<0) {
                            if(staged==kStagedExperts) break;
                            weights=gpu.stage(blob,staged++,staged_stride_);
                        }
                        m.ptr[m.count]=(unsigned long long)weights;
                        for(size_t i:routes) {
                            m.dst[entries]=(int32_t)rows.size();m.tok[entries++]=(int32_t)(r.routes[i].row/r.picks);rows.push_back(i);
                        }
                        m.start[++m.count]=entries;
                    }
                    cu(cudaMemcpyAsync(gpu.meta,&m,sizeof(m),cudaMemcpyHostToDevice,gpu.stream));
                    kernels::native_expert_grouped(layouts_[r.layer],gpu.meta->ptr,gpu.meta->start,&gpu.meta->count,
                        gpu.meta->dst,gpu.meta->tok,launch_rows,launch_rows,gpu.act,gpu.scratch,gpu.out,gpu.stream,m.count);
                }
                cu(cudaGetLastError());
                cu(cudaMemcpyAsync(gpu.host,gpu.out,rows.size()*r.width*4,cudaMemcpyDeviceToHost,gpu.stream));
            }
            if(arrived) {
                cu(cudaSetDevice(swap_card));
                if(!gpus_.at(swap_card)->trade(store_,{core::ExpertSet::Main,r.layer,swap->in},{core::ExpertSet::Main,r.layer,swap->out},err))
                    throw std::runtime_error(err);
                ++trades_;
            }
            result.submit_us=us(submit);const auto waiting=Clock::now();drain();result.drain_us=us(waiting);
            if(cancel.load()) {err="expert worker: cancelled";return false;}
            for(const auto& [d,rows]:mapping) for(size_t i=0;i<rows.size();++i)
                std::memcpy(result.values.data()+rows[i]*r.width,gpus_.at(d)->host+i*r.width,r.width*4);
            result.total_us=us(begin);
            ++waits.batches;out=std::move(result);return true;
        } catch(const std::exception& e) {
            err=std::string("expert worker: ")+e.what();
            try {drain();} catch(const std::exception& cleanup) {err+="; drain: ";err+=cleanup.what();}
            return false;
        }
    }
private:
    void price_shares() {
        cpu_share_.resize(spec_.layers.size());
        if(!pool_) return;
        std::vector<double> links;
        for(const auto& [d,gpu]:gpus_) links.push_back(core::device_rates(d).link_bytes);
        const double link=links.empty() ? 0 : *std::min_element(links.begin(),links.end());
        const auto rates=prefill::cpu_bus_rates(pool_->workers()+1,link);   // finishing a batch, the driver works beside the pool
        for(size_t l=0;l<cpu_share_.size();++l) for(int n=0;n<=spec_.picks;++n)
            cpu_share_[l][(size_t)n]=(uint8_t)(link>0 ? prefill::cpu_take(rates,(double)spec_.layers[l].bytes,n,std::vector<int>((size_t)n,1)) : n);
    }
    /// Which routes the cards compute: those to their own experts and to one arriving, and of each token's routes to RAM
    /// experts as many as `cpu_share_` leaves them. Between the same homes a token's split reads its own routes alone.
    std::vector<uint8_t> card_routes(const core::ExpertComputeRequest& r,const std::map<uint32_t,core::ExpertResidentBlob>& blobs,
                                     const std::optional<ExpertSwap>& swap) const {
        std::vector<uint8_t> on_card(r.routes.size());
        std::array<int,kExpertComputeTokens> ram{};
        for(const auto& route:r.routes) ram[route.row/r.picks]+=blobs.at(route.expert).gpu<0;
        for(uint32_t t=0;t<r.tokens;++t) ram[t]-=cpu_share_[r.layer][(size_t)ram[t]];
        for(size_t i=0;i<r.routes.size();++i) if(swap && r.routes[i].expert==swap->in) {on_card[i]=1;--ram[r.routes[i].row/r.picks];}
        for(size_t i=0;i<r.routes.size();++i) if(!on_card[i]) on_card[i]=blobs.at(r.routes[i].expert).gpu>=0 || ram[r.routes[i].row/r.picks]-->0;
        return on_card;
    }
    ExpertPrefillWorker prefill_;
    std::array<WaitTotals,2> waits_{};
    NativeWorkerSpec spec_;
    ExpertStore& store_;
    std::optional<ExpertSwaps> swaps_;
    uint64_t trades_=0,settle_us_=0;
    std::vector<kernels::cpu::NativeFmt> formats_;
    std::vector<kernels::NativeExpertLayout> layouts_;
    std::unique_ptr<kernels::cpu::ExpertPool> pool_;
    std::map<int,std::unique_ptr<Gpu>> gpus_;
    size_t staged_stride_=0;
    /// [layer][n]: of a token's `n` RAM experts, how many the CPU computes while the cards take the rest.
    std::vector<std::array<uint8_t,kExpertComputePicks+1>> cpu_share_;
};
}
std::unique_ptr<ExpertWorkerExecutor> make_native_expert_worker(NativeWorkerSpec spec,
                                                               ExpertStore& store, bool swap_homes, std::string& err) {
    try {
        auto worker = std::make_unique<Worker>(std::move(spec), store, swap_homes);
        worker->init();
        return worker;
    } catch (const std::exception& e) {
        err = std::string("expert worker: ") + e.what();
        return nullptr;
    }
}
}  // namespace basalt::core
