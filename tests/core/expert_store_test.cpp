#include "basalt/core/expert_store.hpp"
#include "loader_test_fixture.hpp"
#include <cstring>
#include <filesystem>
#include <fstream>

using namespace basalt::core;
using namespace loader_test;
// A pool larger than one registration: the expert that lies across two reaches a card whole when it is copied in two parts.
void split_expert() {
    constexpr uint64_t bytes=(400ull<<20)+2048, around=1ull<<20;
    std::vector<uint8_t> payload(2*around);
    for(size_t i=0;i<payload.size();++i) payload[i]=(uint8_t)(i*31+i/4096);
    const auto path=(std::filesystem::current_path()/"expert_split_test.bin").string();
    {
        std::ofstream file(path,std::ios::binary);
        file.seekp((1ll<<30)-(int64_t)around);
        file.write((const char*)payload.data(),(std::streamsize)payload.size());
    }
    std::filesystem::resize_file(path,3*bytes);
    ExpertCatalog catalog;
    ExpertPlacement placement;
    for(uint32_t i=0;i<3;++i) {
        catalog.experts.push_back({{ExpertSet::Main,0,i},bytes,i*bytes});
        placement.owners.push_back({{ExpertSet::Main,0,i},{0,-1}});
    }
    ExpertLoadPlan plan;
    std::string err;
    check(expert_load_plan(3*bytes,catalog,{{0,{2ull<<30,0},{}}},placement,0,plan,err),"split load plan");
    std::atomic<bool> cancel{false};
    ExpertLoadReport report;
    ExpertStore store(path,plan);
    check(store.load(cancel,report,err),err.c_str());
    check(!store.expert(catalog.experts[0].key).split && !store.expert(catalog.experts[1].key).split,"an expert inside one registration has no split");
    const auto blob=store.expert(catalog.experts[2].key);
    check(blob.split==(1ull<<30)-2*bytes && (uintptr_t)(blob.data+blob.split)%(2ull<<20)==0,"a registration starts on a huge page");
    void* card=nullptr;
    check(cudaMalloc(&card,payload.size())==cudaSuccess,"card memory");
    if(card && blob.split) {
        const auto* cut=blob.data+blob.split;
        check(cudaMemcpy(card,cut-around,around,cudaMemcpyHostToDevice)==cudaSuccess &&
              cudaMemcpy((uint8_t*)card+around,cut,around,cudaMemcpyHostToDevice)==cudaSuccess,"both parts copy to a card");
        std::vector<uint8_t> actual(payload.size());
        check(cudaMemcpy(actual.data(),card,actual.size(),cudaMemcpyDeviceToHost)==cudaSuccess && actual==payload,"the split expert arrives whole");
    }
    cudaFree(card);
    store.unload();
    std::filesystem::remove(path);
}

// A RAM expert and a card expert trade places: each is whole in its new home, and unequal ones stay where they are.
void exchange(const TestFile& file) {
    constexpr uint64_t bytes=(4ull<<20)+77;
    const auto key=[](uint32_t e) {return ExpertKey{ExpertSet::Main,1,e};};
    ExpertCatalog catalog{{{key(0),bytes,4099},{key(1),bytes,6ull<<20},{key(2),bytes-1,12ull<<20}}};
    ExpertPlacement placement;
    placement.owners={{key(0),{0,-1}},{key(1),{0,0}},{key(2),{0,0}}};
    ExpertLoadPlan plan;
    std::string err;
    check(expert_load_plan(file.bytes.size(),catalog,{{0,{1ull<<30,0},{{0,{1ull<<30,0}}}}},placement,0,plan,err),"exchange load plan");
    ExpertStore store(file.path,plan);
    std::atomic<bool> cancel{false};
    ExpertLoadReport report;
    void* arrived=nullptr;
    check(store.load(cancel,report,err) && cudaMalloc(&arrived,bytes)==cudaSuccess,err.c_str());
    const auto ram=store.expert(key(0)),card=store.expert(key(1));
    check(!store.exchange(key(1),key(0),(const uint8_t*)arrived,nullptr,err) && !store.exchange(key(0),key(2),(const uint8_t*)arrived,nullptr,err) &&
          store.expert(key(0)).data==ram.data,"only a RAM expert and a card expert of one size trade");
    check(cudaMemcpy(arrived,ram.data,bytes,cudaMemcpyHostToDevice)==cudaSuccess &&
          store.exchange(key(0),key(1),(const uint8_t*)arrived,nullptr,err) && cudaStreamSynchronize(nullptr)==cudaSuccess,err.c_str());
    check(store.expert(key(0)).data==card.data && store.expert(key(0)).gpu==0 && store.expert(key(1)).data==ram.data && store.expert(key(1)).gpu<0,"the homes trade");
    std::vector<uint8_t> back(bytes);
    check(cudaMemcpy(back.data(),card.data,bytes,cudaMemcpyDeviceToHost)==cudaSuccess && !std::memcmp(back.data(),file.bytes.data()+4099,bytes),"the RAM expert is whole on the card");
    check(!std::memcmp(ram.data,file.bytes.data()+(6ull<<20),bytes),"the card expert is whole in RAM");
    cudaFree(arrived);
}

int main() {
    if(!has_device()) return 77;
    split_expert();
    TestFile file(24ull<<20);
    exchange(file);
    ExpertCatalog catalog{{{{ExpertSet::Main,3,0},(8ull<<20)+17,4099},
                           {{ExpertSet::Main,3,1},65536,9ull<<20},
                           {{ExpertSet::Main,4,0},(8ull<<20)+13,10ull<<20},
                           {{ExpertSet::Main,4,1},999,19ull<<20},
                           {{ExpertSet::Draft,5,0},999,20ull<<20}}};
    std::vector<ExpertHostBudget> hosts{{0,{1ull<<30,0},{{0,{1ull<<30,0}}}},{1,{1ull<<30,0},{}}};
    ExpertPlacement placement;
    placement.owners={{{ExpertSet::Main,3,0},{0,-1}},{{ExpertSet::Main,3,1},{0,0}},
                      {{ExpertSet::Main,4,0},{0,0}},{{ExpertSet::Main,4,1},{1,-1}}};
    ExpertLoadPlan plan;
    std::string err;
    check(expert_load_plan(file.bytes.size(),catalog,hosts,placement,0,plan,err),"store load plan");
    std::atomic<bool> cancel{false};
    ExpertLoadReport report;
    ExpertStore store(file.path,plan);
    check(!store.ready() && !store.expert(catalog.experts[0].key).data,"no pointer before commit");
    for(int repeat=0;repeat<2;++repeat) {
        check(store.load(cancel,report,err),err.c_str());
        check(store.ready() && report.status==ExpertLoadStatus::Loaded && report.verified_samples==7,"all assigned blobs verified before commit");
        uint64_t total=0;
        for(const auto& entry:plan.entries) {
            total+=entry.bytes;
            const auto* pointer=store.expert(entry.key).data;
            check(pointer!=nullptr,"owned expert published");
            if(!pointer) continue;
            std::vector<uint8_t> actual(entry.bytes);
            if(plan.pools[entry.pool].gpu<0) {
                cudaPointerAttributes attributes{};
                check(cudaPointerGetAttributes(&attributes,pointer)==cudaSuccess && attributes.type==cudaMemoryTypeHost,"RAM is page locked");
                check(((uintptr_t)pointer-entry.offset)%(2ull<<20)==0,"a RAM pool starts on a 2 MiB page");
                std::memcpy(actual.data(),pointer,actual.size());
            } else check(cudaMemcpy(actual.data(),pointer,actual.size(),cudaMemcpyDeviceToHost)==cudaSuccess,"full GPU readback");
            check(!std::memcmp(actual.data(),file.bytes.data()+entry.file_offset,actual.size()),"full assigned payload equals source");
        }
        check(report.source_bytes==total,"only assigned source bytes counted");
        check(!store.expert(catalog.experts[3].key).data && !store.expert(catalog.experts[4].key).data,"unowned and draft never published");
        store.unload(); store.unload();
        check(!store.ready() && !store.expert(catalog.experts[0].key).data,"unload retracts all pointers and is idempotent");
    }
    cancel.store(true);
    check(!store.load(cancel,report,err) && report.status==ExpertLoadStatus::Cancelled && !store.ready(),"pre-cancelled store stays empty");
    cancel.store(false);
    auto impossible=plan;
    for(auto& pool:impossible.pools) if(pool.gpu>=0) pool.reserved=UINT64_MAX;
    ExpertStore refused(file.path,impossible);
    check(!refused.load(cancel,report,err) && report.status==ExpertLoadStatus::Refused && !refused.ready(),"live admission refuses before weights publish");
    ExpertStore missing(file.path+".missing",plan);
    check(!missing.load(cancel,report,err) && !missing.ready(),"missing source stays empty");
    auto bad_read=plan;
    bad_read.entries.back().file_offset=file.bytes.size()+4096;
    ExpertStore rollback(file.path,bad_read);
    check(!rollback.load(cancel,report,err) && report.status==ExpertLoadStatus::Failed && !rollback.ready() &&
          !rollback.expert(plan.entries.front().key).data,"read failure rolls back every allocated pool");
    check(store.load(cancel,report,err),"fresh load succeeds after refusal and rollback");
    store.unload();
    std::printf("expert store: %d failures\n",fails);
    return fails?1:0;
}
