#include <faiss/IndexACORN.h>
#include <faiss/index_io.h>
#include <faiss/utils/distances.h>
#include <faiss/impl/IDSelector.h>
#include <omp.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <memory>
#include <queue>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
thread_local std::string last_error;
double ms(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b-a).count();
}
struct Handle {
    std::vector<int> metadata;
    std::unique_ptr<faiss::IndexACORN> index;
    std::vector<float> coordinates;
    std::vector<char> mask;
    std::vector<int64_t> passing;
    const float* vectors = nullptr;
    int64_t n = 0;
    int d = 0;
};
struct MaskSelector : faiss::IDSelector {
    const std::vector<char>& mask;
    explicit MaskSelector(const std::vector<char>& m) : mask(m) {}
    bool is_member(faiss::idx_t id) const override {
        return id>=0 && static_cast<size_t>(id)<mask.size() && mask[id];
    }
};
void init_handle(Handle& h, const float* xy) {
    h.n = h.index->ntotal;
    h.d = h.index->d;
    h.coordinates.assign(xy,xy+2*h.n);
    h.mask.resize(h.n);
    h.passing.reserve(h.n);
    auto* flat = dynamic_cast<faiss::IndexFlat*>(h.index->storage);
    if (!flat) throw std::runtime_error("Expected ACORNFlat storage");
    h.vectors = flat->get_xb();
    h.metadata.resize(h.n,0);
    h.index->acorn.metadata = h.metadata.data();
}
}
extern "C" {
const char* acorn_error() { return last_error.c_str(); }
void* acorn_build(int64_t n, int d, const float* x, const float* xy,
                  int m, int gamma, int mbeta, int efc, int seed, int threads) {
    try {
        auto h = std::make_unique<Handle>();
        h->metadata.resize(n,0);
        h->index = std::make_unique<faiss::IndexACORNFlat>(d,m,gamma,h->metadata,mbeta,faiss::METRIC_INNER_PRODUCT);
        h->index->acorn.rng = faiss::RandomGenerator(seed);
        h->index->acorn.efConstruction = efc;
        omp_set_num_threads(threads);
        h->index->add(n,x);
        omp_set_num_threads(1);
        init_handle(*h,xy);
        return h.release();
    } catch (const std::exception& e) { omp_set_num_threads(1); last_error=e.what(); return nullptr; }
}
void* acorn_load(const char* filename, const float* xy) {
    try {
        auto h=std::make_unique<Handle>();
        std::unique_ptr<faiss::Index> base(faiss::read_index(filename));
        auto* acorn=dynamic_cast<faiss::IndexACORN*>(base.get());
        if (!acorn) throw std::runtime_error("Serialized index is not ACORN");
        base.release();h->index.reset(acorn);
        init_handle(*h,xy);omp_set_num_threads(1);
        return h.release();
    } catch (const std::exception& e) {last_error=e.what();return nullptr;}
}
int acorn_save(void* ptr, const char* filename) {
    try {faiss::write_index(static_cast<Handle*>(ptr)->index.get(),filename);return 0;}
    catch(const std::exception& e){last_error=e.what();return -1;}
}
void acorn_free(void* ptr) {delete static_cast<Handle*>(ptr);}
int acorn_query(void* ptr, const float* query, const float* rect, int k, int ef,
                double fallback_fraction, int force_exact, int64_t* ids, float* scores, double* stats) {
    try {
        auto& h=*static_cast<Handle*>(ptr);
        const auto t0=Clock::now();
        h.passing.clear();
        for(int64_t i=0;i<h.n;++i) {
            const float x=h.coordinates[2*i], y=h.coordinates[2*i+1];
            const bool pass=x>=rect[0] && y>=rect[1] && x<=rect[2] && y<=rect[3];
            h.mask[i]=pass;
            if(pass)h.passing.push_back(i);
        }
        const auto t1=Clock::now();
        const bool exact=force_exact || h.passing.size()<=static_cast<size_t>(k) ||
            (fallback_fraction>0 && h.passing.size()<=fallback_fraction*h.n);
        std::fill(ids,ids+k,-1);std::fill(scores,scores+k,-INFINITY);
        if(exact) {
            // Min-heap over similarity; row ID resolves exactly equal scores.
            using Item=std::pair<float,int64_t>;
            std::priority_queue<Item,std::vector<Item>,std::greater<Item>> heap;
            for(auto i:h.passing) {
                Item item{faiss::fvec_inner_product(query,h.vectors+i*h.d,h.d),i};
                if(heap.size()<static_cast<size_t>(k))heap.push(item);
                else if(item>heap.top()){heap.pop();heap.push(item);}
            }
            int j=static_cast<int>(heap.size());
            while(!heap.empty()){--j;ids[j]=heap.top().second;scores[j]=heap.top().first;heap.pop();}
        } else {
            h.index->acorn.efSearch=ef;
            // The bitmap guides traversal; the public result selector also
            // enforces eligibility for the initial graph entry point.
            MaskSelector selector(h.mask);
            faiss::SearchParametersACORN params;
            params.efSearch=ef;
            params.sel=&selector;
            h.index->search(1,query,k,scores,ids,h.mask.data(),&params);
        }
        const auto t2=Clock::now();
        int count=0;
        for(int j=0;j<k;++j)if(ids[j]>=0){
            if(ids[j]>=h.n || !h.mask[ids[j]])throw std::runtime_error("ACORN returned an ineligible ID");
            ++count;
        }
        stats[0]=ms(t0,t1);stats[1]=ms(t1,t2);stats[2]=h.passing.size();stats[3]=exact?1:0;
        return count;
    } catch(const std::exception& e){last_error=e.what();return -1;}
}
}
extern "C" int acorn_query_bitmap(void* ptr, const float* query, const char* mask,
                                  int k, int ef, int64_t* ids, float* scores) {
    try {
        auto& h=*static_cast<Handle*>(ptr);
        std::copy(mask,mask+h.n,h.mask.begin());
        h.index->acorn.efSearch=ef;
        MaskSelector selector(h.mask);
        faiss::SearchParametersACORN params;
        params.efSearch=ef;params.sel=&selector;
        h.index->search(1,query,k,scores,ids,h.mask.data(),&params);
        int count=0;
        for(int j=0;j<k;++j)if(ids[j]>=0){
            if(ids[j]>=h.n || !h.mask[ids[j]])throw std::runtime_error("Ineligible ACORN ID");
            ++count;
        }
        return count;
    } catch(const std::exception& e){last_error=e.what();return -1;}
}
