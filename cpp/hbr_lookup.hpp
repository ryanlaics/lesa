#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
namespace lesa {
struct Entry { double slope, intercept; int32_t child; uint32_t lo, hi, pad; };
static_assert(sizeof(Entry)==32);
struct Tree { std::vector<Entry> entries; std::vector<uint32_t> shifts; };
struct Counts { uint64_t comparisons=0, levels=0; };
template<bool Count> size_t binary(const std::vector<uint64_t>& a, size_t lo,size_t hi,uint64_t q,Counts& c) {
    auto it=std::lower_bound(a.begin()+lo,a.begin()+hi,q,[&](uint64_t x,uint64_t y){
        if constexpr(Count) ++c.comparisons;
        return x<y;
    }); return size_t(it-a.begin());
}
template<bool Count> bool less(const std::vector<uint64_t>& a,size_t i,uint64_t q,Counts& c) {
    if constexpr(Count) ++c.comparisons;
    return a[i]<q;
}
template<bool Count> size_t lookup(const Tree& t,const std::vector<uint64_t>& a,uint64_t q,Counts& c) {
    if(q>UINT32_MAX) return a.size();
    size_t node=0;const Entry* e;
    while(true) {
        if constexpr(Count) ++c.levels;
        e=&t.entries[node*1024+((q>>t.shifts[node])&1023)];
        if(e->child<0) break;
        node=size_t(e->child);
    }
    size_t lo=e->lo,hi=e->hi;
    if(lo==hi) return lo;
    double pred=std::clamp(e->slope*double(q)+e->intercept,0.0,1.0);
    int64_t raw=(int64_t)std::nearbyint(pred*(a.size()+1.0)-1.0);
    size_t p=(size_t)std::clamp<int64_t>(raw,(int64_t)lo,(int64_t)hi-1);
    if(less<Count>(a,p,q,c)) {
        size_t l=p+1,step=1;
        while(step<hi-p && less<Count>(a,p+step,q,c)) {
            l=p+step+1;step*=2;
        }
        size_t h=step<hi-p ? p+step+1 : hi;
        return binary<Count>(a,l,h,q,c);
    } else {
        size_t h=p+1,step=1;
        while(step<=p-lo && !less<Count>(a,p-step,q,c)) {
            h=p-step+1;step*=2;
        }
        size_t l=step<=p-lo ? p-step+1 : lo;
        return binary<Count>(a,l,h,q,c);
    }
}
}
