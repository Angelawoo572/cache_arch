// Deterministic integer address ranker. These functions never read an outcome.
// Times are absolute cycles at the query port (the common lookup is separate).
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>

// Every queried commit consumes parallel array time even if the indicator will
// reject it. For sequential runs the caller passes only accepted commits.
extern "C" void admit(uint32_t n,const uint32_t *clock,uint32_t ii,uint8_t *open) {
    uint64_t free=0;
    for(uint32_t i=0;i<n;++i) {
        open[i]=clock[i]>=free;
        if(open[i]) free=uint64_t(clock[i])+ii;
    }
}

// Output a ranked set. The reference controller has one commit slot. A short
// FIFO picks the first address absent from the last R issued commit proposals.
extern "C" void distinct(uint32_t n,const uint64_t *line,const int8_t *options,
                         uint32_t k,uint32_t depth,const uint8_t *ready,int8_t *out) {
    std::array<uint64_t,64> recent{};
    assert(depth<=recent.size());
    unsigned pos=0,count=0;
    for(uint32_t i=0;i<n;++i) {
        out[i]=0;
        if(!ready[i]) continue;
        for(unsigned j=0;j<k;++j) {
            int8_t d=options[i*k+j];
            uint64_t addr=line[i]+d;
            if(!d || addr<64 || addr>=(uint64_t(1)<<41)) continue;
            if(std::find(recent.begin(),recent.begin()+count,addr)!=recent.begin()+count) continue;
            out[i]=d;
            if(depth) {
                recent[pos]=addr;
                pos=(pos+1)%depth;
                count=std::min(depth,count+1);
            }
            break;
        }
    }
}

extern "C" void predict(uint32_t n,int inputs,int h,int outputs,const int8_t *x,
                        const int8_t *w0,const int32_t *b0,double scale,
                        const int8_t *w1,const int32_t *b1,int32_t *z) {
    assert(h<=64 && inputs<=128 && outputs<=128);
    for(uint32_t i=0;i<n;++i) {
        int a[64];
        std::copy_n(b0,h,a);
        for(int t=0;t<inputs;++t)
            for(int j=0;j<h;++j) a[j]+=int(x[i*inputs+t])*w0[t*h+j];
        std::copy_n(b1,outputs,z);
        for(int j=0;j<h;++j) {
            int y=std::clamp(int(std::nearbyint(a[j]*32.0/scale)),0,128);
            for(int k=0;k<outputs;++k) z[k]+=y*w1[j*outputs+k];
        }
        z+=outputs;
    }
}
