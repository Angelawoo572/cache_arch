#pragma once
#include "discover_online.hh"
namespace discover {
inline int bits(U x){return x==0?0:64-__builtin_clzll(x);}
inline Vector encode(const Load &x,bool source,U period) {
    // Context vectors contain no identities, answer deltas or future times.
    U token=source?x.value:x.va;
    return {32,Q(x.bytes==4?32:0),Q(x.bytes==8?32:0),Q((token&63)>>1),
            Q((token&7)==0?32:0),Q(bits(token)/2),Q(std::min(32,2*bits(x.service/period))),
            Q(x.gap()?32:0)};
}
struct Frame {
    U tick;
    unsigned mask,exact;
    Byte count,gap,pad[6];
    Vector q,keys[MaxHistory/2];
};
inline unsigned closest(const Engine &state,const Load &x,unsigned mask){
    unsigned result=0;int best=64;
    while(mask){
        int i=__builtin_ctz(mask);
        auto &s=state.slot(i);
        int n=std::abs(diff(x.va,s.value));
        if(n<best){result=0;best=n;}
        if(n==best)result|=1u<<i;
        mask&=mask-1;
    }
    return result;
}
static_assert(sizeof(Frame)==160);
}
