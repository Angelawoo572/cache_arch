// Validation-only reuse approximation. No contention with other MAC users.
// Replay keys compress the full live tag to 32 bits and flush between blocks.
#include "brain_c.hh"
using namespace brain_c;
extern "C" void cache(I n,const I *at,const I *tag,const Byte *slot,const Byte *time,
                      I ttl,I latency,I *from) {
    struct Ticket {I tag,valid,until,origin;};
    std::array<Ticket,Slots> state{};
    for(I i=0;i<n;++i){
        auto &t=state[slot[i]];
        from[i]=i;
        if(ttl && t.until && tag[i]==t.tag && at[i]<=t.until)
            from[i]=at[i]>=t.valid?t.origin:UINT32_MAX;
        else{
            I duration=time[i]==0?ttl:(time[i]==1?ttl/4:ttl/2);
            t={tag[i],at[i]+latency,at[i]+latency+duration,i};
        }
    }
}
extern "C" int deploy(const char *path,I n,const Input *x,int *out) {
    C net;
    net.load(path);
    for(I i=0;i<n;++i){
        auto z=net.score(x[i]);
        for(auto v:{int(z.a),int(z.b),int(z.timing),int(z.ttl),z.scoreA,z.scoreB,z.scoreJoint})
            *out++=v;
    }
    return 1;
}

// Isolated C throughput diagnostic. Unlike the no-contention reuse proxy,
// simultaneous misses may each reserve work, stalls consume the eight-entry
// queue, and tag lifetime starts at issue. Other clients are measured in gem5.
#include <deque>
extern "C" void pressure(I n,const I *at,const I *tag,const Byte *slot,const Byte *time,
                         I ttl,I ii,I latency,I *from,I *delay) {
    struct Ticket {I tag,done,until,origin;};
    std::array<Ticket,Slots> state{};
    std::deque<Ticket> issued;
    I free=0;
    for(I i=0;i<n;++i) {
        I now=at[i]+2;
        while(!issued.empty() && issued.front().done<=now){
            auto &t=issued.front();
            state[slot[t.origin]]=t;
            issued.pop_front();
        }
        auto &t=state[slot[i]];
        if(t.until>=at[i] && t.done<at[i] && tag[i]==t.tag){
            from[i]=t.origin;delay[i]=2;
            continue;
        }
        if(issued.size()>=8){from[i]=UINT32_MAX;delay[i]=0;continue;}
        I start=std::max(free,now);
        free=start+ii;
        I life=time[i]==0?ttl:(time[i]==1?ttl/4:ttl/2);
        issued.push_back({tag[i],start+latency,at[i]+life,i});
        from[i]=i;
        delay[i]=start+latency-at[i];
    }
}
