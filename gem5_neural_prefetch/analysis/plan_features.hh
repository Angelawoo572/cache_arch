#pragma once
#include "distance_state.hh"
#include "plan_types.hh"
#include <queue>
namespace plan {
using namespace rebook;
using Frame=std::array<int16_t,42>;
inline X local(const Frame &f,const dist::Shape &z,const int8_t *input,int d) {
    X x{};
    x[0]=127;
    for(int j=0;j<5;++j)x[3+j]=feat(f[20+j],j<2?8:16);
    x[8]=feat(f[11],12);x[9]=feat(f[13],12);x[10]=feat(f[10],12);x[11]=feat(f[14],12);
    x[12]=input[z.bins];x[13]=*std::max_element(input,input+z.bins);
    x[14]=feat(f[7],15);x[15]=feat(f[4]);x[16]=feat(f[9]);x[17]=logfeat(d);
    x[18]=feat(f[3],16);
    x[23]=feat(f[11]-f[13],12);
    return x;
}
inline X remote(const Opportunity &q,I k,bool response){
    X x=q.x;
    x[1]=response?0:127;x[2]=response?127:0;
    x[17]=logfeat(distances.at(k));
    x[23]=feat(int(x[8])+int(x[17])-int(x[23])-(response?0:int(x[9])));
    return x;
}
// Pending tags only become visible after acceptance. Never read a target,
// a future use, or a credit when assembling an action.
struct Live {
    struct Tag {U pc=0,line=0;I until=0;};
    std::array<Tag,8> tags{};
    void add(U pc,U line,I until){
        auto &t=*std::min_element(tags.begin(),tags.end(),[](auto &a,auto &b){return a.until<b.until;});
        t={pc,line,until};
    }
    void observe(X &x,const Calendar &cal,I at,U pc,U line)const{
        unsigned n=0;
        x[19]=x[20]=0;
        for(auto &t:tags)if(t.until>at){
            n++; if(t.line==line)x[19]=127;if(t.pc==pc)x[20]=127;
        }
        auto p=cal.head;
        while(p<cal.bound && cal.pending[p%cal.z.queue]<=at)++p;
        x[21]=feat(cal.bound-p,cal.z.queue);x[22]=feat(n,tags.size());
    }
};
struct Future {
    std::unordered_map<U,std::vector<I>> times;
    explicit Future(std::string path){
        for(auto &z:read<std::array<U,2>>(path+"gap_times.bin"))times[z[0]].push_back(z[1]);
        for(auto &kv:times)std::sort(kv.second.begin(),kv.second.end());
    }
    bool risk(U pc,I t,I horizon)const{
        auto it=times.find(pc);
        if(it==times.end())return false;
        auto &v=it->second;
        auto j=std::upper_bound(v.begin(),v.end(),t);
        return j!=v.end()&&*j-t<=horizon;
    }
};
} // namespace plan
