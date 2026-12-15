#pragma once
#include <cstring>
#include "discover_features.hh"
#include <sstream>

namespace discover {
struct Net {
    int h=0,d=0,cut=0;
    int q[Features][Dim]{},k[Features][Dim]{},pos[17][Dim]{};
    void load(const std::string &path) {
        if(path=="-")return;
        std::ifstream f(path);
        f>>h>>d>>cut;
        if(!f || d<1 || d>int(Dim) || h<1 || h>16)throw std::runtime_error("invalid attention shape");
        for(auto v:{q,k})for(unsigned j=0;j<Features;++j)for(int i=0;i<d;++i)f>>v[j][i];
        for(int j=0;j<=h;++j)for(int i=0;i<d;++i)f>>pos[j][i];
        if(!f)throw std::runtime_error("incomplete weights");
    }
    using Emb=std::array<int,Dim>;
    Emb project(const Vector &x,bool query) const{
        Emb z{};
        const auto *m=query?q:k;
        for(unsigned j=0;j<Features;++j)
            for(int u=0;u<d;++u) z[u]+=x[j]*m[j][u];
        for(int u=0;u<d;++u)z[u]=(z[u]+16)>>5;
        return z;
    }
    // Numerical equivalent of top-1 softmax attention with a learned null.
    // Values are slot indices. The neural path never averages pointer bits.
    std::pair<int,int> rank(const Engine &m,Vector query,int n) const{
        auto z=project(query,true);
        int none=0,best=-100000000,idx=-1;
        for(int u=0;u<d;++u)none+=z[u]*pos[h][u];
        for(int j=0;j<n;++j){
            const Vector &v=m.slot(j).key;
            int sc=0;
            for(int u=0;u<d;++u){
                int16_t kv=0;
                std::memcpy(&kv,v.data()+2*u,sizeof(kv));
                sc+=z[u]*(kv+pos[j][u]);
            }
            if(sc>best){best=sc;idx=j;}
        }
        return {idx,best-none};
    }
    Vector key(const Vector &x) const{
        Vector out{};
        auto z=project(x,false);
        for(int u=0;u<d;++u){
            int16_t v=z[u];
            std::memcpy(out.data()+2*u,&v,sizeof(v));
        }
        return out;
    }
};
struct Work {I when,count;};
static_assert(sizeof(Work)==8);
struct Clock {
    I free=0,capacity=32,peak=0;
    std::deque<I> pending;
    U busy=0,mac=0,wait=0,blocked=0;
    std::vector<Work> work;
    bool trace=false;
    // Optional shared-lane replay. The frozen indicator retains priority.
    const std::vector<I> *reserved=nullptr;
    size_t cursor=0;
    unsigned duration=0;
    bool reserve(I at){
        while(!pending.empty() && pending.front()<=at) pending.pop_front();
        if(pending.size()==8){++blocked;return false;}
        free=std::max(free,at);
        wait+=free-at;
        return true;
    }
    void dot(I n) {
        mac+=n;
        while(n){
            if(reserved) while(cursor<reserved->size() && reserved->at(cursor)+2<=free){
                free=std::max(free,reserved->at(cursor++)+2+duration);
            }
            I part=std::min(capacity,n);
            if(trace)work.push_back({free,part});
            ++free;++busy;
            n-=part;
        }
    }
    void close(){
        pending.push_back(free);
        peak=std::max(peak,I(pending.size()));
    }
};
struct Sim {
    Engine m;
    Clock clk;
    U queries=0,rejected=0,verified=0,skipped=0,late=0,accepted=0;
    int beta=0,support=2,history=16;
    Net net;
    void step(const Load &x,I idx,I at,U period){
        m.publish(at,idx,beta);
        int n;
        unsigned mask=m.valid(x,at,history,n);
        if(mask){
            ++queries;
            int j=__builtin_ctz(mask);
            I complete=at;
            if(net.h || beta){
                if(clk.reserve(at)){
                    if(net.h) {
                        auto [pick,val]=net.rank(m,encode(x,false,period),n);
                        clk.dot(Features*net.d);
                        clk.dot((n+1)*net.d);
                        j=val>=net.cut?pick:-1;
                    }
                    if(beta && j>=0 && (mask&(1u<<j))){
                        clk.dot(16);clk.dot(16);
                    }
                    clk.close();complete=clk.free;
                }else{j=-1;++skipped;}
            }
            if(j>=0 && (mask&(1u<<j))){
                m.queue(x,complete+4,mask,j);
                ++verified;
            }else ++rejected;
        }
        if(pointer(x)){
            if(!net.h && !beta){m.push(x,idx,at,0,support,{});return;}
            if(!clk.reserve(at)){++late;return;}
            ++accepted;
            Vector key{};
            if(net.h){
                key=net.key(encode(x,true,period));
                clk.dot(Features*net.d);
            }
            // Reading a learned address relation costs an additional four
            // four-input dot products. Source-side work does not move time
            // backward. New observations are never published into this read.
            auto *p=m.table.get(x.pc,idx,false);
            if(beta && p && p->support>=support)clk.dot(16);
            if(clk.free==at)++clk.free;
            clk.close();
            m.push(x,idx,at,beta,support,key,Byte(std::min(255u,clk.free-at)));
        }
    }
};
} // namespace discover
