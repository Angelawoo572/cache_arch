#pragma once

#include "trigger_common.hh"
#include <array>
#include <algorithm>
#include <cmath>
#include <deque>

namespace discover {
using namespace study;
using Score=int32_t;
using Q=int8_t;
constexpr int MaxHistory=32;
constexpr int TagSets=4,Ways=4;
constexpr unsigned Features=8,Dim=4;
using Vector=std::array<Q,Features>;
struct Edge {
    I ordinal;
    int16_t displacement,stride;
    U producer,consumer;
    I age;
    Byte confidence,support,alternatives,pad;
};
static_assert(sizeof(Edge)==32);
inline bool pointer(const Load &x) {
    return x.bytes==8 && x.value>=4096 && x.value<(U(1)<<47);
}
inline int capped(int n) {return std::min(n,255);}
inline int diff(U a,U b) {
    return a>=b?int(std::min<U>(32767,a-b)):-int(std::min<U>(32767,b-a));
}
struct Stamp {
    I ordinal=0,at=0;
    U pc=0,value=0,va=0;
    Byte context=0;
    Vector key{};
};
struct Event {
    U producer,consumer,root;
    I ready;
    int offset;
    Byte context,alternatives,width;
};
struct Record {
    U pc=0,address=0,cons=0,lastRoot=0;
    I stamp=0;
    int step=0,strength=0,offset=0,support=0,links=0,votes=0;
    Byte alt=0;
    int16_t mat[4][4]{};
    int width=0,extra=0;
    void learn(const Event &e,int beta);
    int choose(int ctx,int beta) const;
    int advance(U addr){
        int d=diff(addr,address);
        if(address && d && std::abs(d)<32767){
            if(!strength || d==step){
                step=d;
                strength=std::min(strength+1,15);
            } else --strength;
        }
        address=addr;
        // Two phase bits derived entirely at producer commit.
        return (d==step?1:0) | ((addr>>5)&2u);
    }
};
struct Table {
    std::array<Record,TagSets*Ways> rows{};
    std::array<I,TagSets*Ways> recent{};
    Record *get(U pc,I i,bool insert){
        int first=((pc^(pc>>5)^(pc>>11))&(TagSets-1))*Ways;
        int j=first;
        for(int k=first;k<first+Ways;++k){
            if(rows[k].pc==pc){
                if(insert)recent[k]=i+1;
                return &rows[k];
            }
            if(recent[k]<recent[j]) j=k;
        }
        if(!insert) return nullptr;
        recent[j]=i+1;
        rows[j]=Record{};
        rows[j].pc=pc;
        return &rows[j];
    }
};
inline int sign(int c,int j) {
    return (__builtin_parity(unsigned(c&j))?-1:1);
}
inline void Record::learn(const Event &e,int beta){
    // Space-saving majority vote over competing consumers. Refuse to
    // corroborate an edge by looking at a stationary root twice.
    if(cons!=e.consumer){
        if(links>1){--links;return;}
        cons=e.consumer;
        support=links=votes=0;
        lastRoot=0;
        for(auto &r:mat) std::fill_n(r,4,0);
        extra=0;
    }
    if(lastRoot==e.root) return;
    lastRoot=e.root;
    links=std::min(links+1,15);
    alt=e.alternatives;
    support=capped(support+1);
    stamp=e.ready;
    if(!votes || e.offset==offset){
        offset=e.offset;votes=std::min(7,votes+1);
    } else --votes;
    if(!beta) return;
    width=e.width;
    int label=e.offset==0?0:e.offset==width?1:e.offset==-width?2:3;
    if(label==3) extra=e.offset;
    for(int k=0;k<4;++k){
        int y=0;
        for(int j=0;j<4;++j)y+=mat[k][j]*sign(e.context,j);
        int err=(k==label?4096:0)-y;
        int delta=(err*beta)/16;
        for(int j=0;j<4;++j) mat[k][j]=std::clamp(int(mat[k][j])+delta*sign(e.context,j),-32767,32767);
    }
}
inline int Record::choose(int ctx,int beta) const {
    if(!beta) return offset;
    int choice=0,top=0;
    for(int k=0;k<4;++k){
        int y=0;
        for(int j=0;j<4;++j)y+=mat[k][j]*sign(ctx,j);
        if(y>top){choice=k;top=y;}
    }
    if(!top)return offset;
    int out[4]={0,width,-width,extra};
    return out[choice];
}
using Ring=std::array<Stamp,MaxHistory>;
struct Engine {
    Table table;
    Ring ring{};
    std::deque<Event> pending;
    int used=0,head=0;
    U proposals=0,observations=0,discard=0;
    std::vector<Edge> edges;
    void publish(I at,I idx,int beta) {
        while(!pending.empty()&&pending.front().ready<at) {
            auto e=pending.front();pending.pop_front();
            auto *row=table.get(e.producer,idx,false);
            if(row) row->learn(e,beta);
        }
    }
    void push(const Load &x,I idx,I at,int beta,int required,const Vector &key,Byte wait=0) {
        if(!pointer(x))return;
        auto &r=*table.get(x.pc,idx,true);
        int ctx=r.advance(x.va);
        if(r.support>=required && r.strength && r.step && r.stamp<at) {
            edges.push_back({idx,int16_t(r.choose(ctx,beta)),int16_t(r.step),x.pc,r.cons,at-r.stamp,
            Byte(std::min(255,r.links*12+r.strength*5)),Byte(r.support),r.alt,wait});
        }
        head=(head+MaxHistory-1)%MaxHistory;
        ring[head]={idx,at,x.pc,x.value,x.va,Byte(ctx),key};
        used=std::min(used+1,MaxHistory);
    }
    const Stamp &slot(int j)const {return ring[(head+j)%MaxHistory];}
    unsigned valid(const Load &x,I at,int history,int &n) const {
        unsigned mask=0;n=0;
        for(int j=0;j<std::min(history,used);++j){
            auto &s=slot(j);
            if(at-s.at>1024) break;
            ++n;
            if(s.pc!=x.pc && (x.va-s.value+63)<=126)
                mask|=1u<<j;
        }
        return mask;
    }
    void queue(const Load &x,I ready,unsigned mask,int j) {
        if(pending.size()>=8) {++discard;return;}
        auto &p=slot(j);
        pending.push_back({p.pc,x.pc,p.va,ready,diff(x.va,p.value),p.context,
                           Byte(__builtin_popcount(mask)),Byte(x.bytes)});
    }
};
} // namespace discover
