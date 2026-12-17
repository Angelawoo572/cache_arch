// Timing and action readout for the issue paths. This header is shared by
// the unmodified M11 load logs, the replay checker and live gem5 callbacks.
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>

namespace brain_c {
using U = uint64_t;
using I = uint32_t;
using Byte = uint8_t;
using Input = std::array<int8_t,32>;
struct Edge {
    U consumer = 0;
    int stride = 0;
    unsigned support = 0;
    int shift = 0;
    unsigned distance = 0;
};
struct Output {
    bool a, b;
    Byte timing;
    I ttl;
    int scoreA, scoreB, scoreJoint;
};
constexpr unsigned Slots=32, Writes=8, Heads=6, MaxHidden=16;

inline unsigned slot(U pc){return (pc^(pc>>5)^(pc>>11))&(Slots-1);}
inline unsigned scale(unsigned v,unsigned m){return (32*std::min(v,m)+m/2)/m;}
inline unsigned lg(U v){return scale(31-__builtin_clz(1+unsigned(std::min<U>(4095,v))),12);}

class C {
    struct Entry {
        U pc=0,line=0;
        I at=0,lastGap=0,interval=0,service=0,exposure=0;
        unsigned count=0,run=0,gaps=0,late=0,stride=0,spp=0,local=0,linked=0;
        int step=0;
    };
    struct Write {U pc,line; I at,ready,service; unsigned flags; I exposure=0;};
    std::array<Entry,Slots> entries{};
    std::array<Write,Writes> pending{};
    I head=0,size=0,free=0,delay=3,shift=2;
    unsigned features=0,hidden=0,right=0,range=0;
    std::array<unsigned,32> ix{};
    int8_t w[MaxHidden][32]{},v[Heads][MaxHidden]{};
    int b[MaxHidden]{},d[Heads]{};
    I smooth(I old,I value)const{
        value=std::min(4095u,value);
        return old ? int(old)+(int(value)-int(old))/int(1u<<shift):value;
    }
    void publish(I now){
        while(size && pending[head].ready<now){
            auto &u=pending[head];
            auto &e=entries[slot(u.pc)];
            if(e.pc!=u.pc){e={};e.pc=u.pc;}
            // Spatial witnesses use the same delayed write as ordinary need bits.
            // They keep updating even if the local CNN is never queried.
            bool near=e.count && (u.flags&19) && u.line>e.line && u.line-e.line<=range;
            e.local=((e.local<<1)|near)&255;
            e.linked=((e.linked<<1)|bool(u.flags&32))&255;
            if(e.count){
                int diff=int(std::clamp<int64_t>(int64_t(u.line)-int64_t(e.line),-127,127));
                e.run=e.count>1 && diff==e.step?std::min(15u,e.run+1):0;
                e.step=diff;e.interval=smooth(e.interval,u.at-e.at);
            }
            // A tagged ML use is partial evidence of a need, independently
            // of whether it was also observed as a conventional miss.
            if(u.flags&19)e.lastGap=u.at;
            e.gaps=((e.gaps<<1)|bool(u.flags&19))&255;
            e.late=((e.late<<1)|bool(u.flags&2))&255;
            e.stride=((e.stride<<1)|bool(u.flags&4))&255;
            e.spp=((e.spp<<1)|bool(u.flags&8))&255;
            // Optional sibling arbitration. Use the same strict publication
            // order and smoothing factor as the service history. Zero is data.
            e.exposure=e.count ? int(e.exposure)+(int(u.exposure)-int(e.exposure))/int(1u<<shift)
                               : u.exposure;
            e.at=u.at;e.line=u.line;e.service=smooth(e.service,u.service);
            e.count=std::min(8u,e.count+1);
            head=(head+1)%Writes;--size;
        }
    }
  public:
    U drops=0;
    unsigned macs=0,ii=0,latency=0,bytes=0,ttl=0;
    int cutA=0,cutB=0,cutJoint=0;
    void configure(unsigned updateDelay,unsigned smoothingShift){
        delay=updateDelay;shift=smoothingShift;
    }
    void spatialRange(unsigned lines){range=lines;}
    unsigned witnesses(U pc)const{
        const auto &e=entries[slot(pc)];
        return e.pc==pc?__builtin_popcount(e.local):0;
    }
    unsigned linkedUses(U pc)const{
        const auto &e=entries[slot(pc)];
        return e.pc==pc?__builtin_popcount(e.linked):0;
    }
    Input consumerHistory(I t,U pc)const{
        Input x{};
        auto &p=entries[slot(pc)];
        if(p.pc==pc && p.count){
            x[23]=4*p.count;x[24]=lg(p.interval);x[25]=lg(p.service);
            x[26]=4*__builtin_popcount(p.gaps);x[27]=4*__builtin_popcount(p.late);
            x[28]=4*__builtin_popcount(p.stride);x[29]=4*__builtin_popcount(p.spp);
            x[30]=lg(t-p.at);x[31]=p.lastGap?lg(t-p.lastGap):0;
        }
        return x;
    }
    I exposure(U pc)const{
        const auto &e=entries[slot(pc)];
        return e.pc==pc?e.exposure:0;
    }
    unsigned consumerNeed(I t,U pc){
        publish(t);
        const auto &e=entries[slot(pc)];
        return e.pc==pc?__builtin_popcount(e.gaps):0;
    }
    Input observe(I t,U pc,U va,unsigned width,unsigned service,
                  unsigned flags,bool rescued,const Edge &edge,bool linkedUse=false,I exposure=0){
        publish(t);
        Input x{};
        x[0]=32*bool(edge.consumer);x[1]=32*bool((flags&3)||rescued);
        x[2]=32*bool(flags&2);x[3]=lg(service);
        x[11]=scale((va>>6)&63,63);x[14]=scale(width,8);x[15]=scale(va&63,63);
        auto &e=entries[slot(pc)];
        if(e.pc==pc && e.count){
            x[4]=lg(e.interval);x[5]=e.lastGap?lg(t-e.lastGap):0;
            x[6]=4*__builtin_popcount(e.gaps);x[7]=4*__builtin_popcount(e.late);
            x[8]=4*__builtin_popcount(e.stride);x[9]=4*__builtin_popcount(e.spp);
            x[10]=scale(std::abs(e.step),127);x[12]=4*e.count;x[13]=scale(e.run,15);
        }
        if(edge.consumer){
            x[16]=lg(std::abs(int64_t(edge.stride)));x[17]=32*(edge.stride<0);
            x[18]=lg(edge.support);x[19]=32*(edge.shift==0);
            x[20]=32*(edge.shift<0);x[21]=scale(std::max(0,edge.shift),3);
            x[22]=lg(edge.distance);
            auto h=consumerHistory(t,edge.consumer);
            std::copy(h.begin()+23,h.end(),x.begin()+23);
        }
        if(size==Writes)++drops;
        else{
            I start=std::max(t,free);free=start+1;
            pending[(head+size)%Writes]={pc,va>>6,t,start+delay,service,
                                        (flags&15u)|(unsigned(rescued)<<4)|(unsigned(linkedUse)<<5),
                                        std::min(4095u,exposure)};
            ++size;
        }
        return x;
    }
    void load(const std::string &path){
        std::ifstream in(path);
        std::string tag;
        in>>tag>>features>>hidden>>right>>ttl>>delay>>shift;
        if(!in||tag!="brain1"||!features||features>32||!hidden||hidden>MaxHidden||
            !right||right>20||shift>15)throw std::runtime_error("invalid routing image "+path);
        in>>macs>>ii>>latency>>bytes>>cutA>>cutB>>cutJoint;
        if(!ii||ii>latency||macs!=hidden*(features+Heads))
            throw std::runtime_error("routing timing mismatch");
        for(unsigned i=0;i<features;++i){
            in>>ix[i];if(ix[i]>=32)throw std::runtime_error("bad routing input");
        }
        auto weight=[&](){
            int k=0;in>>k;
            if(k< -127 || k>127)throw std::runtime_error("bad routing weight");
            return int8_t(k);
        };
        for(unsigned h=0;h<hidden;++h){
            in>>b[h];for(unsigned i=0;i<features;++i)w[h][i]=weight();
        }
        for(unsigned j=0;j<Heads;++j){
            in>>d[j];for(unsigned h=0;h<hidden;++h)v[j][h]=weight();
        }
        if(!in)throw std::runtime_error("truncated routing image");
    }
    Output score(const Input &x)const{
        int a[MaxHidden]{},z[Heads]{};
        for(unsigned h=0;h<hidden;++h){
            int val=b[h];
            for(unsigned i=0;i<features;++i)val+=w[h][i]*x[ix[i]];
            a[h]=std::clamp((val+(1<<(right-1)))>>right,0,127);
        }
        for(unsigned j=0;j<Heads;++j){
            z[j]=d[j];
            for(unsigned h=0;h<hidden;++h)z[j]+=v[j][h]*a[h];
        }
        Byte when=std::max_element(z+3,z+Heads)-(z+3);
        bool useA=z[0]>=cutA, useB=x[0] && z[1]>=cutB;
        if(useA && useB && z[2]<cutJoint)useA=false;
        return {useA,useB,when,when==0?ttl:(when==1?ttl/4:ttl/2),z[0],z[1],z[2]};
    }
};
} // namespace brain_c
