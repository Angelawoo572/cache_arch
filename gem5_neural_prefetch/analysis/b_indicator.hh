// Standalone frozen MLP and delayed consumer history for C/P/F and discovered B edges.
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <istream>
#include <stdexcept>
#include <string>

namespace indicator {
using Byte = uint8_t;
using Cycle = uint64_t;
struct Score { Byte utility, risk; };
static_assert(sizeof(Score) == 2);

class Frozen {
    struct Entry {
        uint64_t pc=0, line=0;
        Cycle stamp=0, gapStamp=0;
        unsigned used=0, step=128, run=0, offset=0;
        unsigned gaps=0, late=0, stride=0, spp=0, interval=0, service=0;
    };
    struct Update {
        uint64_t pc, line;
        Cycle stamp, ready;
        unsigned service;
        Byte outcome, offset;
    };
    std::array<Entry,32> table{};
    std::array<Update,8> queue{};
    unsigned head=0, size=0, shift, delay;
    Cycle free=0;
    std::array<int,21> id{}, maximum{};
    std::array<Byte,257> lut{};
    int hiddenShift=0, finalShift=0;
    int8_t w[21][4]{}, v[4][2]{};
    int b[4]{}, c[2]{};

    static unsigned clip(Cycle x) {return std::min<Cycle>(x,4095);}
    static int count(unsigned x) {return __builtin_popcount(x);}
    static unsigned logTime(unsigned x) {return 31-__builtin_clz(x+1);}
    static int roundEven(int x,int divisor) {
        unsigned q=unsigned(std::abs(x))/divisor;
        int twice=2*(std::abs(x)%divisor);
        q+=(twice>divisor || (twice==divisor && (q&1)));
        return x<0?-int(q):int(q);
    }
    Entry &slot(uint64_t pc) {return table[(pc^(pc>>5)^(pc>>11))&31];}
    unsigned smooth(unsigned previous,unsigned value) const {
        return previous ? int(previous)+(int(value)-int(previous))/int(1u<<shift) : value;
    }
    void publish(Cycle at) {
        while(size && queue[head].ready<at) {
            const auto &s=queue[head];
            auto &e=slot(s.pc);
            if(e.pc!=s.pc) {e={};e.pc=s.pc;}
            if(e.used) {
                int d=128+std::clamp<int64_t>(int64_t(s.line)-int64_t(e.line),-127,127);
                e.run=e.used>1 && unsigned(d)==e.step ? std::min(15u,e.run+1) : 0;
                e.step=d;
                e.interval=smooth(e.interval,clip(s.stamp-e.stamp));
            }
            e.service=smooth(e.service,clip(s.service));
            if(s.outcome&3)e.gapStamp=s.stamp;
            e.gaps=((e.gaps<<1)|bool(s.outcome&3))&65535;
            e.late=((e.late<<1)|bool(s.outcome&2))&65535;
            e.stride=((e.stride<<1)|bool(s.outcome&4))&65535;
            e.spp=((e.spp<<1)|bool(s.outcome&8))&65535;
            e.offset=s.offset;e.line=s.line;e.stamp=s.stamp;e.used=std::min(16u,e.used+1);
            head=(head+1)%queue.size();--size;
        }
    }

    Score query(Cycle t,int tap,uint64_t pc,uint64_t va,unsigned width,
                unsigned service,unsigned links,Byte outcome) {
        publish(t);
        std::array<int,32> x{};
        x[3]=width; x[4]=(va>>6)&63; x[5]=0;
        x[8]=tap==0 && (outcome&3);
        x[20]=logTime(clip(service)); x[23]=links;
        const auto &e=slot(pc);
        if(e.used && e.pc==pc) {
            x[5]=int(e.step)-128; x[6]=e.run; x[7]=e.used;
            x[9]=e.gaps&1; x[10]=count(e.gaps&255); x[11]=count(e.gaps>>8);
            x[12]=count(e.late); x[13]=count(e.stride); x[14]=count(e.spp);
            x[15]=logTime(clip(t-e.stamp)); x[16]=logTime(e.interval);
            x[18]=logTime(e.service); x[31]=e.gapStamp?logTime(clip(t-e.gapStamp)):0;
        }
        int h[4]={b[0],b[1],b[2],b[3]};
        for(unsigned i=0;i<id.size();++i) {
            int raw=id[i]<0 ? int(tap==-1-id[i]) : x[id[i]];
            int z=std::clamp(roundEven(raw*32,maximum[i]),-32,32);
            for(int j=0;j<4;++j)h[j]+=z*w[i][j];
        }
        int y[2]={c[0],c[1]};
        for(int i=0;i<4;++i) {
            int z=std::clamp(roundEven(h[i],1<<hiddenShift),0,128);
            for(int j=0;j<2;++j)y[j]+=z*v[i][j];
        }
        auto byte=[&](int z){return lut[128+std::clamp(roundEven(z,1<<finalShift),-128,128)];};
        return {byte(y[0]),byte(y[1])};
    }

  public:
    uint64_t drops=0;
    Frozen(std::istream &in,unsigned smoothingShift,unsigned updateDelay):
        shift(smoothingShift),delay(updateDelay) {
        std::string type;
        int span,kernel,depth,channels,hidden,heads,nx,nh;
        in>>type>>span>>kernel>>depth>>channels>>hidden>>heads>>nx>>nh;
        if(type!="mlp"||nx!=21||hidden!=4||heads!=2||nh||span||kernel||depth||channels)
            throw std::runtime_error("expected frozen 21-4-2 indicator");
        for(auto &i:id)in>>i;
        for(auto &m:maximum)in>>m;
        int n,a,d,k;
        for(auto &z:lut){in>>k;z=k;}
        in>>n>>a>>d>>k;
        if(n!=2||a!=21||d!=4||k>=0)throw std::runtime_error("indicator input layer");
        hiddenShift=-k;
        for(auto &row:w)for(auto &z:row){in>>k;z=k;}
        for(auto &z:b)in>>z;
        in>>a>>d>>k;
        if(a!=4||d!=2||k>=0)throw std::runtime_error("indicator output layer");
        finalShift=-k;
        for(auto &row:v)for(auto &z:row){in>>k;z=k;}
        for(auto &z:c)in>>z;
        if(!in)throw std::runtime_error("incomplete indicator weights");
    }
    // Read after commit. Offset follows the same delayed publication as the line.
    std::pair<int,unsigned> context(uint64_t pc,uint64_t va) {
        const auto &e=slot(pc);
        if(!e.used || e.pc!=pc)return {};
        uint64_t last=(e.line<<6)+e.offset;
        int step=va>=last?int(std::min<Cycle>(127,va-last)):-int(std::min<Cycle>(127,last-va));
        return {step,logTime(e.interval)};
    }
    // Exactly one commit per retired load. Read-only producer/fill queries can
    // share the same cycle. Published updates must be strictly older than it.
    Score commit(Cycle t,uint64_t pc,uint64_t va,unsigned width,unsigned service,
                 unsigned links,Byte outcome) {
        Score s=query(t,0,pc,va,width,service,links,outcome);
        if(size==queue.size()){++drops;return s;}
        Cycle start=std::max(t,free);
        queue[(head+size)%queue.size()]={pc,va>>6,t,start+delay,service,outcome,Byte(va&63)};
        ++size;free=start+1;
        return s;
    }
    Score producer(Cycle t,uint64_t consumer,uint64_t va,unsigned width,unsigned service,
                   unsigned links=1) {
        return query(t,1,consumer,va,width,service,links,0);
    }
    Score fill(Cycle t,uint64_t consumer,uint64_t pa,unsigned width,unsigned links) {
        return query(t,2,consumer,pa,width,0,links,0);
    }
};
} // namespace indicator
