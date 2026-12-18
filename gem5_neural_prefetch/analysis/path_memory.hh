// Bounded pointer-path memory, used in both replay and the gem5 event path.
#pragma once
#include "successor.hh"

namespace pathmem {
using successor::U;
using successor::B;
using successor::logbin;
constexpr unsigned Max=8;

struct Config {
    unsigned slots=0, bits=0, length=0, start=0, rate=0, age=0;
    void read(std::istream &f) {
        if(!(f>>slots>>bits>>length>>start>>rate>>age) || !slots || !length ||
           length>Max || !start || start>Max || (slots&(slots-1)) || !rate ||
           (rate&(rate-1)) || age>31 || bits<2 || bits>32)
            throw std::runtime_error("Invalid path geometry");
    }
};

struct Snapshot {
    std::array<U,Max> lines{};
    std::array<successor::Input,Max> features{};
    unsigned n=0;
};

// Learn the utility of *retaining* a path at the end of the observed
// traversal. The score is never part of the issued-address calculation.
using Attributes=std::array<B,8>;
inline Attributes attributes(B source, B gap, B n, B last, B first,
                             B peak, int32_t distance, B local){
    return {source,gap,n,last,first,peak,logbin(std::abs(int64_t(distance))),local};
}

struct Retention {
    unsigned inputs=0,bits=0;
    std::array<std::array<int,16>,8> lut{};
    std::array<int,15> cut{};
    void load(std::istream &in){
        if(!(in>>inputs>>bits) || !inputs || inputs>8 || !bits || bits>4)
            throw std::runtime_error("Invalid retention geometry");
        for(unsigned i=0;i<inputs;++i)
            for(int &x:lut[i])
                if(!(in>>x) || x< -127 || x>127)
                    throw std::runtime_error("Invalid retention coefficient");
        for(unsigned i=0;i<(1u<<bits)-1;++i)
            if(!(in>>cut[i]) || cut[i]< -1024 || cut[i]>1023 || (i && cut[i]<cut[i-1]))
                throw std::runtime_error("Invalid retention boundary");
    }
    B score(const Attributes &x)const{
        int y=0;
        for(unsigned i=0;i<inputs;++i)y+=lut[i][x[i]];
        B rank=0;
        for(unsigned i=0;i<(1u<<bits)-1;++i)rank+=y>cut[i];
        return rank;
    }
};

class Memory {
    struct Visit {
        U pc, va, at;
        B cost;
        bool linked;
    };
    struct Target {
        int32_t delta=0;
        B cost=0, stability=0;
    };
    struct Row {
        U va=0;
        uint16_t pc=0;
        uint32_t stamp=0;
        U offeredAt=0; // Simulation-only retirement ordinal for the age intervention.
        B cost=0, n=0, gap=0, rank=0;
        std::array<Target,Max> hop{};
        bool matches(U p, U a) const {return n && va==a && pc==uint16_t(p);}
    };
    struct Write {U ready, slot;Row value;};
    Retention policy;
    std::vector<Row> table;
    std::deque<Visit> visits;
    std::deque<Write> writes;
    std::array<U,3> values{};
    unsigned fields=0;
    U lastRead=0;

    // Priority depends only on address and PC tag. No per-entry priority bits.
    static uint32_t key(U pc,U va) {
        uint32_t x=successor::hash(uint16_t(pc),va);
        x^=x>>16; x^=x<<7; x^=x>>9;
        return x;
    }
    static uint32_t priority(uint32_t h) {
        // Bit permutation separates index bits from replacement priority.
        return (h<<9 | h>>23) ^ (h>>8) ^ (h<<19);
    }
    unsigned index(uint32_t h) const {return (h/cfg.rate)&(cfg.slots-1);}
    bool protects(const Row &old,const Row &offer)const{
        if(!old.n || old.matches(offer.pc,offer.va) || !cfg.age ||
           uint32_t(offer.stamp-old.stamp)>=(1u<<cfg.age))return false;
        if(old.rank!=offer.rank)return old.rank>offer.rank;
        return priority(key(old.pc,old.va))<=priority(key(offer.pc,offer.va));
    }
    void publish(U now) {
        while(!writes.empty() && writes.front().ready<now){
            auto &w=writes.front();
            // In learned mode even losing candidates use the write pipeline.
            // Arbitrate against the most recent published row at its end.
            if(policy.inputs && protects(table[w.slot],w.value))++retained;
            else{
                table[w.slot]=w.value;
                if(policy.inputs)++updates;
            }
            writes.pop_front();
        }
    }
    void observe(U now) {
        const auto &src=visits.front();
        if(!src.linked)return;
        auto h=key(src.pc,src.va);
        if(h&(cfg.rate-1))return;
        unsigned slot=index(h);
        const auto &old=table[slot];
        bool same=old.matches(src.pc,src.va);
        ++considered;
        if(!policy.inputs && !same && old.n && cfg.age && uint32_t(now-old.stamp)<(1u<<cfg.age) &&
           priority(h)>=priority(key(old.pc,old.va))){
            ++retained;
            return;
        }
        Row r;
        r.va=src.va;
        r.pc=uint16_t(src.pc);
        r.stamp=uint32_t(now);
        if(maxReadAge)r.offeredAt=retired;
        r.cost=src.cost;
        r.gap=logbin(visits[1].at-src.at);
        int64_t limit=int64_t(1)<<(cfg.bits-1);
        // A path ends at the first transition unsupported by an actual load value.
        for(unsigned k=1;k<visits.size();++k){
            if(!visits[k-1].linked)break;
            if(k<cfg.start)continue;
            const auto &dst=visits[k];
            int64_t diff=int64_t(dst.va>>6)-int64_t(src.va>>6);
            if(diff>=limit || diff< -limit){++overflow;break;}
            unsigned i=r.n++;
            Target &t=r.hop[i];
            t.delta=int32_t(diff);
            t.cost=dst.cost;
            if(same && old.n>i && old.hop[i].delta==diff)
                t.stability=std::min(15,old.hop[i].stability+1);
        }
        if(!r.n)return;
        if(writes.size()>=8){++drops;return;}
        if(policy.inputs){
            B peak=0,local=0;
            for(unsigned i=0;i<r.n;++i){
                const auto &t=r.hop[i];
                peak=std::max(peak,t.cost);
                local+=(src.va>>12)==(((src.va>>6)+int64_t(t.delta))>>6);
            }
            const auto &last=r.hop[r.n-1];
            r.rank=policy.score(attributes(r.cost,r.gap,r.n,last.cost,
                                           r.hop[0].cost,peak,last.delta,local));
        }
        // Two extra stages for feature tables and score quantization.
        U due=now+(policy.inputs?5:3);
        U at=writes.empty()?due:std::max(due,writes.back().ready+1);
        writes.push_back({at,slot,r});
        if(!policy.inputs)++updates;
    }
  public:
    Config cfg;
    void loadRetention(std::istream &in){policy.load(in);}
    U drops=0, collisions=0, considered=0, retained=0, updates=0, overflow=0;
    // Zero disables the experiment. No age limit applies to the deployed policy.
    U retired=0, maxReadAge=0, maskedOld=0;
    bool active()const{return cfg.slots!=0;}
    void setup(Config settings){cfg=settings;table.resize(cfg.slots);}
    void reset(){drops=collisions=considered=retained=updates=overflow=maskedOld=0;}
    void retire(U now,U pc,U va,U value,U service){
        ++retired;
        publish(now);
        if(visits.empty() || (visits.back().va>>6)!=(va>>6)){
            if(!visits.empty()){
                for(unsigned i=0;i<fields;++i)
                    visits.back().linked |= values[i]==va;
            }
            fields=0;
            visits.push_back({pc,va,now,logbin(service),false});
            if(visits.size()==cfg.start+cfg.length){
                observe(now);
                visits.pop_front();
            }
        }
        // Only the latest line's returned words survive until the next visit.
        if(fields<values.size())values[fields++]=value;
    }
    bool read(U now,U pc,U va,Snapshot &q){
        publish(now);
        auto h=key(pc,va);
        if(h&(cfg.rate-1))return false;
        if(lastRead==now){++collisions;return false;}
        lastRead=now;
        const auto &r=table[index(h)];
        if(!r.matches(pc,va))return false;
        if(maxReadAge && retired-r.offeredAt>maxReadAge){++maskedOld;return false;}
        q.n=r.n;
        B peak=0, best=0, worst=15;
        for(unsigned i=0;i<r.n;++i){
            peak=std::max(peak,r.hop[i].cost);
            best=std::max(best,r.hop[i].stability);
            worst=std::min(worst,r.hop[i].stability);
        }
        B confidence=15;
        for(unsigned i=0;i<r.n;++i){
            const auto &t=r.hop[i];
            q.lines[i]=(va>>6)+int64_t(t.delta);
            confidence=std::min(confidence,t.stability);
            q.features[i]={r.cost,logbin(uint32_t(now-r.stamp)>>8),peak,best,worst,r.n,
                B(cfg.start+i),B(r.n-i),t.cost,t.stability,confidence,r.gap,
                B((va>>12)==(q.lines[i]>>6)?15:0),logbin(std::abs(int64_t(t.delta)))};
        }
        return true;
    }
};
} // namespace pathmem
