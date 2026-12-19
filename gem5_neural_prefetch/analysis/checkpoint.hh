// Far checkpoints of a long pointer walk, for replay and the gem5 event path.
// A checkpoint is one visited line that remembers a few lines visited much
// later. The remembered lines are one segment apart and each can start a walk
// of one segment, so one hit starts several walks that run side by side.
// A plan sets how many lines a checkpoint remembers, up to eight.
#pragma once
#include "successor.hh"
#include <array>
#include <istream>
#include <stdexcept>
#include <vector>

namespace checkpoint {
using successor::U;
using successor::B;
constexpr unsigned MaxLines=8, Recorders=4;
// Cycles a walk waits for one line. A slow fill must not end the walk.
constexpr unsigned Patience=8192;

struct Config {
    unsigned slots=0, first=0, gap=0, walk=0, lines=0;
    unsigned bits=18, age=28;
    // Visits from a checkpoint to its last remembered line, and from one
    // checkpoint to the next.
    unsigned reach()const{return first+(lines-1)*gap;}
    unsigned tile()const{return lines*gap;}
    void read(std::istream &f){
        if(!(f>>slots>>first>>gap>>walk>>lines) || !slots || (slots&(slots-1)) || !first || !gap ||
           !lines || lines>MaxLines || reach()>4096 || walk>1023)
            throw std::runtime_error("Invalid checkpoint geometry");
    }
};

struct Snapshot {
    std::array<U,MaxLines> lines{};
    unsigned n=0;
    B stability=0;
};

class Memory {
    struct Row {
        U va=0;
        uint16_t pc=0;
        uint32_t stamp=0;
        B n=0, stability=0;
        std::array<int32_t,MaxLines> delta{};
        bool matches(U p,U a)const{return n && va==a && pc==uint16_t(p);}
    };
    // A row being filled in while the walk passes its remembered visits.
    struct Recorder {
        bool live=false;
        unsigned slot=0, seen=0;
        Row row;
        bool restarted=false;
    };
    std::vector<Row> table;
    std::array<Recorder,Recorders> recording{};
    std::array<U,3> values{};
    unsigned fields=0, cool=0;
    U last=0;
    bool started=false;

    static uint32_t key(U pc,U va){
        uint32_t x=successor::hash(uint16_t(pc),va);
        x^=x>>16; x^=x<<7; x^=x>>9;
        return x;
    }
    bool current(const Row &r,U now)const{
        return r.n && uint32_t(uint32_t(now)-r.stamp)<(1u<<cfg.age);
    }
    void publish(const Recorder &r){
        Row &old=table[r.slot];
        Row next=r.row;
        if(old.matches(next.pc,next.va) && old.n==next.n && old.delta==next.delta)
            next.stability=B(std::min(3,old.stability+1));
        old=next;
        ++writes;
    }
    void visit(U now,U pc,U va,bool linked){
        const int64_t limit=int64_t(1)<<(cfg.bits-1);
        for(auto &r:recording){
            if(!r.live)continue;
            // A step that no loaded pointer explains is where a walk starts
            // over, as a list does at its head. A row may span one such step.
            // A second one ends it. Keep what was recorded up to there.
            if(!linked){
                if(r.restarted){
                    if(r.row.n)publish(r);
                    r.live=false;++broken;continue;
                }
                r.restarted=true;
            }
            ++r.seen;
            if(r.seen<cfg.first || (r.seen-cfg.first)%cfg.gap)continue;
            int64_t diff=int64_t(va>>6)-int64_t(r.row.va>>6);
            if(diff>=limit || diff< -limit){r.live=false;++overflow;continue;}
            r.row.delta[r.row.n++]=int32_t(diff);
            if(r.row.n==cfg.lines){publish(r);r.live=false;}
        }
        // An existing checkpoint is always recorded again. A new one starts
        // only where the walk is a full tile past the last checkpoint.
        const unsigned slot=key(pc,va)&(cfg.slots-1);
        const Row &old=table[slot];
        const bool same=old.matches(pc,va);
        if(!same){
            if(cool){--cool;return;}
            if(current(old,now)){++held;return;}
        }
        for(auto &r:recording)
            if(r.live && r.slot==slot)return;
        Recorder *spare=nullptr;
        for(auto &r:recording)
            if(!r.live){spare=&r;break;}
        if(!spare){++busy;return;}
        *spare={true,slot,0,{va,uint16_t(pc),uint32_t(now),0,same?old.stability:B(0),{}},false};
        cool=cfg.tile()-1;
        ++(same?repeats:starts);
    }
  public:
    Config cfg;
    U writes=0, starts=0, repeats=0, broken=0, overflow=0, held=0, busy=0;
    bool active()const{return cfg.slots!=0;}
    void setup(Config settings){cfg=settings;table.assign(cfg.slots,{});}
    void reset(){writes=starts=repeats=broken=overflow=held=busy=0;}
    // Retired loads in program order. The first load of a new line is a visit.
    // It is linked when a value loaded from the previous line points into it.
    void retire(U now,U pc,U va,U value){
        if(!started || (last>>6)!=(va>>6)){
            bool linked=false;
            for(unsigned i=0;started && i<fields;++i)linked|=(values[i]>>6)==(va>>6);
            fields=0;
            last=va;
            started=true;
            visit(now,pc,va,linked);
        }
        if(fields<values.size())values[fields++]=value;
    }
    bool read(U now,U pc,U va,Snapshot &q)const{
        const Row &r=table[key(pc,va)&(cfg.slots-1)];
        if(!r.matches(pc,va) || !current(r,now))return false;
        q.n=r.n;
        q.stability=r.stability;
        for(unsigned i=0;i<r.n;++i)q.lines[i]=(va>>6)+int64_t(r.delta[i]);
        return true;
    }
};
} // namespace checkpoint
