// A bounded cache of observed query intervals and entry points.
// The only new trigger is an already executed, retired scalar comparison.
#pragma once
#include "../../analysis/compact_dir.hh"
#include "../../analysis/successor.hh"
#include "m9_engine.hh"
#include <deque>
#include <fstream>
#include <map>
#include <stdexcept>
#include <vector>

namespace cmpwalk {
struct Walker {
    using Stats=std::map<std::string,U>;
    Detector state;
    successor::Mlp keep;
    Directory directory;
    qfield::Model rank;
    void loadCompact(std::istream &stream){
        unsigned b,n,p;
        std::string file;
        if(!(stream>>file>>b>>n>>p>>limit>>slots>>minimum) ||
           !slots || slots>paths.size() || !minimum)
            throw std::runtime_error("invalid compact comparison plan");
        directory.setup(b,n,p);
        std::ifstream f(file);
        rank.load(f);
    }
    struct Entry {Interval range; U line=0,epoch=0;};
    struct Write {Entry entry; U due,query; unsigned slot; int score;};
    struct Walk {
        U until=0,seq=0,pc=0,key=0,epoch=0,node=0;
        unsigned token=0,remaining=0;
        bool pointer=false;
    };
    std::array<Walk,8> paths{};
    std::array<Source,64> regs{};
    std::vector<Entry> rows;
    std::deque<Write> pending;
    unsigned limit=0,minimum=0,slots=0,source=0,serial=0,bits=0;
    U start=0,writing=0;
    int top=0;
    bool active()const{return slots>0;}
    void load(std::istream &stream){
        std::string file;
        unsigned size=0;
        if(!(stream>>file>>size>>limit>>slots>>minimum>>source) ||
           !slots || slots>paths.size() || !minimum || source>2 || size>1024 ||
           (size && (size<2 || (size&(size-1)))))
            throw std::runtime_error("invalid comparison plan");
        rows.resize(size);
        bits=size?unsigned(__builtin_ctz(size)):0;
        if(size){
            std::ifstream f(file);
            keep.load(f,6);
        }
    }
    void writeReg(U seq,unsigned reg,U value,bool fromLoad){
        if(reg<regs.size())regs[reg]={seq,0,value,reg,fromLoad};
    }
    unsigned bucket(U key)const{return unsigned((key^state.flip)>>(64-bits));}
    void publish(U now){
        while(!pending.empty() && pending.front().due<now){
            auto x=pending.front();pending.pop_front();
            if(writing!=x.query || x.score>=top){
                rows[x.slot]=x.entry;writing=x.query;top=x.score;
            }
        }
    }
    static successor::Input input(unsigned depth,Interval r,U age,bool memory,U service){
        successor::Input x{};
        x[0]=std::min(15u,depth/2);
        x[1]=std::min(15u,r.scale());
        x[2]=r.lo==r.hi?15:std::min(15,__builtin_clzll(r.lo^r.hi));
        x[3]=successor::logbin(age);x[4]=memory;x[5]=successor::logbin(service);
        return x;
    }
    template<class Reserve>
    void compare(U now,U pc,unsigned a,unsigned b,m9::Engine &port,Stats &stats,Reserve reserve){
        if(a>=regs.size() || b>=regs.size())return;
        publish(now);
        Source x[2]={regs[a],regs[b]};
        state.comparison(now,x,2,[&](const Node &v){
            start=now;
            if(!state.ready(minimum))return;
            ++stats[v.key.load?"cmp_load":"cmp_register"];
            if((source==1 && v.key.load) || (source==2 && !v.key.load))return;
            U address=state.root,ready=now+3;
            if(directory.count){
                auto o=directory.lookup(now,v.key.value^state.flip,state.epoch,
                                        v.key.load,v.pivot.service);
                ++stats["cmp_offers_"+std::to_string(o.n)];
                if(!o.n)return;
                unsigned j=0;
                // The lookup and feature stage precede the ranker. Reserve
                // its pipeline at arrival, adding the lookup to the result.
                if(o.n>1){
                    U done=reserve(now,rank.macs(o.n),rank.latency(o.n),false);
                    if(!done){++stats["cmp_busy"];return;}
                    ready=done+4;
                    auto logits=rank.score(o.token,o.n);
                    j=std::max_element(logits.begin(),logits.begin()+o.n)-logits.begin();
                    ++stats["cmp_scored"];
                    stats["cmp_macs"]+=rank.macs(o.n);
                    stats["cmp_rank_latency"]+=rank.latency(o.n);
                    stats["cmp_rank_wait"]+=done-now-rank.latency(o.n);
                }
                address=o.line[j];
                stats["cmp_depth"]+=o.depth[j];
                ++stats["cmp_depth_"+std::to_string(o.depth[j])];
                stats["cmp_max_depth"]+=*std::max_element(o.depth.begin(),o.depth.begin()+o.n);
            }else if(!rows.empty()){
                auto &e=rows[bucket(v.key.value)];
                if(e.epoch!=state.epoch || !e.range.has(v.key.value^state.flip))return;
                address=e.line;
            }
            ++stats[v.key.load?"cmp_load_hits":"cmp_register_hits"];
            for(unsigned i=0;i<slots;++i){
                auto &w=paths[i];
                if(w.until && w.until>=now)continue;
                w={0,v.key.seq,pc,v.key.value,state.epoch,address,
                   ((++serial&0x0fffffffu)<<3)|i,limit,false};
                send(now,ready,w,port,stats);
                return;
            }
            ++stats["cmp_full"];
        },[&](const Node &,const Word &,const Node &v){
            ++stats["cmp_edges"];
            if(!state.ready(minimum))return;
            if(directory.count){
                unsigned drops=0;
                stats["cmp_writes"]+=directory.observe(now,v.key.value^state.flip,
                    state.epoch,state.bounds,v.pivot.va,state.depth,v.key.load,drops);
                stats["cmp_write_drops"]+=drops;
                return;
            }
            if(rows.empty())return;
            if(pending.size()==8){++stats["cmp_busy"];return;}
            auto f=input(state.depth,state.bounds,now-start,v.key.load,v.pivot.service);
            U done=reserve(now,keep.macs(1),keep.latency(1),false);
            if(!done){++stats["cmp_busy"];return;}
            stats["cmp_macs"]+=keep.macs(1);
            ++stats["cmp_scored"];
            Entry e{state.bounds,line(v.pivot.va),state.epoch};
            pending.push_back({e,done+2,v.key.seq,bucket(v.key.value),keep.score(f)});
        });
    }
    void send(U now,U ready,Walk &w,m9::Engine &port,Stats &stats){
        w.until=0;
        if(!w.remaining){
            if(port.predict(now,ready,w.pc,w.node,w.seq,false))++stats["cmp_terminal"];
            return;
        }
        w.pointer=false;
        // Negative displacement encodes this path's continuation. The key
        // stream path uses nonnegative tokens. Both share the field port.
        if(port.queryOperand(now,ready,w.pc,w.node+state.pivotOffset,w.seq,~int(w.token))){
            ++stats["cmp_nodes"];w.until=port.queryDeadline(now);
        }
    }
    void result(U now,unsigned token,U value,m9::Engine &port,Stats &stats){
        auto &w=paths[token%paths.size()];
        if(!w.until || w.until<now || w.token!=token || w.epoch!=state.epoch)return;
        w.until=0;
        if(!state.ready(minimum))return;
        if(w.pointer){
            if(value<4096 || value>=(U(1)<<47) || (value&7) || line(value)==w.node)return;
            --w.remaining;w.node=line(value);++stats["cmp_next"];
            send(now,now+2,w,port,stats);
        }else if(w.key!=value){
            const auto &m=state.relation[bool(state.flip)];
            unsigned side=(w.key^state.flip)>(value^state.flip);
            if(port.queryOperand(now,now+3,w.pc,w.node+m.word[side],w.seq,~int(token))){
                ++stats["cmp_selected"];w.pointer=true;w.until=port.queryDeadline(now);
            }
        }
    }
};
} // namespace cmpwalk
