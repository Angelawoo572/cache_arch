// Neural field choices and early stream reads share the existing issue unit.
#pragma once
#include "../../analysis/qdiscover.hh"
#include "m9_engine.hh"
#include <fstream>
#include <deque>
#include <map>

namespace qwalk {
struct Walker {
    using Stats=std::map<std::string,U>;
    History history;
    qfield::Model selector;
    qgate::Model gate;
    struct Walk {
        U seq=0,owner=0,key=0,until=0;
        unsigned depth=0,token=0;
        bool needKey=false;
    };
    std::array<Walk,16> walks{};
    unsigned slots=0,bound=0,generation=0;
    // Only exact inputs can substitute for neural work. The row carries a
    // position in the candidate array, never a pointer or a node address.
    struct Choice {
        qfield::Tokens input{};
        U published=0;
        unsigned n=0,slot=0;
    };
    std::array<Choice,128> decisions{};
    unsigned decisionCount=0;
    bool project=false;
    std::array<Byte,7> bitIndex{};
    Choice *decision(const Offer &q){
        if(!decisionCount)return nullptr;
        if(project){
            unsigned slot=0;
            for(unsigned b=0;(1u<<b)<decisionCount;++b){
                unsigned ix=bitIndex[b];
                slot|=((q.tokens[ix/56][(ix/4)%14]>>(ix%4))&1u)<<b;
            }
            return &decisions[slot];
        }
        // Initial diagnostic. Fold the four-bit tokens through a fixed XOR network. Collisions
        // cause replacement, not false reuse, because the full tag is checked.
        unsigned index=q.n;
        for(unsigned j=0;j<q.n;++j){
            for(unsigned i=0;i<14;++i){
                unsigned shift=(14*j+i)%7;
                unsigned x=unsigned(q.tokens[j][i]);
                index^=(x<<shift)^(x>>(7-shift));
            }
        }
        return &decisions[index&(decisionCount-1)];
    }
    int forced=-1;
    struct Event {U due,seq,pc,va,value;unsigned width,service;};
    std::deque<Event> updates;
    bool active()const{return slots!=0;}
    void load(std::istream &in,bool reuse,bool projected){
        std::string fieldFile,gateFile;
        if(!(in>>fieldFile>>gateFile>>history.jump>>history.rows>>slots>>bound>>forced) ||
            history.jump>=Stages || history.rows>history.anchors.size() ||
            (history.rows && (history.rows&(history.rows-1))) ||
            !slots || slots>walks.size() || !bound || bound>Stages)
            throw std::runtime_error("Invalid queryA layout");
        if(reuse && (!(in>>decisionCount) || !decisionCount ||
           decisionCount>decisions.size() || (decisionCount&(decisionCount-1))))
            throw std::runtime_error("Invalid query decision capacity");
        if(projected){
            project=true;
            for(auto &b:bitIndex){
                unsigned x;
                if(!(in>>x) || x>=224)throw std::runtime_error("Invalid selector bit");
                b=Byte(x);
            }
        }
        std::ifstream f(fieldFile),g(gateFile);
        selector.load(f);gate.load(g);
        gate.extended=(forced==-2);
    }
    void queue(U now,U seq,U pc,U va,U value,unsigned width,unsigned cost,Stats &stats){
        // Up to eight unpublished loads. One trained link per cycle.
        if(updates.size()==8){++stats["query_update_full"];return;}
        U due=updates.empty()?now+3:std::max(now+3,updates.back().due+1);
        updates.push_back({due,seq,pc,va,value,width,cost});
    }
    template<class Reserve>
    void node(U now,U ready,Walk &w,U ptr,m9::Issuer &port,Stats &stats,Reserve &reserve){
        U line=m9::line(ptr);
        if(!w.until || !line || ptr<4096 || ptr>=(U(1)<<47) || (ptr&7) ||
           w.owner!=history.owner){
            ++stats["query_end"];w.until=0;return;
        }
        auto q=w.depth<bound?history.level[w.depth].offer(w.key,w.depth):Offer{};
        if(!q.n || (q.n>1 && !history.level[w.depth].mask())){
            if(port.predict(now,std::max(ready,now+1),w.owner,line,w.seq,false))
                ++stats["query_terminal"];
            w.until=0;return;
        }
        unsigned chosen=0;
        auto *cached=q.n>1?decision(q):nullptr;
        if(cached && cached->published && cached->published<now &&
            cached->n==q.n && cached->input==q.tokens){
            ++stats["query_reused"];
            chosen=cached->slot;
            ready+=3;
        }else if(q.n>1){
            if(cached)ready+=3;
            unsigned mac=selector.macs(q.n),cycles=selector.latency(q.n);
            // Projection and softmax keep the same MAC unit busy. Wait
            // for both the upstream result and the shared reservation.
            U end=reserve(now,mac,cycles,false);
            if(!end){w.until=0;++stats["query_busy"];return;}
            ready+=end-now;
            auto z=selector.score(q.tokens,q.n);
            chosen=std::max_element(z.begin(),z.begin()+q.n)-z.begin();
            if(cached)*cached={q.tokens,ready,q.n,chosen};
            ++stats["query_scored"];
            stats["query_field_macs"]+=mac;
        }
        U addr=line+8*q.word[chosen];
        ++w.depth;
        w.until=port.queryDeadline(now);
        // Mask formation, compare and select. The next address can only
        // be formed after this exact word is read by the cache port.
        if(port.queryOperand(now,ready+3,w.owner,addr,w.seq,int(w.token)))
            ++stats["query_nodes"];
        else w.until=0;
    }
    template<class Reserve>
    void start(U now,U ready,Walk &w,U key,m9::Issuer &port,Stats &stats,Reserve &reserve){
        w.key=key;
        U line=history.start(key,w.depth);
        ++stats[w.depth?"query_shortcut":"query_root"];
        node(now,ready+2,w,line,port,stats,reserve);
    }
    template<class Reserve>
    void result(U now,unsigned token,U value,m9::Issuer &port,Stats &stats,Reserve reserve){
        auto &w=walks[token%walks.size()];
        if(!w.until || w.token!=token || w.until<now)return;
        if(w.needKey){
            w.needKey=false;++stats["query_keys_returned"];
            start(now,now+1,w,value,port,stats,reserve);
        }else{
            ++stats["query_pointers_returned"];
            node(now,now+1,w,value,port,stats,reserve);
        }
    }
    template<class Reserve>
    void launch(U now,const Event &event,m9::Issuer &port,Stats &stats,Reserve &reserve){
        if(!history.ready())return;
        ++stats["query_eligible"];
        U ready=reserve(now,gate.macs(),gate.latency(),true);
        if(!ready){++stats["query_busy"];return;}
        stats["query_gate_macs"]+=gate.macs();
        int lead=gate.choose(history.gate());
        if(forced>=0)lead=forced;
        if(lead<0){++stats["query_skip"];return;}
        ++stats["query_lead_"+std::to_string(lead)];
        for(unsigned i=0;i<slots;++i){
            auto &w=walks[i];
            if(w.until && w.until>=now)continue;
            unsigned token=((++generation&0x07ffffffu)<<4)|i;
            w={event.seq,event.pc,0,port.queryDeadline(now),0,token,lead!=0};
            if(lead){
                U addr=event.va+lead*history.stride;
                if(port.queryOperand(now,ready+1,event.pc,addr,event.seq,int(token)))
                    ++stats["query_keys"];
                else w.until=0;
            }else start(now,ready,w,event.value,port,stats,reserve);
            return;
        }
        ++stats["query_full"];
    }
    template<class Reserve>
    void tick(U now,m9::Issuer &port,Stats &stats,Reserve reserve){
        while(!updates.empty() && updates.front().due<=now){
            auto x=updates.front();updates.pop_front();
            history.observe(x.due,x.pc,x.va,x.value,x.width,x.service,
                [&](const History &){launch(now,x,port,stats,reserve);},
                [&](const History &,Byte){++stats["query_observations"];});
        }
        if(!updates.empty())port.wakePlan(updates.front().due);
    }
};
} // namespace qwalk
