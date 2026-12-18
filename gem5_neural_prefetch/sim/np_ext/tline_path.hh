// Optional second source of addresses for A. A miss reads a published
// row, never the value being fetched. The previous predictor remains live.
#pragma once
#include "../../analysis/tline_memory.hh"
#include "../../analysis/tline_net.hh"

namespace tline {
class Path {
    Net net;
    U busyUntil=0;
    int cutoff=0;
    unsigned degree=0;
  public:
    Memory memory;
    bool active()const{return memory.active();}
    void load(std::istream &in){
        std::string model;
        if(active() || !(in>>model))throw std::runtime_error("Invalid timeline image");
        Layout l;
        l.read(in);
        memory.setup(l);
        std::ifstream image(model);
        net.load(image);
        if(!(in>>cutoff>>degree) || degree<1 || degree>4)
            throw std::runtime_error("Invalid timeline readout");
    }
    template<class Port,class Counters,class Reserve>
    void request(U now,U pc,U va,U seq,Port &port,Counters &count,Reserve reserve,bool occupied){
        ++count["tl_lookups"];
        Match m;
        if(!memory.lookup(now,pc,va,m)){++count["tl_miss"];return;}
        ++count["tl_hits"];
        // Let an active key walk keep its compute slots. Skip the new
        // state update as well, so the history only names admitted hits.
        if(occupied){++count["tl_deferred"];return;}
        if(now<=busyUntil){++count["tl_busy"];return;}
        const U done=reserve(now,net.macs(),net.cycles(),false);
        if(!done){++count["tl_drops"];return;}
        // The next query cannot read or advance state before this one finishes.
        busyUntil=done+3;
        count["tl_wait"]+=done-now-net.cycles();
        ++count["tl_updates"];
        count["tl_macs"]+=net.macs();
        count["tl_old"]+=(m.age>65536);
        memory.accept(m);
        auto score=net.step(m.x,m.c,m.links);
        unsigned granted=0;
        for(unsigned k=0;k<4 && granted<degree;++k){
            auto best=std::max_element(score.begin(),score.end());
            if(*best<cutoff)break;
            unsigned j=best-score.begin();
            *best=std::numeric_limits<int>::min();
            U line=m.line[j];
            if(line==m.src || std::find(m.line.begin(),m.line.begin()+j,line)!=m.line.begin()+j)
                continue;
            ++count["tl_grants"];
            ++granted;
            if(port.predict(now,busyUntil+granted,pc,line<<6,seq,false))
                ++count["tl_proposed"];
        }
    }
};
} // namespace tline
