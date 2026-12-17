// A slow context head can relax a negative root decision. It cannot create a
// producer tag, change the learned address, or override physical admission.
#pragma once
#include "route_head.hh"
#include <cstdlib>

namespace route {
struct Pressure {
    Head head;
    I period=0;
    bool limited=false;
    bool active()const{return period || recording;}
    bool trained()const{return period!=0;}
    void open(){
        if(const char *path=std::getenv("NP_PRESSURE_LOG")){
            log.open(path);
            if(!log)throw std::runtime_error("cannot create pressure trace");
            recording=true;
            log<<"epoch,cycles,link,jobs,fifo,ml,miss,exposed,pace,edges\n";
        }
    }
    void configure(I p,const std::string &image){
        if(p!=1 && p!=4 && p!=16)throw std::runtime_error("invalid pressure interval");
        head.load(image);
        if(head.n!=8 || !head.ii || head.latency<head.ii)
            throw std::runtime_error("invalid pressure head");
        period=p;
    }
    void finish(){
        if(recording && !log.flush())throw std::runtime_error("incomplete pressure log");
    }
    void issued(){sent=std::min(127u,sent+1);}
    // Publication is strict: two callbacks at the same cycle cannot see one
    // another's result. The previous answer is valid during inference.
    bool grant(I now)const{return due && due<now ? next : prior;}

    template<class Reserve,class Counts>
    void observe(I now,I jobs,I fifo,bool missing,I exposure,bool edge,
                 Reserve reserve,Counts &count){
        if(!loads)last=now;
        blocked+=limited;
        pending+=jobs;
        output+=fifo;
        gaps+=missing;
        exposed+=std::min(63u,exposure);
        links+=edge;
        if(++loads%256)return;
        I cycles=now-last;
        last=now;
        // Binary scaling only. Jobs are in units of one occupied job, FIFO
        // occupancy in sixteenths. Clip large counts before narrowing.
        const I fields[]={blocked>>1,pending>>8,output>>4,sent,gaps>>1,
                          exposed>>7,cycles>>5,links>>1};
        if(recording)log<<loads/256-1<<','<<cycles;
        for(I i=0;i<8;i++){
            I q=std::min(127u,fields[i]);
            if(recording)log<<','<<q;
            if(period)sums[i]+=q;
        }
        if(recording)log<<'\n';
        blocked=pending=output=sent=gaps=exposed=links=0;
        if(!period || loads/256%period)return;
        Vector x{};
        for(I i=0;i<8;i++){x[i]=sums[i]/period;sums[i]=0;}
        ++count["pressure_queries"];
        if(due && due>=now){++count["pressure_busy"];return;}
        // Reserve on the same neural datapath as both per-load heads.
        I ready=reserve(head.macs,head.ii,head.latency);
        if(ready==UINT32_MAX){++count["pressure_busy"];return;}
        prior=grant(now);
        next=head.score(x)>=head.cut;
        due=ready+2; // one input reduction and one output register
        ++count["pressure_ready"];
        count["pressure_macs"]+=head.macs;
        count["pressure_open"]+=next;
    }

  private:
    std::ofstream log;
    bool recording=false,prior=false,next=false;
    I loads=0,last=0,blocked=0,pending=0,output=0,sent=0;
    I gaps=0,exposed=0,links=0,due=0;
    std::array<I,8> sums{};
};
} // namespace route
