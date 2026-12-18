// Fixed-weight online inference. No demand trace, graph image or oracle.
#pragma once
#include "m9_engine.hh"
#include "../../analysis/b_indicator.hh"
#include "../../analysis/path_admission.hh"
#include "../../analysis/discover_stream.hh"
#include "../../analysis/distance_core.hh"
#include "../../analysis/stream_a.hh"
#include <fstream>
#include <map>
#include <string>
#include <memory>

namespace online {
using U=uint64_t;
using I=uint32_t;
struct Model {
    std::string indicator,local,keys;
    dist::Shape bank{};
    int cutoff=0;
    I latency=0,ii=0,macs=0,step=0,support=0,beta=0,shift=0,delay=0;
    I indicatorMac=0,indicatorII=0,indicatorDelay=0,queue=0,limit=0;
    paths::Test a,b;
    explicit Model(const std::string &path){
        std::ifstream in(path);
        std::string version;
        in>>version>>indicator>>local>>keys;
        in>>bank.bins>>bank.width>>bank.stride>>bank.depth>>bank.decay>>bank.slots>>bank.horizon;
        in>>cutoff>>latency>>ii>>macs>>step>>support>>beta>>shift>>delay;
        in>>indicatorMac>>indicatorII>>indicatorDelay>>queue>>limit;
        in>>a.utility>>a.risk>>b.utility>>b.risk;
        if(!in || version!="online1" || bank.slots!=32 || !queue || !step ||
           ii>latency || indicatorII>indicatorDelay)
            throw std::runtime_error("invalid online prefetch configuration "+path);
        bank.check();
    }
};

struct Interface {
    virtual ~Interface()=default;
    virtual void tick(U)=0;
    virtual void reset()=0;
    virtual void demand(U,U,U,U,unsigned,bool) {}
    virtual void request(U now,U seq,U pc,U va,U,unsigned bytes,bool miss){
        demand(now,seq,pc,va,bytes,miss);
    }
    virtual bool relayAt(unsigned) const {return false;}
    virtual void response(U,U,const uint8_t*,U,unsigned) {}
    virtual void complete(U,U)=0;
    virtual void returned(U,U,U,U,unsigned) {}
    virtual bool watchesComparisons() const {return false;}
    virtual void observeInteger(U,unsigned,U,bool) {}
    virtual void observeComparison(U,U,unsigned,unsigned) {}
    virtual void retired(U) {}
    virtual void pressureSample(bool) {}
    virtual void mark(U,unsigned)=0;
    virtual void issued(U,const m9::Request &)=0;
    virtual void used(U,U)=0;
    virtual void commit(U,U,U,U,U,unsigned,U)=0;
    virtual void report(std::map<std::string,U>&)=0;
};

class Path final : public Interface {
    struct Demand {U seq=0,complete=0; unsigned flags=0; I credit=0;};
    struct Prefetch {U line=0;I handoff=0,source=0;};
    struct Decision {
        U seq,pc,va;
        I ordinal,at,ready,service,flags,interval;
        int step,stride,displacement;
        indicator::Score score;
    };
    struct Feedback {dist::Update update;I credit;};
    struct Anchor {U seq=0,pc=0;I index=0,at=0;int distance=0;};
    Model cfg;
    m9::Engine &port;
    std::unique_ptr<indicator::Frozen> gate;
    StreamA a;
    discover::Sim discoverer;
    dist::Recent recent;
    std::deque<Decision> decisions;
    std::array<dist::Entry,32> bank{};
    std::array<Demand,256> rob{};
    std::array<Prefetch,128> directory{};
    std::array<Anchor,32> anchors{};
    std::deque<Feedback> feedback;
    I ordinal=0;
    U base=0;
    std::map<std::string,U> counters;
    I time(U now)const{return I(now-base);}
    I logTime(U t)const{return 31-__builtin_clz(unsigned(std::min<U>(t,4095)+1));}
    Demand &lookup(U seq){
        auto &d=rob[seq%rob.size()];
        if(d.seq!=seq){d={};d.seq=seq;}
        return d;
    }
    // All three consumers use the same 32 lanes. A decision can drop before
    // inference. No space is reserved in the address issuer until it passes.
    I reserve(I at,I start,I ii,I cycles,I mac){
        auto &c=discoverer.clk;
        if(!c.reserve(at)){++counters["mac_drops"];return UINT32_MAX;}
        c.free=std::max(c.free,start)+ii;c.mac+=mac;c.busy+=ii;c.close();
        return c.free+cycles-ii;
    }
    void evaluate(Decision q,I pad){
        q.ready=reserve(q.at,q.at+pad+2,cfg.indicatorII,cfg.indicatorDelay,cfg.indicatorMac);
        if(q.ready==UINT32_MAX)return;
        if(decisions.size()>=cfg.queue){++counters["decision_drops"];return;}
        ++counters[q.stride?"b_evaluated":"a_evaluated"];
        decisions.push_back(q);
        port.wakePlan(base+q.ready);
    }
    void proposeB(const Decision &e){
        U va=e.va;
        U addr=va+int64_t(e.stride)*cfg.step;
        if(addr%8 || addr<4096 || addr>=(U(1)<<47))return;
        if(port.predict(base+e.at,base+e.ready+1,e.pc,addr,e.seq,true,e.displacement))
            ++counters["root_plans"];
    }
    void proposeA(const Decision &q){
        const auto &z=cfg.bank;
        U pc=q.pc,va=q.va,seq=q.seq;
        I t=q.at,flags=q.flags,interval=q.interval,service=q.service;
        int step=q.step;
        auto &row=bank[z.index(pc)];
        if(!row.n || row.pc!=pc){row={};row.pc=pc;}
        int8_t x[dist::MaxInputs];
        row.input(z,t,{int16_t(std::clamp(step,-127,127)),int16_t(logTime(service))},x);
        I ready=q.ready;
        int d=0;
        if(cfg.local=="counts"){
            I i=std::max_element(x,x+z.bins)-x;
            if(x[i] && x[z.bins]>=cfg.cutoff)d=recent.choose(z,va>>6,i);
            ++ready;
        }else{
            ready=reserve(q.ready,ready,cfg.ii,cfg.latency,cfg.macs);
            a.set_context(bool(flags&3),bool(flags&2),interval);
            auto [choice,margin]=a.query(x,z.index(pc),!row.n,q.ready,ready!=UINT32_MAX);
            a.publish_at(ready);
            if(ready!=UINT32_MAX && margin>=cfg.cutoff)d=recent.choose(z,va>>6,choice);
        }
        I head=row.head;
        row.add(z,{va>>6,t,ready==UINT32_MAX?ready:ready+5,0,false});
        if(!d)return;
        U line=(va>>6)+d;
        if(port.predict(base+t,base+ready+1,pc,line<<6,seq,false)){
            ++counters["local_plans"];
            anchors[seq%anchors.size()]={seq,pc,head,t,d};

        }
    }
  public:
    Path(const std::string &path,m9::Engine &engine):cfg(path),port(engine){
        std::ifstream weights(cfg.indicator);
        gate=std::make_unique<indicator::Frozen>(weights,cfg.shift,cfg.delay);
        if(cfg.local!="off" && cfg.local!="counts")a.load(cfg.local);
        if(cfg.keys!="off"){
            discoverer.net.load(cfg.keys);
            discoverer.history=discoverer.net.h;
            discoverer.support=cfg.support;discoverer.beta=cfg.beta;
        }
        port.learnedLimits(cfg.indicatorII,cfg.queue,cfg.limit);
    }
    void tick(U now){
        while(!decisions.empty() && base+decisions.front().ready<=now){
            auto q=decisions.front();decisions.pop_front();
            bool b=q.stride!=0;
            auto permit=paths::authorize(b?cfg.b:cfg.a,q.score,q.ordinal,q.ready);
            if(!permit.valid(q.ordinal,time(now)))continue;
            ++counters[b?"b_allowed":"a_allowed"];
            if(b)proposeB(q);
            else proposeA(q);
        }
        if(!decisions.empty())port.wakePlan(base+decisions.front().ready);
    }
    void reset(){
        counters.clear();
        discoverer.clk.mac=discoverer.clk.busy=discoverer.clk.blocked=0;
        discoverer.m.discard=gate->drops=a.drops=0;
    }
    void complete(U seq,U now){lookup(seq).complete=now;}
    void mark(U seq,unsigned bits){if(seq)lookup(seq).flags|=bits;}
    void issued(U now,const m9::Request &r){
        auto &tag=directory[(r.pa>>6)%directory.size()];
        tag={r.pa,time(now),r.source};
        if(r.source!=m9::PointerPlan)recent.push(r.va>>6);
        if(r.source==m9::LocalPlan){
            ++counters["local_sent"];
            auto &q=anchors[r.seq%anchors.size()];
            auto &e=bank[cfg.bank.index(q.pc)];
            if(q.seq==r.seq && e.pc==q.pc && e.saved[q.index].at==q.at){
                e.saved[q.index].handoff=time(now);
                e.saved[q.index].guess=q.distance;
            }
        }else if(r.source==m9::PointerPlan)++counters["roots_sent"];
        else if(r.source==m9::ChildPlan)++counters["children_sent"];
    }
    void used(U addr,U seq){
        auto &tag=directory[(addr>>6)%directory.size()];
        if(tag.line!=addr || !tag.source || !seq)return;
        auto &d=lookup(seq);d.credit=tag.handoff;d.flags|=64u<<((addr>>6)&1);
        ++counters[tag.source==m9::LocalPlan?"use_local":tag.source==m9::ChildPlan?"use_child":"use_root"];
        tag={};
    }
    void commit(U now,U seq,U pc,U va,U value,unsigned width,U issuedAt){
        if(!ordinal)base=now;
        I t=time(now);++ordinal;
        auto &d=lookup(seq);
        I service=d.complete>issuedAt && issuedAt>=base?I(d.complete-issuedAt):0;
        unsigned flags=d.flags&15;
        unsigned frag=(d.flags>>4)&3;
        unsigned rescued=(d.flags>>6)&3;
        if((va>>6)&1){
            frag=((frag&1)<<1)|(frag>>1);
            rescued=((rescued&1)<<1)|(rescued>>1);
        }
        I issue=issuedAt>=base && issuedAt<=now?time(issuedAt):0;
        while(!feedback.empty() && feedback.front().update.published<t){
            auto &f=feedback.front();auto &u=f.update;
            bank[cfg.bank.index(u.pc)].observe(cfg.bank,u,f.credit!=0,f.credit);
            feedback.pop_front();
        }
        auto record=[&](unsigned mask,I credit){
            if(!issue || !mask)return;
            dist::Update u{pc,va>>6,t+cfg.delay,issue,service && issue>service?issue-service:0,
                           uint8_t(mask),{}};
            if(feedback.size()<cfg.queue)feedback.push_back({u,credit});
            else ++counters["feedback_overflow"];
        };
        record(frag,0);
        record(rescued&~frag,d.credit);
        I links=0;
        if(cfg.keys!="off"){
            study::Load x{pc,va,0,value,width,issue,t,service,0,flags};
            discoverer.step(x,ordinal,t,1);
            for(auto &r:discoverer.m.table.rows)
                links+=r.cons==pc && r.support>=int(cfg.support);
            auto &v=discoverer.m.edges;
            if(!v.empty()){
                auto e=v.back();v.clear();
                auto score=gate->producer(t,e.consumer,va,width,service);
                evaluate({seq,e.consumer,va,ordinal,t,0,service,0,0,0,e.stride,
                          e.displacement,score},e.pad);
            }
        }
        auto local=gate->commit(t,pc,va,width,service,links,flags);
        if(cfg.local!="off" && width){
            auto [step,interval]=gate->context(pc,va);
            evaluate({seq,pc,va,ordinal,t,0,service,flags,interval,step,0,0,local},0);
        }
        d={};
    }
    void report(std::map<std::string,U> &fields){
        counters["macs"]=discoverer.clk.mac;counters["busy"]=discoverer.clk.busy;
        counters["queue_drops"]=discoverer.clk.blocked;
        counters["link_drops"]=discoverer.m.discard;
        counters["history_drops"]=gate->drops;counters["a_write_drops"]=a.drops;
        for(auto &[key,n]:counters)fields["learned_"+key]=n;
    }
};
} // namespace online
