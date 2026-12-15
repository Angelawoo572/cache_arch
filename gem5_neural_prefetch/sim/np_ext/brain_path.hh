// Commit-time feedback, cached neural decisions and two address generators.
// No predictor sees an offline log or the contents of a line before it returns.
#pragma once
#include "online_path.hh"
#include "../../analysis/bitmap_a.hh"
#include "../../analysis/typed_b.hh"
#include "../../analysis/brain_c.hh"

namespace brain {
using U=uint64_t;
using I=uint32_t;
using Edge=typed_b::Edge;
using Output=brain_c::Output;

class Path final : public online::Interface {
    static constexpr I Queue=8, Lookup=2, Delay=3;
    struct Demand {U seq=0,complete=0; I flags=0,credit=0;};
    struct Prefetch {U line=0; I at=0,source=0;};
    struct Anchor {U seq=0,pc=0; I index=0,at=0;};
    struct Feedback {dist::Update update; I credit;};
    struct Key {
        U pc;
        Edge e;
        bool need;
        // A cached grant cannot transfer to a newly learned sibling.
        std::array<m9::Relation,3> extra{};
        bool matches(const Key &k)const{
            for(I i=0;i<extra.size();i++){
                const auto &a=extra[i], &b=k.extra[i];
                if(a.consumer!=b.consumer || a.base!=b.base || a.bytes!=b.bytes ||
                   a.shift!=b.shift)return false;
            }
            return pc==k.pc && need==k.need && typed_b::Learner::same(e,k.e) &&
                e.stride==k.e.stride && e.distance==k.e.distance;
        }
    };
    struct Cache {Key key; I expiry,at,published; Output decision;};
    struct Work {
        Key key;
        std::array<m9::Relation,4> next{};
        U seq,va;
        I at;
        brain_c::Input x;
        Output y;
        bool scored,local;
    };
    struct Prev {U pc,va;};
    m9::Engine &port;
    bitmap::Head a;
    typed_b::Learner b;
    brain_c::C c;
    std::string router,ttl;
    I depth=0,passive=0,limit=1,minLocal=0,byNeed=0;
    bool runA=false,runB=false;
    dist::Recent recent;
    std::array<dist::Entry,32> bank{};
    std::array<Prev,32> previous{};
    std::array<Demand,256> rob{};
    std::array<Prefetch,128> directory{};
    std::array<Anchor,32> anchors{};
    std::array<Cache,brain_c::Slots> cache{};
    std::deque<Feedback> feedback;
    std::multimap<I,Work> queue;
    std::deque<I> ends;
    std::map<std::string,U> count;
    I ordinal=0,free=0;
    U base=0;

    I time(U now)const{return I(now-base);}
    Demand &lookup(U seq){
        auto &d=rob[seq%rob.size()];
        if(d.seq!=seq){d={};d.seq=seq;}
        return d;
    }
    I reserve(I at,I macs,I ii,I cycles,const char *unit){
        if(!ii)return at+cycles;
        while(!ends.empty() && ends.front()<=at)ends.pop_front();
        if(ends.size()==Queue){++count["mac_drops"];return UINT32_MAX;}
        I start=std::max(free,at);
        free=start+ii;ends.push_back(free);
        count["busy"]+=ii;count["macs"]+=macs;count[unit]+=macs;
        count["mac_wait"]+=start-at;
        count["max_mac_queue"]=std::max<U>(count["max_mac_queue"],ends.size());
        return start+cycles;
    }
    void schedule(I due,const Work &w){
        if(queue.size()>=Queue){++count["decision_drops"];return;}
        queue.emplace(due,w);
        port.wakePlan(base+due);
    }
    static m9::Relation link(const Edge &e){
        return {0,e.consumer,e.base,e.width,e.shift,0};
    }
    void proposeB(I ready,const Work &w){
        const auto &e=w.key.e;
        U target=w.va+int64_t(e.stride)*e.distance;
        if(!e.width || (target&63)+e.width>64){++count["bad_root"];return;}
        std::array<m9::Relation,4> first{};
        first[0]=link(e);
        I n=1;
        for(const auto &r:w.key.extra)if(r.bytes)first[n++]=r;
        if(port.predictList(base+w.at,base+ready+1,w.key.pc,target,w.seq,first,w.next,n)){
            count["authorized_links"]+=n;
            if(n>1)++count["list_plans"];
            ++count["root_plans"];
            ++count[e.shift<0?"bitmap_plans":e.shift?"scaled_plans":"direct_plans"];
            if(w.next[0].consumer)++count["two_link_plans"];
        }
    }
    void proposeA(I now,const Work &w,bool active){
        const auto &z=a.bank;
        U pc=w.key.pc,line=w.va>>6;
        I slot=z.index(pc);
        auto &row=bank[slot];
        if(row.pc!=pc){row={};row.pc=pc;}
        int8_t x[dist::MaxInputs];
        auto &p=previous[slot];
        int64_t step=p.pc==pc?int64_t(w.va-p.va):0;
        p={pc,w.va};
        row.input(z,now,{int16_t(std::clamp<int64_t>(step,-127,127)),
                         int16_t((w.x[3]*12+16)/32)},x);
        I ready=active?reserve(now,a.macs,a.ii,a.latency,"mac_a"):now+a.latency;
        if(ready==UINT32_MAX){++count["a_drops"];return;}
        I head=row.head;
        row.add(z,{line,w.at,ready+5,0,false});
        if(!active)return;
        ++count["a_evaluated"];
        const auto plan=a.predict(x,line,recent);
        if(plan.n>1)++count["multi"];
        if(!plan.n)++count["abstain"];
        for(I i=0;i<plan.n;i++){
            U addr=(line+plan.delta[i])<<6;
            if(!port.predict(base+w.at,base+ready+1,pc,addr,w.seq,false))continue;
            ++count["local_plans"];
            anchors[w.seq%anchors.size()]={w.seq,pc,head,w.at};
        }
    }
    void route(I now,Work &w){
        auto &cell=cache[brain_c::slot(w.key.pc)];
        if(w.scored){
            I life=ttl=="fixed"?c.ttl:w.y.ttl;
            if(ttl!="off" && cell.at<=w.at)
                cell={w.key,w.at+life,w.at,now,w.y};
        }else if(router=="open"){
            w.y={true,bool(w.key.e.consumer),0,0,0,0,0};
        }else if(cell.published<w.at && cell.expiry>=w.at && cell.key.matches(w.key)){
            ++count["reused"];w.y=cell.decision;
        }else{
            I done=reserve(now,c.macs,c.ii,c.latency,"mac_indicator");
            if(done==UINT32_MAX){++count["indicator_drops"];return;}
            ++count["evaluated"];
            w.y=c.score(w.x);w.scored=true;
            schedule(done,w);
            return;
        }
        if(router=="charged"){w.y.a=true;w.y.b=bool(w.key.e.consumer);}
        if(router=="open_b")w.y.b=bool(w.key.e.consumer);
        bool x=w.y.a && w.local,y=w.y.b && runB;
        if(w.local)++count["local_scored"];
        if(w.key.e.consumer)++count["linked_scored"];
        if(w.local && w.key.e.consumer)++count["shared_scored"];
        if(router=="neural"){
            bool qa=w.local && w.y.scoreA>=c.cutA;
            bool qb=w.key.e.consumer && w.y.scoreB>=c.cutB;
            if(qa)++count["pass_a"];
            if(qb)++count["pass_b"];
            if(qa && qb)++count["pass_pair"];
        }
        if(w.key.extra[0].bytes){
            ++count["list_scored"];
            if(y)++count["list_granted"];
        }
        ++count[x?(y?"both":"a_only"):(y?"b_only":"neither")];
        ++count[w.y.timing==0?"none":w.y.timing==1?"near":"far"];
        count["decision_cycles"]+=now-w.at;
        if(y)proposeB(now,w);
        if(x || (runA && passive))proposeA(now,w,x);
    }

  public:
    Path(const std::string &path,m9::Engine &engine):port(engine){
        std::string kind,local,keys,gate;
        int mode;
        I degree,distance,spacing;
        std::ifstream f(path);
        f>>kind>>local>>keys>>gate>>router>>ttl>>mode>>depth>>degree>>distance>>passive>>spacing;
        if(!f || kind!="joint1" || !spacing || !depth || depth>2 || mode<0 || mode>3)
            throw std::runtime_error("invalid joint configuration "+path);
        std::string extension;
        if(f>>extension){
            if(extension!="list1" || !(f>>b.fanout>>limit>>minLocal>>byNeed) ||
               !(b.fanout==1 || b.fanout==2 || b.fanout==4) || !limit ||
               limit>b.fanout || minLocal>8 || byNeed>1)
                throw std::runtime_error("bad list configuration "+path);
        }
        c.load(gate);
        runA=local!="off";runB=keys!="off";
        if(runA){
            a.load(local);
            c.spatialRange(a.bank.hi(a.bank.bins-1));
            if(a.bank.slots!=bank.size())throw std::runtime_error("invalid A bank");
            if(degree==UINT32_MAX){a.counts=true;a.ii=a.macs=0;a.latency=2;a.degree=1;}
            else if(degree)a.degree=degree;
        }
        if(runB){b.load(keys);b.mode=mode;b.distance=distance;}
        port.learnedLimits(spacing,Queue,0);
    }
    void tick(U now) override{
        while(!queue.empty() && base+queue.begin()->first<=now){
            auto w=queue.begin()->second;
            queue.erase(queue.begin());
            route(time(now),w);
        }
        if(!queue.empty())port.wakePlan(base+queue.begin()->first);
    }
    void reset() override{
        count.clear();
        b.queries=b.discards=b.fast=b.full=b.accepted=b.rejected=c.drops=0;
    }
    void complete(U seq,U now) override{lookup(seq).complete=now;}
    void mark(U seq,unsigned bits) override{if(seq)lookup(seq).flags|=bits;}
    void issued(U now,const m9::Request &r) override{
        directory[(r.pa>>6)%directory.size()]={r.pa,time(now),r.source};
        if(r.source!=m9::PointerPlan)recent.push(r.va>>6);
        if(r.source==m9::LocalPlan){
            ++count["local_sent"];
            auto &q=anchors[r.seq%anchors.size()];
            auto &e=bank[a.bank.index(q.pc)];
            if(q.seq==r.seq && e.pc==q.pc && e.saved[q.index].at==q.at){
                auto &s=e.saved[q.index];
                s.handoff=time(now);
                s.guess=int8_t((r.va>>6)-s.line);
                q={};
            }
        }else if(r.source==m9::PointerPlan)++count["roots_sent"];
        else if(r.source==m9::ChildPlan)++count["children_sent"];
    }
    void used(U addr,U seq) override{
        auto &tag=directory[(addr>>6)%directory.size()];
        if(tag.line!=addr || !tag.source || !seq)return;
        auto &d=lookup(seq);d.credit=tag.at;d.flags|=64u<<((addr>>6)&1);
        ++count[tag.source==m9::LocalPlan?"use_local":tag.source==m9::ChildPlan?"use_child":"use_root"];
        tag={};
    }
    void commit(U now,U seq,U pc,U va,U value,unsigned width,U issuedAt) override{
        if(!ordinal)base=now;
        I t=time(now);++ordinal;++count["loads"];
        auto d=lookup(seq);lookup(seq)={};
        I service=d.complete>issuedAt && issuedAt>=base?I(d.complete-issuedAt):0;
        I flags=d.flags&15,frag=(d.flags>>4)&3,rescued=(d.flags>>6)&3;
        if((va>>6)&1){
            frag=((frag&1)<<1)|(frag>>1);
            rescued=((rescued&1)<<1)|(rescued>>1);
        }
        I issue=issuedAt>=base && issuedAt<=now?time(issuedAt):0;
        while(!feedback.empty() && feedback.front().update.published<t){
            auto &f=feedback.front();auto &u=f.update;
            bank[a.bank.index(u.pc)].observe(a.bank,u,f.credit!=0,f.credit);
            feedback.pop_front();
        }
        auto record=[&](I mask,I credit){
            if(!runA || !issue || !mask)return;
            dist::Update u{pc,va>>6,t+Delay,issue,service && issue>service?issue-service:0,
                           uint8_t(mask),{}};
            if(feedback.size()<Queue)feedback.push_back({u,credit});
            else ++count["feedback_overflow"];
        };
        record(frag,0);record(rescued&~frag,d.credit);
        Edge e{};
        typed_b::Learner::Edges choices{};
        if(runB){
            e=b.step(t,ordinal,pc,va,width,value,service,flags,[&](I at,I mac,I ii,I latency){
                return reserve(at,mac,ii,latency,"mac_b");
            });
            if(e.consumer){
                ++count["edges"];
                choices[0]=e;
                if(b.fanout>1){
                    choices=b.alternatives(pc,t,width);
                    // Each permission covers one root. Consult published
                    // consumer histories before adding this producer event.
                    if(byNeed) {
                        unsigned best=0;
                        for(I i=1;i<b.fanout && choices[i].consumer;i++){
                            if(c.consumerNeed(t,choices[i].consumer)>
                               c.consumerNeed(t,choices[best].consumer))best=i;
                        }
                        if(best)std::swap(choices[0],choices[best]);
                    }
                    e=choices[0];
                    if(choices[1].consumer)++count["multi_edges"];
                }
            }
        }
        auto x=c.observe(t,pc,va,width,service,flags,rescued,
                         {e.consumer,e.stride,e.support,e.shift,e.distance});
        // Filter before taking a gate queue slot, including on reuse.
        bool local=runA && width && c.witnesses(pc)>=minLocal;
        if(local)++count["local_eligible"];
        if(local && e.consumer)++count["shared_eligible"];
        if(!e.consumer && !local){++count["bypassed"];return;}
        Work w{{pc,e,bool((flags&3)||rescued)}, {},seq,va,t,x,{},false,local};
        I n=0;
        for(const auto &r:choices){
            if(!r.consumer)break;
            if(r.distance!=e.distance){++count["other_lead"];continue;}
            if(n==limit){++count["capped"];continue;}
            if(n)w.key.extra[n-1]=link(r);
            if(depth==2)w.next[n]=link(b.lookup(r.consumer,t));
            ++n;
        }
        if(n>1)++count["list_eligible"];
        // Serialize additional descriptor reads and charge the need reduction.
        I extra=(n>1?n-1:0)+(byNeed && choices[1].consumer);
        count["extra_lookup_cycles"]+=extra;
        schedule(t+Lookup+extra,w);
    }
    void report(std::map<std::string,U> &fields) override{
        count["list_reads"]=port.stats.list_reads;
        count["list_children"]=port.stats.list_children;
        count["list_duplicates"]=port.stats.list_duplicates;
        count["attention_jobs"]=b.queries;count["link_drops"]=b.discards;
        count["key_bypass"]=b.fast;count["link_full"]=b.full;
        count["chosen"]=b.accepted;count["null"]=b.rejected;count["history_drops"]=c.drops;
        for(auto &[key,n]:count)fields["learned_"+key]=n;
    }
};
} // namespace brain
