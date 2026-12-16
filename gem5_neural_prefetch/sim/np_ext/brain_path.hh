// Commit-time feedback, cached neural decisions and two address generators.
// No predictor sees an offline log or the contents of a line before it returns.
#pragma once
#include "online_path.hh"
#include "../../analysis/bitmap_a.hh"
#include "../../analysis/typed_b.hh"
#include "../../analysis/brain_c.hh"
#include "../../analysis/route_head.hh"
#include "../../analysis/route_attention.hh"
#include "../../analysis/route_position.hh"

namespace brain {
using U=uint64_t;
using I=uint32_t;
using Edge=typed_b::Edge;
using Output=brain_c::Output;

// Cache callbacks identify physical line parity. Convert both ownership and
// handoff time to demand-fragment order when the load commits.
struct Demand {
    U seq=0,complete=0;
    I flags=0,rescued=0,rescuedB=0,legacyCredit=0;
    bool launched=false;
    std::array<I,2> credit{};

    void use(U addr,I source,I at){
        I index=(addr>>6)&1,bit=1u<<index;
        rescued|=bit;
        if(source==m9::LocalPlan)rescuedB&=~bit;
        else rescuedB|=bit;
        credit[index]=legacyCredit=at;
    }
    void align(U va){
        if(!((va>>6)&1))return;
        auto reverse=[](I mask){return ((mask&1)<<1)|((mask&2)>>1);};
        flags=(flags&15)|(reverse(flags>>4)<<4);
        rescued=reverse(rescued);
        rescuedB=reverse(rescuedB);
        std::swap(credit[0],credit[1]);
    }
    template<class Record>
    void repay(I mask,Record record)const{
        // Two fragments issued together need only one queue entry.
        if(mask==3 && credit[0]==credit[1])record(mask,credit[0]);
        else for(I i=0;i<2;i++)if(mask&(1u<<i))record(1u<<i,credit[i]);
    }
};

class Path final : public online::Interface {
    static constexpr I Queue=8, Lookup=2, Delay=3;
    bool separateFeedback=false,suppressA=false;
    ::route::Head localGate,childGate;
    ::route::Probe probe;
    I rootMode=0,childMode=0;
    int localCut=0,childCut=0;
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
    struct Cache {
        Key key; I expiry,at,published; Output decision;
        I leadReady=0;
        uint8_t lead=0;
    };
    position::Head positionA;
    bool reusePosition=false;
    struct Work {
        Key key;
        std::array<m9::Relation,4> next{};
        U seq,va;
        I at;
        brain_c::Input x;
        Output y;
        bool scored,local;
        ::route::Vector evidence{};
        std::array<::route::Vector,4> edge{};
        bool localOnly=false,launched=false;
    };
    struct Prev {U pc,va;};
    m9::Engine &port;
    bitmap::Head a;
    // Temporal rows are provisioned only for an attention experiment. One
    // PC tag protects both its distance state and its oldest-first snapshots.
    route_attention::Head temporal;
    std::array<std::array<int8_t,route_attention::Head::Inputs*
                               route_attention::Head::MaxSteps>,32> snapshot{};
    bool attentionA=false,earlyReturn=false;
    U nextReturn=0;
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
    // A can choose the producer element. The root grant, learned relation and
    // child transform stay intact. Never use the predicted lead to form a grant.
    I position(const Work &w,I &ready){
        const auto &e=w.key.e;
        if(!positionA.n || e.shift<=0)return e.distance;
        ++count["pos_queries"];
        auto &cell=cache[brain_c::slot(w.key.pc)];
        const bool matched=reusePosition && cell.key.matches(w.key) &&
            (w.scored ? cell.at==w.at && cell.published==ready :
                        cell.published<w.at && cell.expiry>=w.at);
        I lead=e.distance;
        if(matched && cell.leadReady){
            if(cell.leadReady<w.at){
                lead=cell.lead;
                ++count["pos_reused"];
            }else{
                // The issuer can start the original plan before an older
                // prediction is visible. Do not peek into the pipeline.
                ++count["pos_pending"];++count["pos_fallback"];
            }
        }else{
            I done=reserve(ready,positionA.macs,positionA.ii,
                           positionA.latency+(positionA.macs?2:0),"mac_a");
            if(done==UINT32_MAX){
                ++count["pos_fallback"];
            }else{
                lead=positionA.choose(w.edge[0],w.va,e.stride);
                ++count["pos_fresh"];
                count["pos_macs"]+=positionA.macs;
                count["pos_cycles"]+=done-ready;
                ready=done;
                if(matched){cell.leadReady=done;cell.lead=lead;}
            }
        }
        count["pos_steps"]+=lead;
        if(lead!=e.distance)++count["pos_shift"];
        return lead;
    }
    bool proposeB(I ready,const Work &w){
        const auto &e=w.key.e;
        U target=w.va+int64_t(e.stride)*position(w,ready);
        if(!e.width || (target&63)+e.width>64){++count["bad_root"];return false;}
        std::array<m9::Relation,4> first{};
        first[0]=link(e);
        I n=1;
        for(const auto &r:w.key.extra)if(r.bytes)first[n++]=r;
        // Score children during the shared read. The engine waits for
        // both the field and the mask before consuming the result.
        if(n>1 && childMode){
            for(I i=0;i<n;i++){
                auto &r=first[i];
                ++count["child_queries"];
                if(childMode==1){
                    r.drop=w.edge[i][10]<childCut;
                    r.decision=base+ready+1;
                }else{
                    auto done=reserve(ready,childGate.macs,childGate.ii,childGate.latency,"mac_indicator");
                    if(done==UINT32_MAX){
                        ++count["child_busy"];
                        continue; // No room for a new decision. Keep the root grant.
                    }
                    count["child_macs"]+=childGate.macs;
                    r.decision=base+done;
                    // Mode 3 pays identical cost while keeping every child.
                    r.drop=childMode==2 && childGate.score(w.edge[i])<childCut;
                }
                if(r.drop)++count["child_denied"];
            }
        }
        if(port.predictList(base+w.at,base+ready+1,w.key.pc,target,w.seq,first,w.next,n)){
            count["authorized_links"]+=n;
            if(n>1)++count["list_plans"];
            ++count["root_plans"];
            ++count[e.shift<0?"bitmap_plans":e.shift?"scaled_plans":"direct_plans"];
            if(w.next[0].consumer)++count["two_link_plans"];
            return true;
        }
        return false;
    }
    void proposeA(I now,const Work &w,bool active){
        const auto &z=a.bank;
        U pc=w.key.pc,line=w.va>>6;
        I slot=z.index(pc);
        auto &row=bank[slot];
        if(row.pc!=pc){row={};row.pc=pc;if(attentionA)snapshot[slot].fill(0);}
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
        bitmap::Plan plan;
        if(attentionA){
            auto &h=snapshot[slot];
            if(active)plan=a.select(temporal.score(x,h.data()),line,recent);
            // Read before write. Only past, resolved anchors can be keys.
            if(temporal.steps){
                constexpr auto dim=route_attention::Head::Inputs;
                auto end=h.begin()+dim*temporal.steps;
                std::move(h.begin()+dim,end,h.begin());
                std::copy_n(x,dim,end-dim);
                ++count["temporal_writes"];
            }
        }else if(active)plan=a.predict(x,line,recent);
        if(!active)return;
        ++count["a_evaluated"];
        if(plan.n>1)++count["multi"];
        if(!plan.n)++count["abstain"];
        count["a_candidates"]+=plan.n;
        if(suppressA){
            count["a_suppressed"]+=plan.n;
            return;
        }
        for(I i=0;i<plan.n;i++){
            U addr=(line+plan.delta[i])<<6;
            if(!port.predict(base+w.at,base+ready+1,pc,addr,w.seq,false))continue;
            ++count["local_plans"];
            anchors[w.seq%anchors.size()]={w.seq,pc,head,w.at};
        }
    }
    void route(I now,Work &w){
        if(w.localOnly){
            // Modes 2..4 hold the entire decision until the score is visible.
            // A rejected query can still provide a timing anchor. There is no
            // speculative CNN execution, address proposal or success credit.
            if(passive>=2 && !w.y.a){
                ++count["declines_ready"];
                if(passive==2 || (passive==3 && !w.evidence[11])){
                    ++count["observed_declines"];
                    proposeA(now,w,false);
                }
                return;
            }
            count["local_gate_delay"]+=now-w.at;
            ++count["local_ready"];
            proposeA(now,w,true);
            return;
        }
        auto &cell=cache[brain_c::slot(w.key.pc)];
        if(localGate.h && !w.key.e.consumer){
            // No root. The local gate replaces the legacy six-output MLP.
            w.y={};
        }else if(w.scored){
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
        I localDone=now;
        if(localGate.h && w.local){
            ++count["local_queries"];
            localDone=reserve(now,localGate.macs,localGate.ii,localGate.latency,"mac_indicator");
            if(localDone==UINT32_MAX){
                ++count["local_gate_busy"];x=false;
            }else{
                count["local_gate_macs"]+=localGate.macs;
                x=localGate.score(w.evidence)>=localCut;
            }
        }
        if(w.local)++count["local_scored"];
        if(w.key.e.consumer)++count["linked_scored"];
        if(w.local && w.key.e.consumer)++count["shared_scored"];
        if(router=="neural"){
            bool qa=localGate.h?x:w.local && w.y.scoreA>=c.cutA;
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
        if(y && !w.launched)proposeB(now,w);
        if(w.launched)++count[y?"return_skip":"return_disagree"];
        if(localGate.h && w.local && (x || (passive>=2 && localDone!=UINT32_MAX))){
            w.localOnly=true;
            w.y.a=x;
            schedule(localDone,w);
        }else if(x || (runA && passive==1))proposeA(now,w,x);
    }

  public:
    Path(const std::string &path,m9::Engine &engine):port(engine){
        std::string kind,local,keys,gate;
        int mode;
        I degree,distance,spacing,packets=Queue;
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
        if(f>>extension){
            std::string aFile,bFile,output;
            I step=0;
            if(extension!="route1" || !(f>>separateFeedback>>suppressA>>rootMode>>childMode
                >>aFile>>localCut>>bFile>>childCut>>output>>step) || rootMode>1 || childMode>3)
                throw std::runtime_error("invalid routing policy "+path);
            if(aFile!="off")localGate.load(aFile);
            if(childMode>=2)childGate.load(bFile);
            if(step)probe.open(output,step);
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
        while(f>>extension){
            if(extension=="packets1"){
                // Only the engine output FIFO changes in the capacity control.
                if(!(f>>packets) || !packets || packets>port.packetCapacity())
                    throw std::runtime_error("invalid packet capacity "+path);
                continue;
            }
            if(extension=="position1"){
                std::string image;
                if(!runB || !rootMode || childMode || earlyReturn || router!="neural" ||
                   ttl!="fixed" || !(f>>image>>reusePosition))
                    throw std::runtime_error("invalid producer position policy "+path);
                positionA.load(image);
                continue;
            }
            if(extension=="return1"){
                if((positionA.n && !reusePosition) || keys=="off" || childMode ||
                   byNeed || router!="neural" || ttl!="fixed")
                    throw std::runtime_error("early read requires a cached neural root decision");
                earlyReturn=true;
                continue;
            }
            std::string model,timing;
            if(!runA || extension!="temporal1" || !(f>>model>>a.degree>>a.cut>>timing) ||
               !a.degree || a.degree>4 || a.bank.bins!=route_attention::Head::Bins)
                throw std::runtime_error("invalid temporal configuration "+path);
            temporal.load(model);
            auto charged=temporal;
            if(timing!="self")charged.load(timing);
            a.macs=charged.macs;a.ii=charged.ii;a.latency=charged.latency;
            attentionA=true;
        }
        if(runB){b.load(keys);b.mode=mode;b.distance=distance;}
        port.learnedLimits(spacing,packets,0);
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
        count.clear();probe.enabled=probe.stride!=0;probe.index=0;
        b.queries=b.discards=b.fast=b.full=b.accepted=b.rejected=c.drops=0;
    }
    void complete(U seq,U now) override{lookup(seq).complete=now;}
    // A completed load may reuse a published neural grant. Never train on
    // a speculative event. The learner, local anchors and gate histories are
    // updated in program order at commit even if this read succeeds.
    void returned(U now,U seq,U pc,U va,unsigned width) override{
        if(!earlyReturn || !ordinal || !width || (va&63)+width>64)return;
        ++count["return_events"];
        auto &d=lookup(seq);
        if(d.launched)return;
        // One extra read port for the grant tags, stream and relation tables.
        // Completion collisions fall back to the regular commit path.
        if(now<nextReturn){++count["return_busy"];return;}
        nextReturn=now+1;
        const I t=time(now);
        const auto &saved=cache[brain_c::slot(pc)];
        if(saved.key.pc!=pc || !saved.decision.b || saved.published>=t ||
           saved.expiry<t || saved.key.e.width!=width)return;
        ++count["return_lookup"];
        const auto edges=b.alternatives(pc,t,width);
        if(!edges[0].consumer)return;
        Work w{{pc,edges[0],bool((d.flags&3)||d.rescued)}, {},seq,va,t,{}, {},false,false};
        I n=0;
        for(const auto &e:edges){
            if(!e.consumer || n==limit)break;
            if(e.distance!=edges[0].distance)continue;
            if(n)w.key.extra[n-1]=link(e);
            if(depth==2)w.next[n]=link(b.lookup(e.consumer,t));
            ++n;
        }
        if(!saved.key.matches(w.key))return;
        // A completion can reuse an older A position only. No new scoring,
        // stream updates or lookup of unpublished leads on this path.
        if(positionA.n && w.key.e.shift>0){
            if(!saved.leadReady || saved.leadReady>=t){
                ++count["return_wait_position"];return;
            }
            ++count["return_position"];
        }
        // Use the existing job queue for the pending read. The expiry applies
        // at lookup. A cache or relation replacement cannot change this job.
        I ready=t+Lookup+n-1;
        if(proposeB(ready,w)){
            d.launched=true;
            ++count["return_plans"];
        }
    }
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
        lookup(seq).use(addr,tag.source,tag.at);
        ++count[tag.source==m9::LocalPlan?"use_local":tag.source==m9::ChildPlan?"use_child":"use_root"];
        tag={};
    }
    void commit(U now,U seq,U pc,U va,U value,unsigned width,U issuedAt) override{
        if(!ordinal)base=now;
        I t=time(now);++ordinal;++count["loads"];
        auto d=lookup(seq);lookup(seq)={};
        I service=d.complete>issuedAt && issuedAt>=base?I(d.complete-issuedAt):0;
        d.align(va);
        I flags=d.flags&15,frag=(d.flags>>4)&3,rescued=d.rescued,rescuedB=d.rescuedB;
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
        // Actual L2 gaps remain evidence even if a prefetch hit in the LLC.
        // Only the synthetic positive feedback depends on who supplied it.
        record(frag,0);
        I paid=rescued&~frag;
        if(paid){
            count["rescue_a"]+=__builtin_popcount(paid&~rescuedB);
            count["rescue_b"]+=__builtin_popcount(paid&rescuedB);
            if(runA && separateFeedback)
                count["rescue_b_filtered"]+=__builtin_popcount(paid&rescuedB);
            if(separateFeedback)d.repay(paid&~rescuedB,record);
            else record(paid,d.legacyCredit);
        }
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
                         {e.consumer,e.stride,e.support,e.shift,e.distance},rescuedB);
        const bool sample=probe.clock(t,issue,service);
        // Filter before taking a gate queue slot, including on reuse.
        bool local=runA && width && c.witnesses(pc)>=minLocal;
        if(local)++count["local_eligible"];
        if(local && e.consumer)++count["shared_eligible"];
        if(!e.consumer && !local){++count["bypassed"];return;}
        Work w{{pc,e,bool((flags&3)||rescued)}, {},seq,va,t,x,{},false,local};
        w.launched=d.launched;
        I n=0;
        for(const auto &r:choices){
            if(!r.consumer)break;
            if(r.distance!=e.distance){++count["other_lead"];continue;}
            if(n==limit){++count["capped"];continue;}
            if(rootMode || childMode || sample){
                w.edge[n]=::route::child(x,r,c,t);
                if(rootMode)w.x[26]=std::max(w.x[26],w.edge[n][10]);
                if(sample){
                    ::route::Candidate q{};
                    q.consumer=r.consumer;q.base=r.base;
                    q.root=va+int64_t(r.stride)*r.distance;
                    q.x=w.edge[n];q.width=r.width;q.shift=r.shift;
                    q.lane=n+1;q.fanout=choices[1].consumer?2:1;
                    probe.put(q);
                }
            }
            if(n)w.key.extra[n-1]=link(r);
            if(depth==2)w.next[n]=link(b.lookup(r.consumer,t));
            ++n;
        }
        if(local && (sample || localGate.h)){
            auto &z=a.bank;
            auto slot=z.index(pc);
            auto &row=bank[slot];
            auto &p=previous[slot];
            auto step=p.pc==pc?int64_t(va-p.va):0;
            int8_t fields[dist::MaxInputs]{};
            int peak=0,active=0;
            if(row.pc==pc){
                row.input(z,t,{int16_t(std::clamp<int64_t>(step,-127,127)),
                              int16_t((x[3]*12+16)/32)},fields);
                for(I i=0;i<z.bins;i++){
                    peak=std::max(peak,int(row.mass[i]));
                    active+=row.mass[i]!=0;
                }
            }
            w.evidence={x[1],x[2],x[3],x[4],x[5],x[6],x[7],x[8],x[9],
                int8_t(c.linkedUses(pc)*4),int8_t(c.witnesses(pc)*4),
                int8_t(brain_c::lg(peak)),int8_t(brain_c::scale(active,z.bins)),
                int8_t((fields[z.bins]+2)/4),int8_t(std::clamp<int64_t>(step,-127,127)/4),x[0]};
            if(sample){
                // A non-issuing read of the excluded algorithm's frozen model.
                // Evaluate even a denied query. Never allocate a shadow anchor.
                fields[z.bins+1]=std::clamp<int64_t>(step,-127,127);
                fields[z.bins+2]=(127*((x[3]*12+16)/32)+6)/12;
                auto plan=a.predict(fields,va>>6,recent);
                ::route::Candidate q{};q.consumer=pc;q.x=w.evidence;
                for(I i=0;i<plan.n;i++)q.delta[i]=plan.delta[i];
                probe.put(q);
            }
        }
        if(n>1)++count["list_eligible"];
        // Serialize additional descriptor reads and charge the need reduction.
        I extra=(n>1?n-1:0)+(byNeed && choices[1].consumer);
        if(n>1 && rootMode)++extra;
        if(local && localGate.h)++extra; // Extra A bank read and reduction.
        count["extra_lookup_cycles"]+=extra;
        schedule(t+Lookup+extra,w);
    }
    void report(std::map<std::string,U> &fields) override{
        probe.finish();
        port.stats.overlap(count);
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
