// Commit-time feedback, cached neural decisions and two address generators.
// No predictor sees an offline log or the contents of a line before it returns.
#pragma once
#include "online_path.hh"
#include "query_path.hh"
#include "bst_path.hh"
#include "tline_path.hh"
#include "../../analysis/bitmap_a.hh"
#include "../../analysis/typed_b.hh"
#include "../../analysis/brain_c.hh"
#include "../../analysis/route_head.hh"
#include "../../analysis/route_pressure.hh"
#include "../../analysis/route_attention.hh"
#include "../../analysis/route_position.hh"
#include "../../analysis/dual_plan.hh"
#include "../../analysis/path_memory.hh"
#include "../../analysis/relay.hh"
#include "../../analysis/retain_models.hh"
#include "../../analysis/retain_memo.hh"
#include <cstring>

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
    bool bypassLocal=false,bypassRoot=false;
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
        uint8_t lead=0,secondLead=0;
    };
    position::Head positionA;
    dual::Plan decoder;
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
        bool localOnly=false,launched=false,secondFirst=false;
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
    // These controls intervene downstream of the frozen neural scores.
    bool timingStudy=false;
    I scaledSteps=0,order=0,slackQuarters=0,outputCapacity=Queue;
    U previousRetire=0;
    ::route::Pressure pressure;
    I prefilter=0;
    bool unpaced=false,overlapMux=false;
    bool slack(I now)const{
        if(pressure.trained())return pressure.grant(now);
        return slackQuarters && 4*port.pendingJobs()<slackQuarters*m9::Engine::jobCapacity() &&
               4*port.occupancy()<slackQuarters*outputCapacity;
    }
    bool earlier(const Edge &primary,const Edge &sibling)const{
        if(order==2)return true;
        if(order==3)return sibling.lag<primary.lag;
        if(order==4)return c.exposure(sibling.consumer)>c.exposure(primary.consumer);
        return false;
    }
    U nextReturn=0;
    typed_b::Learner b;
    brain_c::C c;
    std::string router,ttl;
    I depth=0,passive=0,limit=1,minLocal=0,byNeed=0;
    bool runA=false,runB=false;
    successor::Model jump;
    qwalk::Walker query;
    cmpwalk::Walker cmp;
    tline::Path timeline;
    unsigned walkPriority=0;
    bool occupied(U now)const{
        if(!walkPriority)return false;
        unsigned n=0;
        for(const auto &w:query.walks)
            n+=w.until && w.until>=now;
        return n>=walkPriority;
    }
    auto queryEngine(){
        return [this](U now,unsigned mac,unsigned cycles,bool gate)->U{
            I done=reserve(time(now),mac,cycles,cycles,gate?"mac_indicator":"mac_a");
            return done==UINT32_MAX?U(0):base+done;
        };
    }
    pathmem::Memory paths;
    relay::Relay field;
    retain::Memo memo;
    retain::Scorer encoder;
    unsigned gateLayout=0;
    successor::Input gateInput(const pathmem::Snapshot &q)const{
        auto x=q.features[0];
        if(gateLayout){
            // Historical spacing, same-page and displacement of first hop.
            x[6]=x[11];x[7]=x[12];x[8]=x[13];
        }
        return x;
    }
    bool skipFork=false, directHitOnly=false;
    struct Jump {
        U at,seq,pc,va;
        pathmem::Snapshot path;
        int follow=0;
        enum { LookupDone, GateDone, RankDone } stage=LookupDone;
    };
    std::multimap<U,Jump> jumping;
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
        if(queue.size()+jumping.size()>=Queue){++count["decision_drops"];return;}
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
        if(scaledSteps && e.shift>0)return scaledSteps;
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
    // Only the optional position decoder is two-wide. Fixed leads
    // use every matching sibling in the key, up to the configured limit.
    I consumers(const Key &k) const {
        return k.extra[0].bytes && k.extra[0].shift>0 ? 2 : 1;
    }
    bool decode(const Key &k)const{
        return decoder.net.n && k.e.shift>0 && (!decoder.pairsOnly || consumers(k)==2);
    }
    dual::Plan::Pick positions(const Work &w,I &ready){
        const I n=consumers(w.key),d=w.key.e.distance;
        auto &cell=cache[brain_c::slot(w.key.pc)];
        const bool matched=cell.key.matches(w.key) &&
            (w.scored ? cell.at==w.at && cell.published==ready :
                        cell.published<w.at && cell.expiry>=w.at);
        ++count["dual_queries"];
        if(matched && cell.leadReady){
            if(cell.leadReady<w.at){
                ++count["dual_reused"];
                return {cell.lead,cell.secondLead,false};
            }
            ++count["dual_pending"];
            return {d,d,false};
        }
        // This branch is reached only on commit. Completion is restricted
        // below to a published lead with the same sibling descriptors.
        const auto cost=decoder.costs[n-1];
        I done=reserve(ready,cost.macs,cost.ii,cost.latency,"mac_a");
        if(done==UINT32_MAX){
            ++count["dual_busy"];
            return {d,d,false};
        }
        auto pick=decoder.select(w.edge,n);
        ++count[n==1?"dual_single":"dual_pair"];
        count["dual_disagree"]+=pick.disagree;
        count["dual_delay"]+=done-ready;
        count["dual_macs"]+=cost.macs;
        ready=done;
        if(matched){
            cell.leadReady=ready;
            cell.lead=pick.left;
            cell.secondLead=pick.right;
        }
        return pick;
    }
    bool proposeB(I ready,const Work &w){
        I lead=0;
        if(decode(w.key)){
            const auto pick=positions(w,ready);
            lead=pick.left;
            count["dual_distance"]+=lead;
            if(pick.left!=pick.right){
                // Distinct elements require two lookups even on the same
                // cache line. Both contend for the original issuer.
                ++count["dual_split"];
                Work left=w,right=w;
                left.key.extra={};right.key.extra={};
                auto r=w.key.extra[0];
                right.key.e.consumer=r.consumer;
                right.key.e.base=r.base;
                right.key.e.shift=r.shift;
                right.key.e.width=r.bytes;
                right.next[0]=w.next[1];
                bool sent=issueB(ready,left,pick.left);
                bool other=issueB(ready+1,right,pick.right);
                count["dual_second"]+=other;
                return sent || other;
            }
        }else lead=position(w,ready);
        return issueB(ready,w,lead);
    }
    bool issueB(I ready,const Work &w,I lead){
        const auto &e=w.key.e;
        U target=w.va+int64_t(e.stride)*lead;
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
                auto done=reserve(ready,childGate.macs,childGate.ii,childGate.latency,"mac_indicator");
                if(done==UINT32_MAX){
                    ++count["child_busy"];
                    continue; // No room for a new decision. Keep the root grant.
                }
                count["child_macs"]+=childGate.macs;
                r.decision=base+done;
                // Mode 3 pays identical cost while keeping every child.
                r.drop=childMode==2 && childGate.score(w.edge[i])<childCut;
                if(r.drop)++count["child_denied"];
            }
        }
        auto next=w.next;
        if(order && n==2){
            // The gate and tag retain their original primary. Reorder the
            // complete chains only after they have both been authorized.
            ++count["sched_pair"];
            // A root does not depend on sibling order. A pipelined comparator
            // can finish in parallel with its translation, before expansion.
            if(!overlapMux)++ready;
            if(w.secondFirst){
                std::swap(first[0],first[1]);std::swap(next[0],next[1]);
                ++count["sched_reversed"];
            }
        }
        if(port.predictList(base+w.at,base+ready+1,w.key.pc,target,w.seq,first,next,n)){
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
        auto publish=[&](){
            I life=ttl=="fixed"?c.ttl:w.y.ttl;
            if(ttl!="off" && cell.at<=w.at){
                cell={w.key,w.at+life,w.at,now,w.y};
                if(bypassRoot)++count["bypass_publish"];
            }
        };
        if((localGate.h || bypassLocal || bypassRoot) && !w.key.e.consumer){
            // No root. Local admission is handled below.
            w.y={};
        }else if(w.scored){
            publish();
        }else if(router=="open"){
            w.y={true,bool(w.key.e.consumer),0,0,0,0,0};
        }else if(cell.published<w.at && cell.expiry>=w.at && cell.key.matches(w.key)){
            ++count["reused"];w.y=cell.decision;
        }else if(bypassRoot){
            // Publish only after the commit-side descriptor lookup. A return
            // still needs an older, live tag with the same stride and siblings.
            w.y={};
            w.y.b=true;
            publish();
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
        if(w.key.e.consumer && !y && slack(now)){
            y=true;
            ++count["sched_relax_commit"];
        }
        I localDone=now;
        if(bypassRoot && y)++count["bypass_root"];
        if(bypassLocal && w.local){
            ++count["bypass_local"];
            x=true;
        }else if(localGate.h && w.local){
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
            bool qa=(localGate.h || bypassLocal)?x:w.local && w.y.scoreA>=c.cutA;
            bool qb=(slackQuarters || pressure.trained()) ? y : w.key.e.consumer && (bypassRoot || w.y.scoreB>=c.cutB);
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
        std::string kind,local,keys,gate,aFile="off";
        int mode;
        I degree,distance,spacing,packets=Queue;
        std::ifstream f(path);
        f>>kind>>local>>keys>>gate>>router>>ttl>>mode>>depth>>degree>>distance>>passive>>spacing;
        if(!f || kind!="joint1" || !spacing || !depth || depth>2 || (mode!=0 && mode!=2) ||
           degree>bitmap::Plan{}.delta.size())
            throw std::runtime_error("invalid joint configuration "+path);
        std::string extension;
        if(f>>extension){
            if(extension!="list1" || !(f>>b.fanout>>limit>>minLocal>>byNeed) ||
               !(b.fanout==1 || b.fanout==2 || b.fanout==4) || !limit ||
               limit>b.fanout || minLocal>8 || byNeed>1)
                throw std::runtime_error("bad list configuration "+path);
        }
        if(f>>extension){
            std::string bFile,output;
            I step=0;
            if(extension!="route1" || !(f>>separateFeedback>>suppressA>>rootMode>>childMode
                >>aFile>>localCut>>bFile>>childCut>>output>>step) || rootMode>1 ||
               (childMode!=0 && childMode!=2 && childMode!=3))
                throw std::runtime_error("invalid routing policy "+path);
            if(childMode)childGate.load(bFile);
            if(step)probe.open(output,step);
        }
        runA=local!="off";runB=keys!="off";
        if(runA){
            a.load(local);
            c.spatialRange(a.bank.hi(a.bank.bins-1));
            if(a.bank.slots!=bank.size())throw std::runtime_error("invalid A bank");
            if(degree)a.degree=degree;
        }
        while(f>>extension){
            if(extension=="walkPriority"){
                if(!timeline.active() || !(f>>walkPriority) || walkPriority>query.slots)
                    throw std::runtime_error("Invalid query walk priority");
                continue;
            }
            if(extension=="timelineA"){
                timeline.load(f);
                continue;
            }
            if(extension=="compactA"){
                if(!query.active())throw std::runtime_error("compactA needs query field port");
                cmp.loadCompact(f);
                continue;
            }
            if(extension=="compareA"){
                if(!query.active())throw std::runtime_error("compareA needs query field port");
                cmp.load(f);
                continue;
            }
            if(extension=="queryA" || extension=="queryReuse" || extension=="queryBitReuse"){
                query.load(f,extension!="queryA",extension=="queryBitReuse");
                port.queryResult=[this](U now,unsigned token,U value){
                    if(token>>31)cmp.result(now,~token,value,port,count);
                    else query.result(now,token,value,port,count,queryEngine());
                };
                continue;
            }
            if(extension=="admitField"){
                if(!field.active() || !(f>>skipFork>>directHitOnly))
                    throw std::runtime_error("field admission needs a relay");
                continue;
            }
            if(extension=="relay1"){
                if(!paths.active() || field.active())throw std::runtime_error("relay needs path A");
                field.load(f);
                continue;
            }
            if(extension=="retainRows"){
                std::string file;
                if(!paths.active() || !(f>>file))throw std::runtime_error("Missing retention image");
                std::ifstream in(file);
                paths.loadRetention(in);
                continue;
            }
            if(extension=="observePathAge"){
                if(!paths.active() || !(f>>paths.maxReadAge) || !paths.maxReadAge)
                    throw std::runtime_error("Expected a positive diagnostic age");
                continue;
            }
            if(extension=="memoField"){
                if(!field.active() || field.width!=2)throw std::runtime_error("Expected two independent fields");
                memo.enabled=true;
                continue;
            }
            if(extension=="path1" || extension=="rankPath"){
                std::string file;
                if(runA || !runB || !earlyReturn || !(f>>file))
                    throw std::runtime_error("path A requires Fast+B "+path);
                std::ifstream image(file);
                pathmem::Config cfg;
                cfg.read(image);
                paths.setup(cfg);
                if(!(image>>jump.degree) || !jump.degree || jump.degree>cfg.length)
                    throw std::runtime_error("invalid path degree");
                if(extension=="rankPath"){
                    if(!(image>>gateLayout) || gateLayout>1)
                        throw std::runtime_error("Unknown gate feature set");
                    jump.gate.load(image,gateLayout?9:successor::Q);
                    encoder.load(image);
                }else{
                    jump.gate.load(image,successor::Q);
                    jump.rank.load(image,successor::D);
                }
                continue;
            }
            if(extension=="successor1"){
                std::string image;
                if(runA || !runB || !earlyReturn || !(f>>image))
                    throw std::runtime_error("temporal A requires Fast+B "+path);
                jump.load(image);
                continue;
            }
            if(extension=="schedule1"){
                if(!(f>>scaledSteps>>order>>slackQuarters) || timingStudy ||
                   !earlyReturn || limit!=2 || positionA.n || decoder.net.n ||
                   !rootMode || childMode || bypassLocal || bypassRoot ||
                   !scaledSteps || scaledSteps>128 || order>4 || slackQuarters>4)
                    throw std::runtime_error("invalid launch schedule "+path);
                timingStudy=true;
                port.traceSchedule();
                pressure.open();
                continue;
            }
            if(extension=="stream1"){
                if(!timingStudy || !(f>>prefilter>>unpaced>>overlapMux) ||
                   prefilter>2 || (unpaced && spacing!=1) || (overlapMux && !order))
                    throw std::runtime_error("invalid completion arbitration "+path);
                continue;
            }
            if(extension=="pressure1"){
                std::string file;
                I chunks;
                if(!timingStudy || slackQuarters || !(f>>chunks>>file))
                    throw std::runtime_error("invalid pressure policy "+path);
                pressure.configure(chunks,file);
                continue;
            }
            if(extension=="bypass1"){
                // Flags are local, root. Remove the selected MLP and its
                // reservations while preserving the parent's eligibility.
                if(!earlyReturn || !rootMode || positionA.n || decoder.net.n ||
                   bypassLocal || bypassRoot || !(f>>bypassLocal>>bypassRoot) ||
                   !(bypassLocal || bypassRoot) || (runA && !bypassLocal && aFile=="off"))
                    throw std::runtime_error("invalid completion bypass "+path);
                continue;
            }
            if(extension=="dual1"){
                if(limit!=2 || positionA.n || !rootMode || childMode || !earlyReturn ||
                   bypassLocal || bypassRoot)
                    throw std::runtime_error("dual decoder requires the pooled completion policy");
                decoder.load(f);
                continue;
            }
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
        if(!bypassLocal && aFile!="off")localGate.load(aFile);
        if(bypassRoot){
            // Only the fixed cache lifetime and history publication settings
            // survive. No thresholds, feature selection or weights are loaded.
            std::ifstream header(gate);
            std::string tag;
            I inputs,hidden,right,delay,shift;
            if(!(header>>tag>>inputs>>hidden>>right>>c.ttl>>delay>>shift) ||
               tag!="brain1" || shift>15)
                throw std::runtime_error("bad history settings "+gate);
            c.configure(delay,shift);
            rootMode=0;
        }else c.load(gate);
        if(runB){b.load(keys);b.pointersOnly=mode==2;b.distance=distance;}
        outputCapacity=packets;
        port.learnedLimits(unpaced?0:spacing,packets,0);
    }
    bool relayAt(unsigned level) const override{
        return field.active() && level>=2 && level<=field.level;
    }
    void response(U now,U pa,const uint8_t* data,U delay,unsigned level) override{
        auto w=field.take(now,pa);
        if(!w.mask)return;
        ++count[level==3?"relay_llc":"relay_l2"];
        ++count[w.fromDemand?"relay_demand":"relay_seed"];
        // Consume only a watched field of the responding, translated line.
        // One extraction per cycle. Do not recursively fan out at a fork.
        const bool branch=w.mask&(w.mask-1);
        for(unsigned m=w.mask;m;m&=m-1){
            U value=0;
            std::memcpy(&value,data+8*__builtin_ctz(m),8);
            U start=std::max({now+delay,w.ready,field.portFree});
            field.portFree=start+1;
            if(value<4096 || value>=(U(1)<<47) || (value&7)){
                ++count["relay_invalid"];continue;
            }
            int follow=branch?0:relay::Relay::hint(w.mask,w.left-1);
            if(port.predict(now,start+2,0,value,w.seq,false,follow,
                            w.fromDemand && directHitOnly))
                ++count["relay_proposals"];
        }
    }
    void request(U now,U seq,U pc,U va,U pa,unsigned bytes,bool miss) override{
        if(!(jump.history.active() || paths.active()) || !ordinal || !miss || !seq || !bytes ||
           (va&63)+bytes>64)return;
        if(timeline.active())timeline.request(now,pc,va,seq,port,count,queryEngine(),occupied(now));
        ++count["jump_lookups"];
        Jump w{now,seq,pc,va,{}};
        relay::Decision decision{};
        if(field.active()){
            auto q=field.history.read(now,pc,va);
            if(skipFork && q.n>1) ++count["relay_ambiguous"];
            else if(q.n){
                ++count["relay_queries"];
                auto &net=field.net;
                if(memo.read(now,q,decision.mask)){
                    ++count["memo_hits"];
                    decision.ready=now+Lookup+1;
                }else{
                    I ready=reserve(time(now),net.macs(q.n),net.rounds(q.n),
                                    Lookup+net.latency(q.n)+(memo.enabled?1:0),"mac_a");
                    if(ready!=UINT32_MAX){
                        decision={field.choose(q),base+ready};
                        memo.offer(decision.ready,q,decision.mask);
                    }
                }
                if(decision.ready){
                    if(decision.mask){
                        ++count["relay_grants"];
                        if(decision.mask&(decision.mask-1))++count["relay_forks"];
                        field.arm(now,pa,seq,decision,field.depth,true);
                    }
                }
            }
        }
        if(paths.active()){
            if(!paths.read(now,pc,va,w.path))return;
        }else{
            successor::Proposal old;
            if(!jump.history.read(now,pc,va,old))return;
            w.path.n=successor::Ways;
            std::copy(old.lines.begin(),old.lines.end(),w.path.lines.begin());
            std::copy(old.features.begin(),old.features.end(),w.path.features.begin());
        }
        if(decision.mask && field.jumpDepth){
            w.follow=relay::Relay::hint(decision.mask,field.jumpDepth);
        }
        ++count["jump_hits"];
        if(queue.size()+jumping.size()>=Queue){++count["decision_drops"];return;}
        // Decode four signed offsets per cycle following lookup.
        U due=now+Lookup+(paths.active()?(w.path.n+3)/4:0);
        if(w.follow)due=std::max(due,decision.ready);
        jumping.emplace(due,w);
        port.wakePlan(due);
    }
    void advanceJump(U now,Jump w){
        using namespace successor;
        const auto &q=w.path;
        if(w.stage==Jump::RankDone){
            std::array<std::pair<int,unsigned>,pathmem::Max> orderByScore;
            auto scores=encoder.active()?encoder.scores(q):retain::Net::Scores{};
            const int cutoff=encoder.active()?encoder.cut:jump.rank.cut;
            for(unsigned i=0;i<q.n;++i)
                orderByScore[i]={-(encoder.active()?scores[i]:jump.rank.score(q.features[i])),i};
            for(unsigned i=q.n;i<pathmem::Max;++i)orderByScore[i]={INT32_MAX,i};
            std::sort(orderByScore.begin(),orderByScore.end());
            unsigned proposed=0;
            for(auto [negative,i]:orderByScore){
                if(i>=q.n || -negative<cutoff || proposed==jump.degree)break;
                U line=q.lines[i];
                if(line==(w.va>>6) ||
                   std::find(q.lines.begin(),q.lines.begin()+i,line)!=q.lines.begin()+i)continue;
                ++proposed;
                ++count["jump_proposed"];
                if(encoder.active())++count["hop_"+std::to_string(paths.cfg.start+i)];
                port.predict(w.at,now+proposed,w.pc,line<<6,w.seq,false,
                             i+1==q.n?w.follow:0);
            }
            return;
        }
        bool gate=w.stage==Jump::LookupDone;
        if(!gate){
            if(jump.gate.score(gateInput(q))<jump.gate.cut)return;
            ++count["jump_grants"];
        }
        const auto &unit=gate?jump.gate:jump.rank;
        unsigned n=gate?1:q.n;
        I ready=(!gate && encoder.active()) ?
            reserve(time(now),encoder.macs(n),encoder.rounds(n),encoder.latency(n),"mac_a"):
            reserve(time(now),unit.macs(n),unit.rounds(n),unit.latency(n),
                    gate?"mac_indicator":"mac_a");
        if(ready==UINT32_MAX)return;
        w.stage=gate?Jump::GateDone:Jump::RankDone;
        jumping.emplace(base+ready,w);
    }
    void tick(U now) override{
        if(query.active())query.tick(now,port,count,queryEngine());
        while(!queue.empty() && base+queue.begin()->first<=now){
            auto w=queue.begin()->second;
            queue.erase(queue.begin());
            route(time(now),w);
        }
        if(!queue.empty())port.wakePlan(base+queue.begin()->first);
        while(!jumping.empty() && jumping.begin()->first<=now){
            auto w=jumping.begin()->second;
            jumping.erase(jumping.begin());
            advanceJump(now,w);
        }
        if(!jumping.empty())port.wakePlan(jumping.begin()->first);
    }
    void reset() override{
        if(timingStudy)port.resetSchedule();
        b.multiKey=0;
        paths.reset();
        timeline.memory.resetCounts();
        field.merges=field.full=field.history.drops=0;
        jump.history.drops=jump.history.collisions=0;
        count.clear();probe.enabled=probe.stride!=0;probe.index=0;
        if(bypassLocal)count["bypass_local"]=0;
        if(bypassRoot)count["bypass_root"]=count["bypass_publish"]=0;
        b.queries=b.discards=b.fast=b.full=b.accepted=b.rejected=c.drops=0;
    }
    bool watchesComparisons()const override{return cmp.active();}
    void observeInteger(U seq,unsigned tag,U value,bool memory) override{
        cmp.writeReg(seq,tag,value,memory);
    }
    void observeComparison(U now,U pc,unsigned a,unsigned b) override{
        cmp.compare(now,pc,a,b,port,count,queryEngine());
    }
    void pressureSample(bool blocked) override{pressure.limited=blocked;}
    void retired(U now) override{if(order==4 || pressure.active())previousRetire=now;}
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
        const I t=time(now);
        const auto &saved=cache[brain_c::slot(pc)];
        const bool permitted=saved.decision.b || slack(t);
        const bool need=bool((d.flags&3)||d.rescued);
        // A small mirrored signature can steer simultaneous completions to
        // the single read port. Full tags, age and relations still validate.
        if(prefilter==2 && (!permitted || !saved.key.pc ||
           (((pc^saved.key.pc)>>5)&255) || saved.key.e.width!=width || saved.key.need!=need)){
            ++count["sched_prefilter_reject"];
            return;
        }
        const bool matched=saved.key.pc==pc && permitted && saved.published<t &&
                           saved.expiry>=t && saved.key.e.width==width;
        if(now<nextReturn){
            ++count["return_busy"];
            // Observational upper bound. Sibling/stream validation can still fail.
            if(timingStudy && matched && saved.key.need==need)++count["sched_return_busy_match"];
            return;
        }
        nextReturn=now+1;
        if(!matched)return;
        ++count["return_lookup"];
        const auto edges=b.alternatives(pc,t,width);
        if(!edges[0].consumer)return;
        Work w{{pc,edges[0],bool((d.flags&3)||d.rescued)}, {},seq,va,t,{}, {},false,false};
        I n=0;
        for(const auto &e:edges){
            if(!e.consumer || n==limit)break;
            if(e.distance!=edges[0].distance)continue;
            if(n==1 && order)w.secondFirst=earlier(w.key.e,e);
            if(n)w.key.extra[n-1]=link(e);
            if(depth==2)w.next[n]=link(b.lookup(e.consumer,t));
            ++n;
        }
        if(!saved.key.matches(w.key))return;
        // A completion can reuse an older A position only. No new scoring,
        // stream updates or lookup of unpublished leads on this path.
        if((positionA.n && w.key.e.shift>0) || decode(w.key)){
            if(!saved.leadReady || saved.leadReady>=t){
                ++count["return_wait_position"];return;
            }
            ++count["return_position"];
        }
        // Use the existing job queue for the pending read. The expiry applies
        // at lookup. A cache or relation replacement cannot change this job.
        I ready=t+Lookup+n-1+bool(prefilter);
        if(proposeB(ready,w)){
            d.launched=true;
            if(!saved.decision.b)++count["sched_relax_return"];
            ++count["return_plans"];
        }
    }
    void mark(U seq,unsigned bits) override{if(seq)lookup(seq).flags|=bits;}
    void issued(U now,const m9::Request &r) override{
        if(pressure.active())pressure.issued();
        directory[(r.pa>>6)%directory.size()]={r.pa,time(now),r.source};
        if(r.source!=m9::PointerPlan)recent.push(r.va>>6);
        if(r.source==m9::LocalPlan){
            ++count["local_sent"];
            if(field.active() && r.follow){
                field.arm(now,r.pa,r.seq,{r.follow&255u,now},r.follow>>8,false);
                ++count["relay_continued"];
            }
            if(jump.history.active() || paths.active())return;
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
        if(cmp.active() && width)cmp.state.load(seq,va,value,width,service);
        if(query.active() && width){
            query.queue(now,seq,pc,va,value,width,service,count);
            if(!query.updates.empty())port.wakePlan(std::max(now+1,query.updates.front().due));
        }
        if(field.active() && width)field.history.retire(now,pc,va,value,width);
        if(paths.active() && width)paths.retire(now,pc,va,value,service);
        if(timeline.active() && width)timeline.memory.commit(now,pc,va,value,service);
        if(jump.history.active() && width)jump.history.retire(now,pc,va,service);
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
        // Cycles from the later of last retirement and first issue to
        // actual completion. Only previously published history is read.
        U start=std::max(previousRetire,issuedAt);
        I blocked=(order==4 || pressure.active()) && previousRetire && service && d.complete>start?
                  I(std::min<U>(4095,d.complete-start)):0;
        if(pressure.active())
            pressure.observe(t,port.pendingJobs(),port.occupancy(),flags&3,blocked,e.consumer,
                [&](I macs,I ii,I latency){return reserve(t,macs,ii,latency,"mac_indicator");},
                count);
        auto x=c.observe(t,pc,va,width,service,flags,rescued,
                         {e.consumer,e.stride,e.support,e.shift,e.distance},rescuedB,blocked);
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
                    q.lane=n+1;
                    for(const auto &item:choices)q.fanout+=bool(item.consumer);
                    probe.put(q);
                }
            }
            if(n==1 && order)w.secondFirst=earlier(e,r);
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
        pressure.finish();
        port.stats.overlap(count);
        if(timeline.active()){
            count["tl_writes"]=timeline.memory.writes;
            count["tl_write_drops"]=timeline.memory.dropped;
            count["tl_conflicts"]=timeline.memory.conflicts;
        }
        if(field.active()){
            count["relay_miss_drops"]=port.stats.relay_miss_drops;
            count["relay_full"]=field.full;
            count["relay_merged"]=field.merges;
            count["relay_update_drops"]=field.history.drops;
        }
        if(paths.active()){
            count["jump_write_drops"]=paths.drops;
            count["jump_read_conflicts"]=paths.collisions;
            count["path_retained"]=paths.retained;
            count["path_considered"]=paths.considered;
            count["path_updates"]=paths.updates;
            count["path_overflow"]=paths.overflow;
            if(paths.maxReadAge)count["path_old_masked"]=paths.maskedOld;
        }
        if(jump.history.active()){
            count["jump_write_drops"]=jump.history.drops;
            count["jump_read_conflicts"]=jump.history.collisions;
        }
        count["list_reads"]=port.stats.list_reads;
        count["list_children"]=port.stats.list_children;
        count["list_duplicates"]=port.stats.list_duplicates;
        count["multi_key"]=b.multiKey;
        count["attention_jobs"]=b.queries;count["link_drops"]=b.discards;
        count["key_bypass"]=b.fast;count["link_full"]=b.full;
        count["chosen"]=b.accepted;count["null"]=b.rejected;count["history_drops"]=c.drops;
        if(timingStudy)port.reportSchedule(count);
        for(auto &[key,n]:count)fields["learned_"+key]=n;
    }
};
} // namespace brain
