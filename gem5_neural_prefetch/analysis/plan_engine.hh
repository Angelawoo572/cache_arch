#pragma once
#include "plan_features.hh"
#include "path_admission.hh"
#define PLAN_TRACE_TEST
#include "plan_trace.cc"
#include <memory>
#include "advance_model.hh"
#include "stream_a.hh"
#include "route_mlp.hh"
namespace plan {

struct Network {
    std::string file;
    int cut;
    I latency,ii,mac;
    void parse(std::istream &f){f>>file>>cut>>latency>>ii>>mac;}
};
struct Policy {
    std::string name,tag;
    int seed;
    Network a,b,c;
    bool screen=false;
    paths::Test cuts;
    I indicatorMac=0,indicatorII=0,indicatorLatency=0;
    dist::Shape z;
    int mode,offset,router,risk,bypass;
    I entries,fanout,slow,service,delay,fixed,limit;
    bool parse(std::istream &f){
        if(!(f>>name>>seed>>tag))return false;
        a.parse(f);b.parse(f);c.parse(f);
        f>>z.bins>>z.width>>z.stride>>z.depth>>z.decay>>z.slots>>z.horizon;
        f>>mode>>offset>>router>>risk>>bypass>>entries>>fanout>>slow>>service>>delay>>fixed>>limit;
        if(!f||entries>8||!entries||!fanout||fanout>2||!slow)throw std::runtime_error("bad experiment "+name);
        return true;
    }
};
struct Busy {
    std::vector<uint64_t> bitmap;
    U discovery=0,reserved=0;
    void set(I t){
        const U bit=U(1)<<(t&63);
        if(t/64>=bitmap.size())bitmap.resize(t/64+1);
        auto &word=bitmap[t/64];
        if(word&bit)throw std::runtime_error("double booked compute");
        word|=bit;++reserved;
    }
    bool held(I t)const{return t/64<bitmap.size()&&((bitmap[t/64]>>(t&63))&1);}
    void load(const Record &r,const std::string &path,bool separate){
        bitmap.assign(r.bus.last/64+1,0);
        discovery=reserved=0;
        for(auto t:r.query)for(I i=0;i<r.cfg.interval;++i)set(t+2+i);
        if(!path.empty())for(auto &p:read<std::array<I,2>>(path)){
            discovery+=p[1];
            if(!separate)set(p[0]);
        }
    }
};
struct Unit {
    const Busy &b;
    I free=0,capacity,peak=0;
    std::deque<I> pending;
    U drop=0,wait=0,work=0,mac=0,jobs=0;
    Unit(const Busy &slots,I n):b(slots),capacity(n){}
    I reserve(I at,I start,I cost,I latency,I macs){
        while(!pending.empty()&&pending.front()<=at)pending.pop_front();
        if(pending.size()>=capacity){++drop;return missing;}
        if(!cost)return start+latency;
        I now=std::max(free,start);
        for(I k=0;k<cost;++k){
            while(b.held(now))++now;
            ++now;
        }
        pending.push_back(now);free=now;
        ++jobs;peak=std::max(peak,I(pending.size()));
        wait+=now-start-cost;work+=cost;mac+=macs;
        return now+latency-cost;
    }
};
struct Buffer {
    struct Line {U tag; I ready,age;};
    std::array<Line,8> data{};
    I ways;
    explicit Buffer(I n):ways(n){}
    // Return an existing match (including a pending response) or an
    // unpinned victim. A fill cannot evict another outstanding root.
    Line *find(U tag,I t){
        Line *old=nullptr;
        for(I j=0;j<ways;++j){
            auto &v=data[j];
            if(tag==v.tag&&tag)return &v;
            if(v.ready<=t&&(!old||v.age<old->age))old=&v;
        }
        return old;
    }
};
struct Input {
    Record &r;
    Ledger reference;
    dist::Source a;
    std::vector<Frame> features;
    std::vector<Opportunity> b;
    std::vector<Outcomes> replies;
    std::vector<indicator::Score> scores;
    void attach(){
        if(tag=="-"||!scores.empty()||b.empty())return;
        scores=read<indicator::Score>(dir+"ind_"+tag+".bin");
        if(scores.size()!=b.size())throw std::runtime_error("producer score alignment");
    }
    std::string dir,tag;
    Busy busy;
    std::string window,graph;
    U period=0,base=0,delay=0,horizon=0;
    std::vector<Load> loads;
    std::unique_ptr<Audit> labels;
    std::unique_ptr<Image> memory;
    explicit Input(Record &rec,std::string w):r(rec),reference(r),a(r),
        features(read<Frame>(r.old+"features.bin")),dir("raw/plan/"+w+"/"),window(w){
        assert(features.size()==r.commits.size());
    }
    void change(std::string key){
        if(tag==key)return;
        tag=key; scores.clear();
        bool separate=key.size()>0&&std::isdigit(key.front());
        if(key!="-" && key!="counter" && key!="matched" && !graph.empty()){
            if(!labels){
                std::string source="raw/m11/"+window+"/";
                loads=read<Load>(source+"load.bin");
                labels=std::make_unique<Audit>(loads,read<Byte>(source+"fragments.bin"),period,base,horizon);
                memory=std::make_unique<Image>(graph,loads);
            }
            generate(window,key,dir,loads,*labels,*memory,period,base,delay,b,replies);
        }else if(key!="-"){
            b=read<Opportunity>(dir+"offers_"+key+".bin");
            replies=read<Outcomes>(dir+"labels_"+key+".bin");
            if(b.size()!=replies.size())throw std::runtime_error("response count");
        }else{b.clear();replies.clear();}
        busy.load(r,(key=="-"||key=="counter"||key=="minimum")?"":dir+"work_"+key+".bin",separate);
    }
};
struct Tally {
    U evaluated=0,rejected=0,authorized=0,noCompute=0,descendants=0,approvals=0;
    U pf=0,aCalls=0,bCalls=0,child=0,abstain=0,noRange=0,payloadMiss=0;
    U sent[3]{},proposed[3]{},gated[3]{},wait[3]{},late[3]{},dup=0;
    U cacheHit=0,merged=0,full=0,joined=0,peak=0,staged=0;
    U hit=0,base=0,gain=0,loss=0,onlyA=0,onlyB=0,both=0,legacy=0,split=0;
    int64_t ticks=0,onset=0,d32=0;
    std::vector<Byte> seen;
    explicit Tally(size_t n):seen(n){}
    void add(I id,I lane){seen.at(id/2)|=1u<<(2*lane+(id&1));}
    void count(const Input &input){
        for(I g=0;g<seen.size();++g){
            auto &v=input.r.gaps[g];
            Byte z=seen[g],pfMask=z&3,a=(z>>2)&3,b=(z>>4)&3;
            auto covers=[&](int m){return (m&v.need)==v.need;};
            bool prev=covers(input.reference.base[g]),now=covers(pfMask|a|b);
            base+=prev;hit+=now;gain+=now&&!prev;loss+=prev&&!now;
            int sign=int(now)-int(prev);
            ticks+=sign*int64_t(v.ticks);onset+=sign*v.onset;d32+=sign*v.d32;
            if(!now||prev)continue;
            if(covers(pfMask)){++legacy;continue;}
            bool viaA=covers(pfMask|a),viaB=covers(pfMask|b);
            onlyA+=viaA&&!viaB;onlyB+=viaB&&!viaA;both+=viaA&&viaB;split+=!viaA&&!viaB;
        }
        assert(onlyA+onlyB+both+split+legacy==gain);
    }
};
enum Stage:Byte { Local,Root,Child,Return };
struct Event {
    I t,id,k,stamp;
    Stage stage;
    paths::Permit permit{};
    bool operator>(const Event &e)const{return std::tie(t,stage,id,k)>std::tie(e.t,e.stage,e.id,e.k);}
};
struct Engine {
    const Input &in;
    const Record &r;
    const Policy &p;
    Tally s;
    Calendar cal;
    Unit chip;
    Live live;
    dist::Bank table;
    StreamA net;
    Advance advance;
    Router gate;
    dist::Recent issued;
    Buffer buffer;
    I pending=0,epoch=0,issuedInEpoch=0;
    std::priority_queue<Event,std::vector<Event>,std::greater<Event>> events;
    Engine(const Input &data,const Policy &cfg):
        in(data),r(in.r),p(cfg),s(r.gaps.size()),cal(r.bus,r.cfg),
        chip(in.busy,r.cfg.queue),table(p.z,in.a),buffer(p.entries){
        if(p.a.file!="-"&&p.a.file!="rule")net.load(p.a.file);
        if(p.mode==1)advance.load(p.b.file);
        if(p.router)gate.load(p.c.file);
    }
    bool active(Stage kind)const{return p.router&&!(p.bypass&(1<<kind));}
    bool allow(Stage kind,X x,I t,U pc,U line){
        if(!active(kind))return true;
        live.observe(x,cal,t,pc,line);
        auto [risk,u]=gate.score(x.data());
        bool ok=risk>=p.risk && u>=p.c.cut;
        if(!ok&&r.scope(t))++s.gated[kind];
        return ok;
    }
    I finish(Stage kind,I t,I start,const Network &m){
        bool route=active(kind);
        I work=m.ii+(route?p.c.ii:0);
        I lag=m.latency+(route?p.c.latency:0);
        return chip.reserve(t,start,work*p.slow,lag+work*(p.slow-1),m.mac+(route?p.c.mac:0));
    }
    void localPlan(I i){
        if(p.a.file=="-")return;
        auto &row=r.commits[i];
        auto &m=in.a.meta[i];
        I t=row.at;
        int8_t f[dist::MaxInputs];
        auto &e=table.lookup(i,t,f);
        I ready=finish(Local,t,t+2+r.cfg.decision,p.a);
        auto &frame=in.features[i];
        bool ok=ready!=missing;
        int d=0;
        if(p.a.file=="rule"){
            I b=std::max_element(f,f+p.z.bins)-f;
            if(ok&&f[b]&&f[p.z.bins]>=p.a.cut)d=issued.choose(p.z,m.line,b);
        }else{
            net.set_context(frame[15],frame[16],frame[11]);
            auto [bin,margin]=net.query(f,p.z.index(m.pc),!e.n,t,ok);
            net.publish_at(ready);
            if(ok&&margin>=p.a.cut)d=issued.choose(p.z,m.line,bin);
        }
        I index=e.head;
        e.add(p.z,{m.line,t,ok?ready+5:missing,0,false});
        if(r.scope(t)){++s.aCalls;s.abstain+=!d;}
        if(d&&allow(Local,local(frame,p.z,f,d),t,m.pc,m.line+d))
            events.push({ready+1,i,I(d),index,Local});
    }
    void rootPlan(I i){
        auto &q=in.b[i];
        I t=q.at;
        if(r.scope(t))++s.bCalls;
        I start=t+2+I(q.x[21]);
        paths::Permit permit;
        if(p.screen){
            // This branch is before any field or root-address calculation.
            // Background key insertion and link verification remain trainable.
            I done=chip.reserve(t,start,p.indicatorII,p.indicatorLatency,p.indicatorMac);
            if(done==missing){s.noCompute+=r.scope(t);return;}
            s.evaluated+=r.scope(t);
            permit=paths::authorize(p.cuts,in.scores.at(i),i,done);
            if(!permit.valid(i,done)){s.rejected+=r.scope(t);return;}
            s.authorized+=r.scope(t);
            start=done;
        }
        I ready=p.screen && !p.b.ii && !active(Root)?start:finish(Root,t,start,p.b);
        if(ready==missing)return;
        I k=p.offset,second=missing;
        if(p.mode==1){
            X x=q.x;x[21]=0;
            auto scores=advance.score(x.data());
            k=std::max_element(scores.begin(),scores.begin()+9)-scores.begin();
            if(scores[k]-scores[9]<p.b.cut){s.noRange+=r.scope(t);return;}
            if(p.fanout==2 && k)for(I j=1;j<9;++j){
                if(j==k||q.word(j)/64!=q.word(k)/64)continue;
                if(second==missing||scores[j]>scores[second])second=j;
            }
        }
        if(!k){events.push({ready,i,k,0,Return,permit});return;}
        U va=q.word(k);
        if(va<4096||va>=(U(1)<<47)||va%8||!q.stride)return;
        if(allow(Root,remote(q,k,false),t,q.pc,va>>6))
            events.push({ready+1+p.delay,i,k,second,Root,permit});
    }
    void returned(Event e){
        if(e.k)--pending;
        auto &q=in.b[e.id];
        auto target=in.replies[e.id][e.k].target;
        bool scope=r.scope(q.at);
        if(!target||target<4096||target>=(U(1)<<47)){s.payloadMiss+=scope;return;}
        if(scope)++s.child;
        I ready=finish(Child,e.t,e.t+1,Network{"-",0,0,0,0});
        if(ready==missing)return;
        if(allow(Child,remote(q,e.k,true),e.t,q.pc,target>>6))
            events.push({ready+1,e.id,e.k,0,Child,e.permit});
    }
    I launch(Stage kind,I t,I origin){
        bool scope=r.scope(origin);
        s.proposed[kind]+=scope;
        if(t/p.z.horizon!=epoch){epoch=t/p.z.horizon;issuedInEpoch=0;}
        if(p.limit && issuedInEpoch>=p.limit)return missing;
        if(!cal.admit(t,t+4,r.bus.last,1))return missing;
        ++issuedInEpoch;
        I slot=cal.slots[0];
        s.sent[kind]+=scope;
        if(scope)s.wait[kind]+=slot-origin;
        return slot;
    }
    void issueRoot(Event e){
        auto &q=in.b[e.id];
        U tag=q.word(e.k)>>6;
        bool scope=r.scope(q.at);
        auto *v=buffer.find(tag,e.t);
        if(!v||pending>=r.cfg.queue){s.full+=scope;return;}
        if(v->tag!=tag){
            I slot=launch(Root,e.t,q.at);
            if(slot==missing)return;
            I cost=p.fixed?p.fixed:std::max(1u,(q.service*p.service+99)/100);
            *v={tag,slot+cost,e.t};
            live.add(q.pc,tag,v->ready);
        }else if(scope){
            s.cacheHit+=v->ready<=e.t;s.merged+=v->ready>e.t;
        }
        v->age=e.t;
        I when=std::max(e.t+1,v->ready);
        events.push({when,e.id,e.k,0,Return,e.permit});
        ++pending;
        if(e.stamp!=missing&&pending<r.cfg.queue){
            ++pending;events.push({when,e.id,e.stamp,0,Return,e.permit});s.joined+=scope;
        }
        s.peak=std::max<U>(s.peak,pending);
    }
    void issueTarget(Event e){
        bool a=e.stage==Local;
        const auto &q=a?Opportunity{}:in.b[e.id];
        U line=a?in.a.meta[e.id].line+e.k:in.replies[e.id][e.k].target>>6;
        I origin=a?r.commits[e.id].at:q.at;
        bool scope=r.scope(origin);
        if(std::find(issued.line.begin(),issued.line.end(),line)!=issued.line.end()){
            s.dup+=scope;return;
        }
        I slot=launch(e.stage,e.t,origin);
        if(slot==missing)return;
        issued.push(line);
        if(a){
            auto &m=in.a.meta[e.id];
            live.add(m.pc,line,slot+1);
            auto &entry=table.table[p.z.index(m.pc)];
            auto &stamp=entry.saved[e.stamp];
            if(entry.pc==m.pc&&stamp.at==origin){
                stamp.guess=e.k;stamp.handoff=slot;
            }
            if(scope)for(I j=e.id?r.commits[e.id-1].end:0;j<r.commits[e.id].end;++j){
                auto &y=r.edges[j];
                if(y.delta!=int(e.k))continue;
                if(y.deadline>=slot)s.add(y.id,1);else ++s.late[0];
            }
        }else{
            live.add(q.pc,line,slot+1);
            auto &y=in.replies[e.id][e.k];
            if(scope && y.id!=missing){
                if(y.due>=slot)s.add(y.id,2);else ++s.late[2];
            }
        }
    }
    void run(){
        I i=0,j=0,ci=0;
        while(i<r.events.size()||j<in.b.size()||!events.empty()){
            s.staged=std::max<U>(s.staged,events.size()-pending);
            const I a=i<r.events.size()?r.events[i].at:missing;
            const I b=j<in.b.size()?in.b[j].at:missing;
            const I c=events.empty()?missing:events.top().t;
            if(a<=b && a<=c){
                auto &t=r.events[i++];
                if(t.tap==Commit){localPlan(ci++);continue;}
                if(cal.admit(t.at,readyCycle(t.at,t.tap,r.cfg),r.bus.last,t.width)&&r.scope(a)){
                    s.pf+=t.width;
                    for(I u=i>1?r.events[i-2].end:0;u<t.end;++u){
                        auto &y=r.pf[u];
                        if(y.deadline>=cal.slots[y.lane])s.add(y.id,0);
                    }
                }
            }else if(b<=c)rootPlan(j++);
            else{
                auto e=events.top();events.pop();
                if(p.screen && e.stage!=Local){
                    if(!e.permit.valid(e.id,e.t))throw std::logic_error("unauthorized B event");
                    if(r.scope(in.b[e.id].at)){
                        s.approvals+=e.stage==Root;
                        s.descendants+=e.stage==Child;
                    }
                }
                if(e.stage==Root)issueRoot(e);
                else if(e.stage==Return)returned(e);
                else issueTarget(e);
            }
        }
        assert(!pending && ci==r.commits.size());
        if(p.screen){
            assert(s.evaluated+s.noCompute==s.bCalls);
            assert(s.rejected+s.authorized==s.evaluated);
            assert(s.approvals<=s.authorized && s.sent[Root]<=s.approvals);
            assert(s.sent[Child]<=s.descendants && s.descendants<=s.authorized*p.fanout);
        }
        s.count(in);
    }
};
} // namespace plan
