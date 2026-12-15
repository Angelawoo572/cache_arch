// Read-only observer for typed_b::Learner. It never supplies labels to step().
// The second table sees exactly the updates the real one admitted, in FIFO order.
#include "typed_b.hh"
#include "trigger_common.hh"
#include <map>
#include <tuple>
#include <unordered_map>

namespace {
using namespace typed_b;
using study::Load;
using study::ceilDiv;
using Record=Learner::Record;
using Update=Learner::Update;
constexpr I Levels=8, Methods=3;
enum Path { Actual, Two, Prescribed };
const char *names[]={"one","two","prescribed"};

struct Budget {
    U mac=0;
    I freeAt=0;
    I operator()(I at,I cost,I rounds,I lag){
        if(freeAt>at+Pending)return UINT32_MAX;
        I begin=std::max(at,freeAt);
        freeAt=begin+rounds;
        mac+=cost;
        return begin+lag;
    }
};

// Preserve producer set placement, allocating two consumer entries per producer.
// Only a third distinct edge can evict the older supporting observation.
struct Pair {
    U producer=0;
    Record slot[2]{};
    void apply(const Update &u) {
        if(producer!=u.pc){*this={};producer=u.pc;}
        auto *r=&slot[0];
        for(auto &s:slot){
            if(Learner::same(s.e,u.e)){r=&s;break;}
            if(!s.producer||s.published<r->published)r=&s;
        }
        bool same=Learner::same(r->e,u.e);
        if(same && (r->last==u.root||r->lastValue==u.value))return;
        I level=same?std::min(255u,r->e.support+1):1;
        *r={u.pc,u.root,u.value,u.e,u.ready};
        r->e.support=level;
    }
};

struct Count {
    U plans=0,in_time=0,roots=0,lines=0,gaps=0,timely=0,exact=0,original=0,d32=0;
    U projected=0,unbounded=0;
};
struct Launch {
    U tick=0,va=0;
    int stride=0;
    I width=0;
    unsigned paths=0;
};
struct Probe {
    I ordinal=0;
    U va=0,rootService=0;
    Launch leads[Levels]{};
};
struct Site {
    int rank=0;
    U producer=0,consumer=0,base=0;
    int shift=0;
    I distance=0;
    U consumers=0,recent=0,in_history=0,offered=0,ambiguous=0,selected=0,cached=0,
      denied=0,rejected=0,outranked=0,full=0,admitted=0,writes=0,duplicate=0,
      blocked=0,stable_writes=0,crossings=0,producers=0,stable_reads=0,
      alternate=0,eligible=0,second=0,added=0,removed=0,dual=0;
    std::array<Launch,1u<<(Levels-1)> roots{};
    std::deque<Probe> pending;
    Count counts[Levels][Methods]{};

    bool same(const Edge &e) const {
        return e.consumer==consumer && e.shift==shift && e.base==base;
    }
    bool same(const Hypothesis &h) const {
        return h.producer==producer && h.shift==shift && h.base==base;
    }
    void observe(const Load &l,I i,I at,const Learner &m,const Offer &f, int &match) {
        ++consumers;
        match=-1;
        if(!l.whole()||!valid(l.bytes))return;
        for(I lag=1;lag<=Ring;lag++){
            const auto &p=m.hist.ring[(i-lag)%Ring];
            if(p.pc==producer && p.width && at-p.at<=Horizon &&
               base+offset(p.value,shift)==l.va){
                ++recent;
                in_history+=lag<=m.h;
                break;
            }
        }
        for(I j=0;j<f.n;j++)if(same(f.keys[j])){
            ++offered;
            ambiguous+=f.n>1;
            match=int(j);
            break;
        }
    }
    void selection(const Offer &f,int win,bool dropped,bool refresh,bool overflow) {
        if(dropped){++denied;return;}
        if(win<0){++rejected;return;}
        if(!same(f.keys[win])){++outranked;return;}
        ++selected;
        cached+=refresh;
        full+=overflow;
        admitted+=!overflow;
    }
    void expire(I i){
        while(!pending.empty() && i-pending.front().ordinal>History)pending.pop_front();
    }
    // Labels join on the actual future producer occurrence. No future value
    // is read when generating the original launch or updating either table.
    void producerStep(const Load &l,I i,I width,int step,bool one,bool two,U span) {
        ++producers;
        eligible+=one;
        second+=two;
        added+=!one&&two;
        removed+=one&&!two;
        expire(i);
        Probe p;
        bool found=false;
        p.ordinal=i;
        p.rootService=l.service;
        if(valid(width))p.va=base+offset(field(l.value,width),shift);
        unsigned mask=step&&valid(width)?(1u<<Prescribed)|(unsigned(one)<<Actual)|(unsigned(two)<<Two):0;
        for(I k=0;k<Levels;k++){
            I lead=1u<<k;
            auto old=roots[(producers-lead)%roots.size()];
            bool within=old.paths && l.commit-old.tick<=span;
            bool hit=old.paths && width==old.width && old.va+U(old.stride)*lead==l.va;
            for(I a=0;a<Methods;a++){
                Count &v=counts[k][a];
                v.plans+=bool(mask&(1u<<a));
                v.in_time+=within && bool(old.paths&(1u<<a));
                v.roots+=within && hit && bool(old.paths&(1u<<a));
                v.projected+=hit && bool(old.paths&(1u<<a));
            }
            if(hit){found=true;p.leads[k]=old;}
        }
        roots[producers%roots.size()]={l.commit,l.va,step,width,mask};
        if(found)pending.push_back(p);
    }
    void score(const Load &l,I i,U span,U delay){
        expire(i);
        if(!l.whole())return;
        unsigned seen[Levels]{},unbounded[Levels]{};
        for(auto &p:pending){
            if((l.va>>6)!=(p.va>>6))continue;
            for(I k=0;k<Levels;k++){
                auto &start=p.leads[k];
                if(!start.paths)continue;
                bool timely=l.gap() && start.tick+delay+p.rootService+l.service<=l.issue;
                for(I a=0;a<Methods;a++)if(start.paths&(1u<<a)){
                    Count &v=counts[k][a];
                    if(timely && !(unbounded[k]&(1u<<a))){
                        ++v.unbounded;
                        unbounded[k]|=1u<<a;
                    }
                    if(l.commit-start.tick>span)continue;
                    ++v.lines;
                    v.gaps+=l.gap();
                    if(timely && !(seen[k]&(1u<<a))){
                        ++v.timely;
                        v.exact+=p.va==l.va;
                        v.original+=bool(l.flags&32);
                        v.d32+=bool(l.flags&16);
                        seen[k]|=1u<<a;
                    }
                }
                if(timely)start.paths=0;
            }
        }
    }
    void emit() const {
        std::cout<<"site,"<<rank<<','<<distance<<','<<consumers<<','<<recent<<','<<in_history
                 <<','<<offered<<','<<ambiguous<<','<<denied<<','<<rejected<<','<<outranked
                 <<','<<selected<<','<<cached<<','<<full<<','<<admitted<<','<<blocked
                 <<','<<duplicate<<','<<writes<<','<<stable_writes<<','<<crossings
                 <<','<<producers<<','<<stable_reads<<','<<alternate<<','<<eligible<<','<<second
                 <<','<<added<<','<<removed<<','<<dual<<'\n';
        for(I k=0;k<Levels;k++)for(I a=0;a<Methods;a++){
            const Count &v=counts[k][a];
            std::cout<<"lead,"<<rank<<','<<names[a]<<','<<(1u<<k)<<','<<v.plans<<','<<v.in_time
                     <<','<<v.roots<<','<<v.lines<<','<<v.gaps<<','<<v.timely<<','<<v.exact<<','<<v.original<<','<<v.d32<<','<<v.projected<<','<<v.unbounded<<'\n';
        }
    }
};

struct Rival { U decrements=0,replaced=0,eligible=0; };
struct Source {
    std::vector<Site*> sites;
    std::map<std::pair<int,int>,Rival> rivals;
    Site *match(const Edge &e) const {
        for(auto *s:sites)if(s->same(e))return s;
        return nullptr;
    }
};

struct Observer {
    Learner actual,mirror;
    Budget chip;
    std::array<Pair,16> extra{};
    std::deque<Site> sites;
    std::unordered_map<U,Source> bySource;
    std::unordered_map<U,std::vector<Site*>> byConsumer;
    U byForm[Transforms]{};
    U period,delay,begin,loads=0;
    Observer(const std::string &file,U t,U lag,U cut):period(t),delay(t*lag),begin(cut){
        actual.load(file);
        mirror.required=actual.required;
    }
    void add(const Site &s){
        sites.push_back(s);
        Site &v=sites.back();
        v.distance=actual.leads[v.shift<0?2:v.shift>0?1:0];
        bySource[s.producer].sites.push_back(&v);
        byConsumer[s.consumer].push_back(&v);
    }
    void mature(I at){
        // Run the real publish implementation one admitted update at a time
        // in an observer. The deployed learner's own FIFO is never modified.
        for(const auto &u:actual.updates){
            if(u.ready>=at)break;
            auto *old=mirror.read(u.pc);
            bool same=old && Learner::same(old->e,u.e);
            bool stronger=same && old->e.support>=actual.required;
            bool block=old && !same && old->e.support>1;
            bool repeat=same && (old->last==u.root||old->lastValue==u.value);
            auto it=bySource.find(u.pc);
            if(it!=bySource.end()){
                Source &src=it->second;
                Site *next=src.match(u.e);
                if(old&&!same){
                    auto *prev=src.match(old->e);
                    auto &r=src.rivals[{prev?prev->rank:0,next?next->rank:0}];
                    if(block)++r.decrements;
                    else ++r.replaced;
                }
                if(next){
                    if(block)++next->blocked;
                    else if(repeat)++next->duplicate;
                    else {
                        ++next->writes;
                        I support=same?old->e.support+1:1;
                        next->stable_writes+=support>=actual.required;
                        next->crossings+=!stronger&&support>=actual.required;
                    }
                }
            }
            mirror.updates.push_back(u);
            mirror.publish(at);
            const auto *record=mirror.read(u.pc);
            assert(record);
            extra[record-mirror.table.data()].apply(u);
        }
    }
    void step(const Load &l,I i){
        if(l.commit+Horizon*period<begin)return;
        I at=ceilDiv(l.commit,period),service=ceilDiv(l.service,period);
        I width=l.whole()?l.bytes:0;
        mature(at);
        auto found=byConsumer.find(l.pc);
        Offer offer;
        bool target=false;
        if(found!=byConsumer.end()){
            Context c{};
            c.pc=l.pc;
            for(const auto &entry:actual.hist.streams)if(entry.pc==l.pc){c=entry;break;}
            actual.hist.generate(c,at,i,l.va,width,service,l.flags,actual.h,false,offer);
            for(auto *s:found->second){
                s->score(l,i,period*Horizon,delay);
                int match;
                s->observe(l,i,at,actual,offer,match);
                target|=match>=0;
            }
        }
        U discards=actual.discards,fast=actual.fast,full=actual.full,admit=actual.accepted;
        Edge result=actual.step(at,i,l.pc,l.va,width,l.value,service,l.flags,chip);
        if(target){
            bool dropped=actual.discards!=discards,refresh=actual.fast!=fast;
            int margin=0;
            int win=dropped?-1:refresh?0:actual.net.rank(offer,margin);
            if(actual.accepted!=admit){
                assert(win>=0);
                auto &q=actual.updates.back();
                const auto &h=offer.keys[win];
                assert(q.pc==h.producer&&q.e.shift==h.shift&&q.e.lag==h.lag&&q.e.base==h.base);
            }
            for(auto *s:found->second){
                for(I j=0;j<offer.n;j++)if(s->same(offer.keys[j])){
                    s->selection(offer,win,dropped,refresh,actual.full!=full);
                    break;
                }
            }
        }
        if(l.commit<begin)return;
        ++loads;
        if(result.consumer)++byForm[result.form()];
        auto src=bySource.find(l.pc);
        if(src==bySource.end())return;
        auto *p=mirror.read(l.pc);
        auto *q=actual.read(l.pc);
        assert(bool(p)==bool(q));
        if(p)assert(Learner::same(p->e,q->e) && p->e.support==q->e.support && p->published==q->published);
        auto stable=actual.lookup(l.pc,at);
        auto &ctx=actual.hist.find(l.pc,i);
        int stride=ctx.strength?ctx.stride:0;
        const Pair *pair=p?&extra[p-mirror.table.data()]:nullptr;
        if(pair)assert(pair->producer==l.pc);
        auto *returned=src->second.match(result);
        for(auto *s:src->second.sites){
            bool one=s->same(result);
            s->stable_reads+=s->same(stable);
            if(result.consumer && !one){
                ++s->alternate;
                ++src->second.rivals[{returned?returned->rank:0,s->rank}].eligible;
            }
            bool two=false;
            unsigned usable=0;
            if(pair && stride)for(const auto &r:pair->slot){
                if(!r.producer || r.published>=at || r.e.support<actual.required || width!=r.e.width)continue;
                ++usable;
                two|=s->same(r.e);
            }
            s->dual+=two && usable>1;
            s->producerStep(l,i,width,stride,one,two,period*Horizon);
        }
    }
    void emit(){
        std::cout<<"audit,"<<loads<<','<<chip.mac<<','<<actual.queries<<','<<actual.discards
                 <<','<<actual.full<<','<<actual.rejected<<','<<actual.fast;
        for(auto n:byForm)std::cout<<','<<n;
        std::cout<<'\n';
        for(auto &s:sites)s.emit();
        for(auto &kv:bySource)for(auto &v:kv.second.rivals){
            auto &z=v.second;
            std::cout<<"rival,"<<kv.first<<','<<v.first.first<<','<<v.first.second
                     <<','<<z.decrements<<','<<z.replaced<<','<<z.eligible<<'\n';
        }
    }
};

void selfTest(){
    Pair p;
    Edge a{},b{};
    a.consumer=21;a.width=4;a.shift=3;a.base=0x8000;
    b.consumer=22;b.width=4;b.shift=2;b.base=0x7000;
    Learner real;
    real.required=2;
    for(I i=1;i<=4;i++){
        Update u{11,0x4000+4*i,i,i%2?a:b,i};
        p.apply(u);
        real.updates.push_back(u);
        real.publish(i+1);
    }
    assert(!real.lookup(11,10).consumer);
    assert(p.slot[0].e.support==2 && p.slot[1].e.support==2);
    Site s;
    s.producer=11;s.consumer=21;s.shift=3;s.base=0x8000;
    Load x{11,0x4000,0,0,4,1,10,2,0,0};
    s.producerStep(x,0,4,4,false,true,1024);
    x.va+=4;x.value=7;x.commit+=10;
    s.producerStep(x,1,4,4,false,true,1024);
    Load y{21,0x8038,0,0,4,40,60,5,0,1};
    s.score(y,2,1024,27);
    assert(!s.counts[0][Two].timely);
    y.issue=44;
    s.score(y,3,1024,27);
    assert(s.counts[0][Two].exact==1 && !s.counts[0][Actual].timely);
    s.score(y,4,1024,27);
    assert(s.counts[0][Two].timely==1);
}
}
int main(int argc,char **argv){
    if(argc==1){selfTest();return 0;}
    if(argc!=6)return 1;
    Observer watch(argv[1],std::stoull(argv[3]),std::stoull(argv[4]),std::stoull(argv[5]));
    Site s;
    while(std::cin>>s.rank>>s.producer>>s.consumer>>s.shift>>s.base)watch.add(s);
    std::ifstream f(argv[2],std::ios::binary);
    if(!f)throw std::runtime_error(argv[2]);
    std::array<Load,4096> block;
    I i=0;
    while(f.read(reinterpret_cast<char*>(block.data()),sizeof(block))||f.gcount()){
        if(f.gcount()%sizeof(Load))throw std::runtime_error("partial load record");
        for(I j=0;j<f.gcount()/sizeof(Load);j++)watch.step(block[j],i++);
    }
    watch.emit();
}
