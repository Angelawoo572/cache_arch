// Calendar and readiness are imported unchanged from the frozen baseline.
#pragma once
#define BOOKING_EXTRACT_TEST
#include "booking_extract.cc"
#include <deque>
namespace rebook {
using namespace booking;
using address::Outcome;
using address::Row;
using address::Target;
using Vec=std::vector<Byte>;
struct Record {
    std::vector<Request> events;
    std::vector<Profile> pf;
    std::vector<Row> commits;
    std::vector<Target> edges;
    std::vector<Outcome> gaps;
    Dataset bus;
    Config cfg{};
    std::vector<I> query;
    I start=0,stop=UINT32_MAX;
    std::string dir,old;
    Record()=default;
    Record(const std::string &window,U period,U enable,I last,I decision,I width,I interval,I queue,bool full=false):
        dir("raw/feedback/"+window+"/"),old("raw/address/"+window+"/") {
        cfg.decision=decision;
        cfg.outputs=width;
        cfg.interval=interval;
        cfg.queue=queue;
        bus.last=last;
        bus.capacity.assign(last/16+1,2);
        U first=enable/period/16;
        for(auto e:read<Epoch>("raw/m11/"+window+"/issuer.bin"))
            if(e.epoch>=first && e.epoch-first<bus.capacity.size())
                bus.capacity[e.epoch-first]=2-e.used;
        bus.capacity[0]=0;
        events=read<Request>(dir+(full?"chooser.bin":"accepted.bin"));
        pf=read<Profile>(dir+(full?"chooser_prof.bin":"prof.bin"));
        commits=read<Row>(old+"rows.bin");
        edges=read<Target>(old+"edges.bin");
        gaps=read<Outcome>(old+"gaps.bin");
        if(std::filesystem::exists(dir+"queries.bin")) query=read<I>(dir+"queries.bin");
    }
    bool scope(I at) const {return at>=start && at<stop;}
};
struct Timing {
    I delay=0,work=0,shared=0;
    I addP=0,addF=0;
};
// A serial job can be interrupted at cycle boundaries. The existing gate has
// priority for four issue cycles after lookup on every queried event.
struct Compute {
    const Record &r;
    I free=0;
    size_t busy=0;
    U queued=0, wait=0, ticks=0, peak=0;
    std::deque<I> ends;
    explicit Compute(const Record &data):r(data){}
    I reserve(I at,Timing t) {
        I orig=readyCycle(at,Commit,r.cfg);
        if(!t.work) return orig+t.delay;
        const I begin=at+2+r.cfg.decision;
        while(!ends.empty() && ends.front()<=begin) ends.pop_front();
        if(ends.size()>=r.cfg.queue) {++queued;return UINT32_MAX;}
        I now=std::max(begin,free);
        for(I k=0;k<t.work;++k) {
            if(t.shared) {
                assert(!r.query.empty());
                while(busy<r.query.size() && r.query[busy]+2<=now) {
                    now=std::max(now,r.query[busy]+2+t.shared);
                    ++busy;
                }
            }
            ++now;
        }
        free=now;
        ends.push_back(now);
        peak=std::max<U>(peak,ends.size());
        wait+=now-begin-t.work;
        ticks+=t.work;
        return orig+t.delay+now-begin-t.work;
    }
};
struct Stats {
    U candidates=0,proposed=0,issued=0,withdrawn=0,shifted=0,late=0,pfSent=0,skipped=0;
    U pfMoves=0,actual=0,atFirst=0,delaySum=0,elapsed=0;
    U queue=0,ii=0,macDrops=0,macWait=0,macWork=0;
    U total=0,base=0,hit=0,gain=0,loss=0;
    int64_t onset=0,d32=0;
    int64_t ticks=0;
    U pfGain=0,pfLoss=0,cHits=0;
    static std::string fields(){
        return "candidates,proposals,issued,withdrawn,shifted,late,pf_sent,skipped,pf_moves,reserved,earliest,added_cycles,elapsed,queue_drops,ii_drops,compute_drops,compute_wait,work_cycles,gaps,baseline,hit,gained,lost,net,onset_net,d32_net,net_ticks,pf_gain,pf_loss,c_matches";
    }
    void print(std::ostream &s) const {
        s<<candidates<<','<<proposed<<','<<issued<<','<<withdrawn<<','<<shifted<<','<<late<<','
         <<pfSent<<','<<skipped<<','<<pfMoves<<','<<actual<<','<<atFirst<<','<<delaySum<<','<<elapsed
         <<','<<queue<<','<<ii<<','<<macDrops<<','<<macWait<<','<<macWork<<','<<total<<','<<base
         <<','<<hit<<','<<gain<<','<<loss<<','<<int64_t(gain)-int64_t(loss)<<','<<int64_t(onset)
         <<','<<int64_t(d32)<<','<<ticks<<','<<pfGain<<','<<pfLoss<<','<<cHits<<'\n';
    }
};
struct Ledger {
    const Record &r;
    Vec base,pf;
    std::vector<unsigned long long> current;
    uint64_t epoch=0;
    int service;
    std::vector<I> live;
    explicit Ledger(const Record &data,int srv=-1):r(data),base(r.gaps.size()),pf(r.gaps.size()),current(r.gaps.size()),service(srv) {
        // Recover the exact original P/F and preset C reference, including after an early split.
        Calendar old(r.bus,r.cfg);
        I pos=0;
        for(auto &x:r.events) {
            if(x.tap!=Commit && x.slot!=UINT32_MAX) {
                bool ok=old.admit(x.at,readyCycle(x.at,x.tap,r.cfg),r.bus.last,x.width);
                assert(ok && old.slots.front()==x.slot);
                if(r.scope(x.at)) for(I j=pos;j<x.end;++j) {
                    auto &e=r.pf[j];
                    if(due(e)>=old.slots[e.lane]) pf[e.id/2]|=1u<<(e.id&1);
                }
            } else if(x.tap==Commit && x.slot!=UINT32_MAX) {
                bool ok=old.admit(x.at,readyCycle(x.at,x.tap,r.cfg),r.bus.last,x.width);
                assert(ok && old.slots.front()==x.slot);
            }
            pos=x.end;
        }
        base=pf;
        I start=0;
        for(auto &q:r.commits) {
            if(r.scope(q.at)) for(I j=start;j<q.end;++j){
                auto &e=r.edges[j];
                if(e.flags&4 && due(e)>=q.slot) base[e.id/2]|=1u<<(e.id&1);
            }
            start=q.end;
        }
        for(I i=0;i<r.gaps.size();++i) if(!r.start || base[i]) live.push_back(i);
    }
    I due(const Target &e) const {return service<0 ? e.deadline : (e.issue>=I(service)?e.issue-service:0);}
    I due(const Profile &e) const {return service<0 ? e.deadline : (e.issue>=I(service)?e.issue-service:0);}
    void begin() {epoch+=16;}
    void mark(I id,bool other=false) {
        I g=id/2;
        if(current[g]<epoch) {
            current[g]=epoch;
            if(r.start && !base[g]) live.push_back(g);
        }
        current[g]|=(other?5u:1u)<<(id&1);
    }
    void finalize(Stats &a) {
        for(I i:live) {
            const auto &g=r.gaps[i];
            I mask=current[i]>=epoch ? current[i]&15:0;
            bool prev=(base[i]&g.need)==g.need, now=(mask&g.need)==g.need;
            bool was=(pf[i]&g.need)==g.need, has=((mask>>2)&g.need)==g.need;
            a.base+=prev; a.hit+=now;
            a.gain+=now&&!prev; a.loss+=prev&&!now;
            a.pfGain+=has&&!was; a.pfLoss+=was&&!has;
            int sign=int(now)-int(prev);
            a.ticks+=sign*int64_t(g.ticks);a.onset+=sign*g.onset;a.d32+=sign*g.d32;
        }
        a.total=r.start?0:r.gaps.size();
        if(r.start) while(!live.empty()&&!base[live.back()]) live.pop_back();
    }
};
// The policy reads only current state. Outcome edges are touched after the
// decision. A withdrawn proposal consumes no issuer lane. Computation still costs time.
template<class Policy>
Stats simulate(const Record &r,Ledger &out,Policy &policy,Timing t,int frozen=0,bool hold=false) {
    Stats s;
    Calendar cal(r.bus,r.cfg);
    Compute chip(r);
    out.begin();
    I ci=0,from=0;
    for(const auto &x:r.events) {
        bool use=r.scope(x.at);
        if(x.tap!=Commit) {
            I ready=readyCycle(x.at,x.tap,r.cfg)+(x.tap==Producer?t.addP:t.addF);
            if(cal.admit(x.at,ready,r.bus.last,x.width)) {
                if(use) {
                    s.pfSent+=x.width; s.actual+=x.width;
                    s.pfMoves+=cal.slots.front()!=x.slot;
                    for(I j=from;j<x.end;++j) {
                        auto &e=r.pf[j];
                        if(out.due(e)>=cal.slots[e.lane]) out.mark(e.id,true);
                    }
                }
            }
            from=x.end;
            continue;
        }
        if(x.slot==UINT32_MAX) {s.skipped+=use;continue;}
        auto &row=r.commits[ci];
        assert(row.event==x.index && row.slot==x.slot);
        const I old=readyCycle(x.at,x.tap,r.cfg);
        I ready=chip.reserve(x.at,t);
        if(use){++s.candidates; s.atFirst+=old==x.slot;}
        int d=policy.pick(ci,ready!=UINT32_MAX);
        bool send=d && ready!=UINT32_MAX;
        if(use){s.proposed+=send; s.withdrawn+=!send;}
        // A diagnostic may keep the old reservations and move only deadlines.
        bool ok=(send||frozen) && cal.admit(x.at,frozen?old:ready,r.bus.last,x.width);
        // Conservative FIFO sensitivity. Hold a speculative queue entry until
        // the abstention becomes visible. No issue token is used for the bubble.
        if(hold && !send && ready!=UINT32_MAX) {
            while(cal.head<cal.bound && cal.pending[cal.head%r.cfg.queue]<=x.at) ++cal.head;
            if(x.at>=cal.nextLaunch && cal.bound-cal.head<r.cfg.queue) {
                cal.nextLaunch=x.at+r.cfg.interval;
                cal.firstFree=std::max(cal.firstFree,ready);
                cal.pending[cal.bound++%r.cfg.queue]=cal.firstFree;
            }
        }
        I slot=ok?cal.slots[0]:UINT32_MAX;
        if(frozen && send) slot=frozen==1?std::max(x.slot,ready):x.slot+t.delay;
        policy.resolve(ci,d,ready,ok&&send?slot:UINT32_MAX);
        if(ok&&send && use) {
            ++s.issued;++s.actual;
            s.shifted+=slot!=x.slot;
            s.delaySum+=slot>x.slot?slot-x.slot:0;
            s.elapsed+=slot-x.at;
            bool success=false,late=false;
            for(I j=(ci?r.commits[ci-1].end:0);j<row.end;++j) {
                auto &e=r.edges[j];
                if(e.delta!=d) continue;
                if(out.due(e)>=slot){out.mark(e.id);success=true;}
                else late=true;
            }
            s.cHits+=success;s.late+=late&&!success;
        }
        ++ci;
    }
    assert(ci==r.commits.size());
    s.queue=cal.blockedQueue;s.ii=cal.blockedII;
    s.macDrops=chip.queued;s.macWait=chip.wait;s.macWork=chip.ticks;
    out.finalize(s);
    return s;
}
struct Fixed {
    std::vector<int8_t> actions;
    int pick(I i,bool available) const {return available?actions[i]:0;}
    void resolve(I,int,I,I) const {}
};
inline Record load(int argc,char**argv) {
    if(argc<12) throw std::runtime_error("window period enable last decision width interval queue start stop retry");
    Record d(argv[1],std::stoull(argv[2]),std::stoull(argv[3]),std::stoul(argv[4]),std::stoul(argv[5]),
        std::stoul(argv[6]),std::stoul(argv[7]),std::stoul(argv[8]),std::stoul(argv[11]));
    d.start=std::stoul(argv[9]);d.stop=std::stoul(argv[10]);
    return d;
}
} // namespace rebook
