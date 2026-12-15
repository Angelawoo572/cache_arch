// Reuse the frozen A/P/F calendar. Only the two scalar B legs are new.
#include "distance_policy.hh"
#include <queue>

namespace relation {
using namespace dist;
struct Trigger {
    I at,ordinal;
    U root,payload;
    I service,gate;
};
struct Answer { I id,due; };
static_assert(sizeof(Trigger)==32 && sizeof(Answer)==8);

struct Trace {
    std::vector<Trigger> q;
    std::vector<Answer> labels;
    Trace()=default;
    Trace(const std::string &path,I distance) {
        auto suffix=std::to_string(distance)+".bin";
        q=read<Trigger>(path+"requests_"+suffix);
        labels=read<Answer>(path+"answers_"+suffix);
        assert(q.size()==labels.size());
        assert(std::is_sorted(q.begin(),q.end(),[](auto &a,auto &b){return a.at<b.at;}));
    }
};

struct Spec {
    I distance=0,step=1,entries=0,gate=0,transform=0,service=0,translation=3;
};
struct Result {
    U triggers=0,allowed=0,selected=0,roots=0,reuses=0,noRoom=0,rootBlocked=0;
    U invalid=0,duplicates=0,childBlocked=0,children=0,depth=0,acceptedC=0,pf=0;
    U matches=0,unique=0,newNames=0,recovered=0,add=0,lost=0,total=0,base=0;
    int64_t ticks=0;
    std::vector<Byte> hit,via;
    explicit Result(size_t n):hit(n),via(n){}
    static void header() {
        std::cout<<"key,triggers,allowed,selected,roots,reuses,full,root_blocked,invalid,duplicates,"
            "child_blocked,children,peak,issued_c,issued_pf,matches,unique_b,fresh_b,rescued_b,"
            "gained,lost,net,ticks,base,hit\n";
    }
    void show(std::string key) const {
        std::cout<<key<<','<<triggers<<','<<allowed<<','<<selected<<','<<roots<<','<<reuses<<','
            <<noRoom<<','<<rootBlocked<<','<<invalid<<','<<duplicates<<','<<childBlocked<<','
            <<children<<','<<depth<<','<<acceptedC<<','<<pf<<','<<matches<<','<<unique<<','
            <<newNames<<','<<recovered<<','<<add<<','<<lost<<','<<int64_t(add)-int64_t(lost)
            <<','<<ticks<<','<<base<<','<<total<<'\n';
    }
    void measure(const Record &r,const Result &reference) {
        for(I j=0;j<hit.size();++j) {
            Byte need=r.gaps[j].need;
            bool prior=(reference.hit[j]&need)==need;
            bool other=(hit[j]&need)==need;
            bool now=((hit[j]|via[j])&need)==need;
            bool b=(via[j]&need)==need;
            base+=prior;total+=now;
            unique+=b;newNames+=b&&!prior;recovered+=b&&!other;
            add+=now&&!prior;lost+=!now&&prior;
            ticks+=int64_t(r.gaps[j].ticks)*(int(now)-int(prior));
        }
    }
};

struct Buffer {
    struct Entry { U line=0; I ready=0; };
    std::vector<Entry> data;
    explicit Buffer(I n):data(n){}
    I find(U line) const {
        for(auto &e:data) if(e.line==line) return e.ready;
        return 0;
    }
    Entry *victim(I now) {
        auto i=std::min_element(data.begin(),data.end(),[](auto &a,auto &b){return a.ready<b.ready;});
        return i!=data.end() && i->ready<=now? &*i:nullptr;
    }
};

// A plan waits in the bounded queue until a word is available. A lookup hit
// before the first response joins it. Fresh roots and children both consume
// actual issue tokens. A rejected plan cannot produce another request.
struct Planner {
    using Waiting=std::pair<I,I>;
    std::priority_queue<Waiting,std::vector<Waiting>,std::greater<Waiting>> pending;
    const Record &r;
    const Trace &t;
    const Spec z;
    Result &s;
    Calendar &cal;
    Buffer lines;
    Recent children;
    I next=0;
    U count=0;
    Planner(const Record &record,const Trace &trace,Spec spec,Result &out,Calendar &issuer):
        r(record),t(trace),z(spec),s(out),cal(issuer),lines(z.entries){}
    I source() const {
        return next==t.q.size()?UINT32_MAX:t.q[next].at+2+r.cfg.decision;
    }
    I response() const {return pending.empty()?UINT32_MAX:pending.top().first;}
    void enqueue() {
        I now=source(),id=next++;
        const auto &q=t.q[id];
        bool scope=r.scope(q.at);
        s.triggers+=scope;
        if(z.gate && !q.gate) return;
        s.allowed+=scope;
        if(count++%z.step) return;
        s.selected+=scope;
        if(pending.size()>=r.cfg.queue) {s.noRoom+=scope;return;}
        I ready=now;
        if(z.distance) {
            U line=q.root>>6;
            if(I at=lines.find(line)) {
                s.reuses+=scope;
                ready=std::max(now,at);
            } else {
                auto *entry=lines.victim(now);
                if(z.entries && !entry) {s.noRoom+=scope;return;}
                if(!cal.admit(now,now+1+z.translation+1,r.bus.last,1)){s.rootBlocked+=scope;return;}
                s.roots+=scope;
                ready=cal.slots.front()+(z.service?z.service:q.service);
                if(entry) *entry={line,ready};
            }
        }
        pending.emplace(ready,id);
        s.depth=std::max<U>(s.depth,pending.size());
    }
    void issue() {
        auto [now,id]=pending.top();
        pending.pop();
        const auto &q=t.q[id];
        bool scope=r.scope(q.at);
        // This is the first place the predicted child and payload validity are read.
        U target=q.payload>>6;
        if(!target) {s.invalid+=scope;return;}
        if(std::find(children.line.begin(),children.line.end(),target)!=children.line.end()){
            s.duplicates+=scope;return;
        }
        if(!cal.admit(now,now+z.transform+z.translation+1,r.bus.last,1)){
            s.childBlocked+=scope;return;
        }
        children.push(target);
        if(!scope) return;
        ++s.children;
        const auto &answer=t.labels[id];
        if(answer.id!=UINT32_MAX && answer.due>=cal.slots.front()) {
            ++s.matches;
            s.via.at(answer.id/2)|=1u<<(answer.id&1);
        }
    }
    void before(I limit) {
        while(std::min(source(),response())<limit) {
            if(response()<=source()) issue();
            else enqueue();
        }
    }
};

struct CommitPath {
    Shape bank{};
    int cutoff=0;
    Timing time;
    std::string family,model;
    bool hold=false;
};

Result replay(const Record &r,const Source &src,const CommitPath &path,
              const Trace &trace,Spec spec) {
    Result s(r.gaps.size());
    Calendar cal(r.bus,r.cfg);
    Planner b(r,trace,spec,s,cal);
    Compute chip(r);
    Policy a(r,path.bank,src);
    if(path.family!="off") a.model.load(path.family,path.model,path.bank,path.cutoff);
    I ci=0,from=0;
    for(const auto &x:r.events) {
        // At ties, the original path has priority over new root work.
        b.before(x.at);
        bool use=r.scope(x.at);
        I ready=readyCycle(x.at,x.tap,r.cfg);
        if(x.tap!=Commit) {
            if(cal.admit(x.at,ready,r.bus.last,x.width) && use) {
                s.pf+=x.width;
                for(I j=from;j<x.end;++j) {
                    auto &e=r.pf[j];
                    if(e.deadline>=cal.slots[e.lane]) s.hit.at(e.id/2)|=1u<<(e.id&1);
                }
            }
            from=x.end;
            continue;
        }
        auto &row=r.commits.at(ci);
        assert(row.event==x.index && row.slot==x.slot);
        if(path.family=="off") {++ci;continue;}
        ready=chip.reserve(x.at,path.time);
        int d=a.pick(ci,ready!=UINT32_MAX);
        // Keep the same conservative refusal timing as the capacity sweep.
        bool sent=d && cal.admit(x.at,ready,r.bus.last,x.width);
        if(!d && path.hold && ready!=UINT32_MAX) {
            while(cal.head<cal.bound && cal.pending[cal.head%r.cfg.queue]<=x.at) ++cal.head;
            if(x.at>=cal.nextLaunch && cal.bound-cal.head<r.cfg.queue) {
                cal.nextLaunch=x.at+r.cfg.interval;
                cal.firstFree=std::max(cal.firstFree,ready);
                cal.pending[cal.bound++%r.cfg.queue]=cal.firstFree;
            }
        }
        I slot=sent?cal.slots.front():UINT32_MAX;
        a.resolve(ci,d,ready,slot);
        if(sent && use) {
            ++s.acceptedC;
            for(I j=ci?r.commits[ci-1].end:0;j<row.end;++j) {
                auto &e=r.edges[j];
                if(e.delta==d && e.deadline>=slot) s.hit.at(e.id/2)|=1u<<(e.id&1);
            }
        }
        ++ci;
    }
    assert(ci==r.commits.size());
    b.before(UINT32_MAX);
    return s;
}
} // namespace relation

#ifndef ROOT_REPLAY_TEST
int main(int argc,char **argv) {
    using namespace relation;
    auto r=load(argc,argv);
    Source src(r);
    CommitPath pathA;
    auto &bank=pathA.bank;
    I distance;
    std::cin>>bank.bins>>bank.width>>bank.stride>>bank.depth>>bank.decay>>bank.slots>>bank.horizon
            >>pathA.cutoff>>pathA.time.delay>>distance>>pathA.family>>pathA.model
            >>pathA.time.work>>pathA.time.shared>>pathA.hold;
    if(!std::cin || !distance) throw std::runtime_error("missing commit policy");
    std::string path=std::string("raw/relation/")+argv[1]+"/";
    Trace none,returned(path,0),roots(path,distance);
    auto ref=replay(r,src,pathA,none,Spec{});
    ref.measure(r,ref);
    relation::Result::header();
    ref.show("base");
    Spec z;
    std::string name;
    while(std::cin>>name>>z.distance>>z.step>>z.entries>>z.gate>>z.transform>>z.service>>z.translation) {
        assert(z.step && (!z.distance || z.distance==distance));
        auto a=replay(r,src,pathA,z.distance?roots:returned,z);
        a.measure(r,ref);
        a.show(name);
    }
    if(!std::cin.eof()) throw std::runtime_error("bad root replay query");
}
#endif
