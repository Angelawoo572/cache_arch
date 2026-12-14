// Emit a sparse *offline* graph. The front end sees only committed history,
// returns and fills. Only the evaluator may join an action to a future issue.
#include "trigger_common.hh"
#include "m9_detector.hh"
#include <deque>
#include <numeric>
#include <unordered_map>
using namespace study;
using Rel = m9::Relation;
constexpr unsigned Streams = 32;
struct Stream {
    U pc=0, va=0, pa=Never, bytes=0, value=0, stride=0;
    bool steady=false;
    Stream next(const Load &x) const {
        bool same = bytes && x.bytes == bytes && x.pc == pc;
        U d = same ? x.va - va : 0;
        return {x.pc, x.va, x.pa, x.bytes, x.value, d,
                d && d==stride && std::min(d, U(0)-d)<=4096};
    }
};
struct Root {
    Rel r;
    U pa;
    Byte d;
};
struct Action { U pc, line; Byte kind, param; };
struct Gap { U when, after; I idx, fragment; };
struct Front {
    m9::Detector detector;
    std::array<Stream, Streams> streams{};
    std::deque<std::pair<U,I>> updates;
    std::vector<Rel> active;
    std::vector<Action> actions;
    std::vector<Root> arms;
    std::vector<U> linked;
    std::vector<Action> simple;
    U nextLine=Never, nextPC=0;
    std::vector<unsigned> ds;
    U period, free=0, dropped=0, typed=0, scalar=0, armed=0;
    const std::vector<Load> &loads;

    Front(U cycle, const std::vector<Load> &data):period(cycle),loads(data){}
    Stream &slot(U pc) { return streams[(pc ^ (pc>>5)) % Streams]; }
    void publish(U t) {
        if (updates.empty() || updates.front().first>=t) return;
        do {
            const auto &x=loads[updates.front().second];
            detector.observe(x.pc,x.va,x.value,x.bytes);
            updates.pop_front();
        } while (!updates.empty() && updates.front().first<t);
        active.clear();
        detector.all([&](const Rel &r) {
            if (r.producer!=r.consumer) active.push_back(r);
        });
    }
    void retire(I id) {
        const auto &x=loads[id];
        auto &s=slot(x.pc);
        s=s.next(x);
        U start=std::max(x.commit,free);
        if (start-x.commit>64*period) { ++dropped; return; }
        updates.emplace_back(start+m9::Detector::ObserveCycles*period,id);
        free=start+period;
    }
    void value(const Rel &r, const Stream &p) {
        if (p.pc!=r.producer || p.bytes!=r.bytes) return;
        actions.push_back({r.consumer,r.apply(p.value)>>6,Scalar,0});
        linked.push_back(r.consumer);
        ++scalar;
        if (!p.steady || p.pa==Never) return;
        for (auto d:ds) {
            U va=p.va+p.stride*d;
            if ((va>>12)!=(p.va>>12) || va%p.bytes) continue;
            arms.push_back({r,(p.pa & ~U(4095))+(va&4095),Byte(d)});
            ++armed;
        }
    }
    void prepare(unsigned tap, const Load *x, const Line *f) {
        actions.clear(); arms.clear(); linked.clear();
        bool hasType=false;
        for (const auto &r:active) {
            auto &s=slot(r.producer);
            if (tap==Commit) {
                if (r.consumer==x->pc) value(r,s);
            } else if (tap==Producer) {
                if (r.producer!=x->pc || r.bytes!=x->bytes) continue;
                value(r,s.next(*x));
            } else {
                bool typedHere=s.pc==r.producer && s.bytes==r.bytes &&
                    s.pa!=Never && (s.pa>>12)==(f->pa>>12);
                hasType |= typedHere;
                if (typedHere) linked.push_back(r.consumer);
                for (unsigned off=0; off<64; off+=r.bytes)
                    actions.push_back({r.consumer,r.apply(field(*f,off,r.bytes))>>6,
                                       Byte(typedHere ? Typed : Untyped),Byte(off/r.bytes)});
            }
        }
        typed+=hasType;
    }

    // Fixed choices are made here, before the evaluator examines any target.
    // A takes one stable, next-line step. B takes the first distinct legal
    // scalar or typed projections in detector slot and field order.
    void choose(unsigned tap,const Load *x,I c,unsigned maxK) {
        simple.clear();
        for (const auto &a:actions) {
            if(a.kind==Untyped || a.line<64 || a.line>=(U(1)<<41)) continue;
            bool seen=false;
            for(const auto &b:simple) seen|=a.line==b.line;
            if(!seen) simple.push_back(a);
            if(simple.size()==maxK) break;
        }
        nextLine=Never;
        if(tap==Fill && !c) return;
        nextPC=tap==Commit?x->pc:(tap==Producer?linked.front():loads[c-1].pc);
        const auto &s=slot(nextPC);
        if(s.pc!=nextPC || !s.steady) return;
        U units=std::min(s.stride,U(0)-s.stride);
        U bytes=s.stride==units?64-(s.va&63):(s.va&63)+1;
        U va=s.va+ceilDiv(bytes,units)*s.stride;
        if(va<4096 || va>=(U(1)<<47)) return;
        nextLine=va>>6;
    }
};

// Model a plan which waits for an exact future Fast root. No payload enters
// the plan at creation. The verifier resolves it on the first matching fill.
struct Resolver {
    const std::vector<Line> &fills;
    std::unordered_map<U,std::vector<I>> byLine;
    Resolver(const std::vector<Line> &f):fills(f) {
        for (I i=0;i<f.size();++i) byLine[f[i].pa].push_back(i);
    }
    struct Result { U pc,line,tick; Byte d; };
    std::vector<Result> hits;
    void resolve(const std::vector<Root> &plans,U now,U span) {
        hits.clear();
        for (const auto &p:plans) {
            auto it=byLine.find(p.pa & ~U(63));
            if (it==byLine.end()) continue;
            const auto &v=it->second;
            auto j=std::upper_bound(v.begin(),v.end(),now,
                                    [&](U t,I i){return t<fills[i].tick;});
            if (j==v.end()) continue;
            const auto &f=fills[*j];
            if (f.tick-now>span) continue;
            U x=field(f,p.pa & 63,p.r.bytes);
            hits.push_back({p.r.consumer,p.r.apply(x)>>6,f.tick,p.d});
        }
    }
};

// A demand consumes a line at most once. Even a non-gap issue between tap
// and target stops credit. The first ordinal wins simultaneous issues.
std::vector<Gap> targets(const std::vector<Load> &loads,const std::vector<Byte> &fragments) {
    std::vector<I> ix;
    for (I i=0;i<loads.size();++i) if (loads[i].issue) ix.push_back(i);
    std::sort(ix.begin(),ix.end(),[&](I i,I j) {
        return std::tie(loads[i].issue,i)<std::tie(loads[j].issue,j);
    });
    std::unordered_map<U,U> last;
    std::vector<Gap> result;
    for (auto i:ix) {
        const auto &x=loads[i];
        // Both lines block reuse, including a second line on another page.
        // Match virtual lines within this single-address-space execution.
        for (I part=0;part<=(x.bytes && !x.whole());++part) {
            U &prev=last[(x.va>>6)+part];
            if (x.gap() && x.bytes && (fragments[i] & (1<<part)) && x.issue>prev)
                result.push_back({x.issue,prev,i,part});
            prev=x.issue;
        }
    }
    return result;
}

#ifndef M11_TEST
int main(int argc,char **argv) {
    if (argc<8) throw std::runtime_error("directory period enable_tick span_cycles max_pages max_fixed_outputs D...");
    std::string dir=std::string(argv[1])+"/";
    U period=std::stoull(argv[2]), begin=std::stoull(argv[3]), span=period*std::stoull(argv[4]);
    unsigned pages=std::stoul(argv[5]);
    assert(period && span<=UINT32_MAX && pages<=254);
    auto l=read<Load>(dir+"load.bin");
    auto f=read<Line>(dir+"fill.bin");
    auto fragments=read<Byte>(dir+"fragments.bin");
    assert(fragments.size()==l.size() && l.size()<(1u<<31));
    auto gaps=targets(l,fragments);
    Resolver resolver(f);
    Front front(period,l);
    unsigned maxK=std::stoul(argv[6]);
    assert(maxK>0 && maxK<255);
    std::array<U,3> directCount{};
    std::vector<std::array<U,3>> fixedCount(maxK+1);
    for (int i=7;i<argc;++i) {
        auto d=std::stoul(argv[i]); assert(d && d<=255); front.ds.push_back(d);
    }
    std::vector<std::pair<U,I>> returns;
    for (I i=0;i<l.size();++i) {
        U t=l[i].issue+l[i].service;
        if (l[i].whole() && l[i].service && t>=begin) returns.emplace_back(t,i);
    }
    std::sort(returns.begin(),returns.end());
    std::ofstream out(dir+"events.bin",std::ios::binary);
    std::vector<Match> matches;
    std::array<U,3> events{}, matched{}, edges{};
    I c=0,p=0,h=0,lo=0,hi=0;
    while(c<l.size() || p<returns.size() || h<f.size()) {
        U ct=c<l.size()?l[c].commit:Never, pt=p<returns.size()?returns[p].first:Never;
        U ft=h<f.size()?f[h].tick:Never, now=std::min({ct,pt,ft});
        // Fills and returns cannot see a same-tick commit. At a commit the
        // history includes the current address and all earlier commit slots.
        unsigned tap=now==ft?Fill:(now==pt?Producer:Commit);
        I id=tap==Fill?h++:(tap==Producer?returns[p++].second:c++);
        const Load *x=tap==Fill?nullptr:&l[id];
        front.publish(now);
        if (tap==Commit) front.retire(id);
        front.prepare(tap,x,tap==Fill?&f[id]:nullptr);
        if (tap==Producer && front.linked.empty()) continue;
        ++events[tap];
        front.choose(tap,x,c,maxK);
        directCount[tap]+=front.nextLine!=Never;
        ++fixedCount[front.simple.size()][tap];
        while (lo<gaps.size() && gaps[lo].when<=now) ++lo;
        hi=std::max(hi,lo);
        while (hi<gaps.size() && gaps[hi].when-now<=span) ++hi;
        if (lo==hi) continue;
        resolver.resolve(front.arms,now,span);
        matches.clear();
        for (I j=lo;j<hi;++j) {
            const auto &g=gaps[j];
            if (g.after>=now || (tap!=Fill && id>=g.idx)) continue;
            const auto &y=l[g.idx];
            if (tap==Commit && x->pc!=y.pc) continue;
            if (tap==Producer && std::find(front.linked.begin(),front.linked.end(),y.pc)==front.linked.end()) continue;
            U line=(y.va>>6)+g.fragment;
            I target=g.idx+g.fragment*I(l.size());
            Byte age=0,delta=0;
            for (I k=1;k<=std::min(pages,c);++k)
                if ((l[c-k].va>>12)==(line>>6)) {age=k;break;}
            if (x) {
                U anchor=x->va>>6;
                U diff=std::max(anchor,line)-std::min(anchor,line);
                if (diff<=127) delta=Byte(diff);
            }
            bool related=std::find(front.linked.begin(),front.linked.end(),y.pc)!=front.linked.end();
            bool chose=front.nextLine==line && (tap==Fill || y.pc==front.nextPC);
            if (age || delta || chose)
                matches.push_back({target,0,age,delta,Direct,Byte(related+2*chose)});
            for(unsigned k=0;k<front.simple.size();++k) {
                const auto &a=front.simple[k];
                if (a.pc==y.pc && a.line==line)
                    matches.push_back({target,0,0,0,Fixed,Byte(k)});
            }
            Byte mode=0, slot=0;
            for (const auto &a:front.actions) {
                if (a.pc!=y.pc || a.line!=line) continue;
                if (!mode || a.kind<mode || (a.kind==mode && a.param<slot)) {
                    mode=a.kind; slot=a.param;
                }
            }
            if (mode) matches.push_back({target,0,0,0,mode,slot});
            for (const auto &r:resolver.hits) {
                if (r.pc==y.pc && r.line==line && r.tick<y.issue)
                    matches.push_back({target,I(r.tick-now),0,0,Armed,r.d});
            }
        }
        if (matches.empty()) continue;
        ++matched[tap]; edges[tap]+=matches.size();
        Header hd{now,I(events[tap]-1),c,I(matches.size()),tap};
        out.write(reinterpret_cast<char*>(&hd),sizeof hd);
        out.write(reinterpret_cast<char*>(matches.data()),matches.size()*sizeof(Match));
    }
    out.close();
    if (!out) throw std::runtime_error("graph write failed");
    std::ofstream choices(dir+"choices.csv");
    choices<<"tap,b_candidates,triggers,a_proposals\n";
    for(unsigned i=0;i<3;++i)
        for(unsigned k=0;k<=maxK;++k)
            choices<<i<<','<<k<<','<<fixedCount[k][i]<<','<<(k?0:directCount[i])<<'\n';
    std::ofstream stats(dir+"taps.csv");
    stats<<"tap,events,matched,edges,loads,valid_fragments,returns,typed_fills,scalar_candidates,armed_candidates,skipped_updates\n";
    for (unsigned i=0;i<3;++i)
        stats<<i<<','<<events[i]<<','<<matched[i]<<','<<edges[i]<<','<<l.size()<<','<<gaps.size()
             <<','<<returns.size()<<','<<front.typed<<','<<front.scalar<<','<<front.armed<<','<<front.dropped<<'\n';
}
#endif
