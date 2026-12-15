// Cache-independent, cycle-scheduled M9 machinery. Addresses are bytes.
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <deque>
#include <limits>
#include <map>
#include <stdexcept>

#include "m9_detector.hh"

namespace m9 {
using Word = uint64_t;
constexpr Word Never = std::numeric_limits<Word>::max();
constexpr Word line(Word a) { return a & ~Word(63); }
enum Starts : unsigned { Step=1, Line=2, Fill=4, Return=8 };
struct Config {
    unsigned starts, distance, depth, width, budget;
    unsigned lifetime=1024;
};

// Meter at packet handoff. Both conventional engines keep their own queues.
// A blocked port must announce its next eligible cycle to the cache.
class Meter {
    unsigned limit, used=0;
    Word epoch=Never;
  public:
    explicit Meter(unsigned budget) : limit(budget) {}
    Word eligible(Word now) const {
        return limit && epoch==now/16 && used>=limit ? (epoch+1)*16 : now;
    }
    bool take(Word now) {
        if (eligible(now)!=now) return false;
        if (epoch!=now/16) { epoch=now/16; used=0; }
        ++used;
        return true;
    }
};
enum LearnedSource : unsigned { LocalPlan=16, PointerPlan=32, ChildPlan=64 };
enum class State { Missing, Pending, Resident, Conflict };
enum class Xlat { Hit, Miss, Fault };

struct Port {
    virtual ~Port() = default;
    virtual State probe(Word pa) = 0;
    // Returns false if absent, not readable or not ready at the read cycle.
    virtual bool read(Word pa, unsigned bytes, Word &value) = 0;
    virtual Xlat translate(Word va, Word pc, Word &pa) = 0;
    // For x86 SE, defer the side-effecting access until translation service
    // completes. A mock with a fixed mapping may already have returned PA.
    virtual bool finishTranslation(Word,Word,Word &,bool) { return true; }
    virtual void wake(Word cycle) = 0;
    virtual void packetReady(Word cycle) = 0;
    virtual void trace(unsigned stage, unsigned why, Word id, Word seq,
                       Word address, bool physical) = 0;
    virtual void seen(const Relation &r) = 0;
};
struct Counters {
    Word observations=0, skipped_observations=0, trigger_drops=0;
    Word step=0, opened=0, filled=0, returned=0, untyped_fills=0;
    Word xlat_hits=0, xlat_misses=0, xlat_faults=0, xlat_busy=0;
    Word xlat_rejected=0, probe_busy=0;
    Word probes=0, read_attempts=0, reads=0, retries=0, expired=0;
    Word jobs_full=0, issue_full=0, present=0, inflight=0, duplicates=0;
    Word max_jobs=0, max_queue=0, contradictions=0, feedback_lost=0;
    Word hops[4]{};
};
struct Request {
    Word id, seq, pa, rel, expires, ready;
    unsigned hop, source;
    Word va=0;
};

class Engine {
    enum Op { Observe, Feedback, Root, Tap, Link, Translate, Probe, Read, Wait };
    struct Job {
        Op op;
        Word pc=0, va=0, pa=0, seq=0, expires=0, value=0, id=0, rel=0;
        unsigned bytes=0, hop=0, source=0, lanes=1;
        int displacement=0;
        std::array<Relation,2> chain{};
    };
    struct Stream {
        Word pc=0, va=0, ppn=0, delta=0;
        unsigned bytes=0;
        bool valid=false, steady=false;
    };
    Config cfg;
    Port &port;
    Detector detector;
    std::array<Stream,32> streams{};
    std::multimap<Word,Job> jobs;
    std::deque<Request> out;
    Word nextId=0, trainFree=0, triggerFree=0, lookupFree=0, xlatFree=0;
    Word probeFree=0, readFree=0, linkFree=0, recheckFree=0;
    Word nextPlan=0, planEpoch=0, quotaUsed=0;
    unsigned planInterval=0, planLimit=0, planQueue=Queue;
    bool permitLaunch(Word now) {
        if (planEpoch!=now/cfg.lifetime) {planEpoch=now/cfg.lifetime;quotaUsed=0;}
        if (now<nextPlan || (planLimit && quotaUsed>=planLimit)) return false;
        nextPlan=now+planInterval;
        ++quotaUsed;
        return true;
    }
    static constexpr unsigned Slots=96, Queue=32;
    static constexpr unsigned HitCycles=2, MissCycles=32, ReadCycles=10;
    static constexpr unsigned LinkCycles=2, Retry=16;
    static unsigned index(Word pc) { return (pc ^ (pc>>5)) & 31; }

    void log(const Job &j, unsigned stage, unsigned reason, bool physical) {
        port.trace(stage,reason,j.id,j.seq,physical ? j.pa : j.va,physical);
    }
    bool enqueue(Word due, Job j) {
        if (jobs.size()>=Slots) { ++stats.jobs_full; return false; }
        jobs.emplace(due,j);
        stats.max_jobs=std::max<Word>(stats.max_jobs,jobs.size());
        port.wake(due);
        return true;
    }
    // Stages reserve their own pipelined port. A job never reserves a port
    // after its deadline. A rejected job cannot acquire an unbounded backlog.
    bool schedule(Word now, Job j, Op op, Word &free, unsigned latency) {
        const Word start=std::max(now,free);
        j.op=op;
        if (start+latency>j.expires) { ++stats.expired; return false; }
        if (!enqueue(start+latency,j)) return false;
        free=start+1;
        return true;
    }
    bool hasRelation(Word pc, unsigned bytes=0) const {
        bool found=false;
        detector.each(pc,[&](const Relation &r){found |= !bytes || r.bytes==bytes;});
        return found;
    }
    void request(Word now, Job j) {
        j.id=++nextId;
        log(j,1,0,false);
        if (j.va<4096 || j.va>=(Word(1)<<47)) {
            ++stats.xlat_faults;
            log(j,2,6,false);
            return;
        }
        stats.xlat_busy+=std::max(now,xlatFree)-now;
        if (!schedule(now,j,Translate,xlatFree,1)) log(j,2,4,false);
    }
    void root(Word now, Job j) {
        auto &s=streams[index(j.pc)];
        const bool prior=s.valid && s.pc==j.pc && s.bytes==j.bytes;
        const Word delta=j.va-s.va;
        const bool steady=prior && delta && delta==s.delta &&
                          (delta<=4096 || Word(0)-delta<=4096);
        bool newLine=!prior || line(s.va)!=line(j.va);
        s={j.pc,j.va,j.pa>>12,prior ? delta : 0,j.bytes,true,steady};
        if (!hasRelation(j.pc,j.bytes)) return;
        if ((cfg.starts&Step) && steady) {
            Job stepped=j;
            stepped.va+=delta*cfg.distance;
            stepped.source=Step;
            ++stats.step;
            request(now,stepped);
        }
        if ((cfg.starts&Line) && newLine) {
            ++stats.opened;
            const Word stride=(steady && delta<64) ? delta : j.bytes;
            for (unsigned i=1;i<=cfg.width;++i) {
                Job f=j;
                f.pa+=stride*i;
                if (line(f.pa)!=line(j.pa) || (f.pa&63)+j.bytes>64) break;
                f.source=Line;
                f.lanes=1;
                schedule(now,f,Read,readFree,ReadCycles);
            }
        }
        if (cfg.starts&Return) {
            ++stats.returned;
            j.source=Return;
            expand(now,j,j.value);
        }
    }
    // A fill has no oracle PC. Only type it using a previously observed
    // producer on this physical page. Never start anew on our own fills.
    void tap(Word now, const Job &j) {
        unsigned remaining=cfg.width;
        for (const auto &s:streams) {
            if (!s.valid || s.ppn!=(j.pa>>12) || !hasRelation(s.pc,s.bytes))
                continue;
            Word stride=s.steady && s.delta>=s.bytes && s.delta<=64 ?
                        s.delta : s.bytes;
            Word off=(s.va&63)%stride;
            for (;off+s.bytes<=64 && remaining;off+=stride) {
                Job f=j;
                f.pc=s.pc; f.pa=line(j.pa)+off; f.bytes=s.bytes;
                f.source=Fill;
                schedule(now,f,Read,readFree,ReadCycles);
                --remaining;
            }
            if (!remaining) break;
        }
        if (remaining==cfg.width) ++stats.untyped_fills;
        else ++stats.filled;
    }
    void expand(Word now, const Job &j, Word value) {
        // Both edges are snapshots taken at authorization. The payload is
        // available only after the translated line has actually returned.
        if (j.hop<j.chain.size() && j.chain[j.hop].bytes) {
            const auto &r=j.chain[j.hop];
            Job child=j;
            child.va=r.apply(value);
            child.source=ChildPlan;
            child.pc=r.consumer;
            child.hop++;
            child.bytes=child.hop<j.chain.size()?j.chain[child.hop].bytes:0;
            child.id=0;
            schedule(now,child,Link,linkFree,LinkCycles);
            return;
        }
        if (j.source==PointerPlan) {
            // Only return here from an authorized root with live cache data.
            if (value<4096 || value>=(Word(1)<<47)) return;
            Job child=j;
            child.source=ChildPlan;
            child.va=value+int64_t(j.displacement);
            child.hop=1; child.bytes=0; child.id=0;
            schedule(now,child,Link,linkFree,LinkCycles);
            return;
        }
        if (j.hop>=cfg.depth) return;
        // Split only at a single stepped root or return. A line/fill lane
        // and every subsequent link each continue through one relation.
        unsigned left=j.lanes;
        detector.each(j.pc,[&](const Relation &r){
            if (!left || (j.bytes && j.bytes!=r.bytes)) return;
            Job child=j;
            child.va=r.apply(value);
            child.pc=r.consumer; child.bytes=0; child.rel=r.id();
            child.hop=j.hop+1; child.lanes=1;
            port.seen(r);
            --left;
            schedule(now,child,Link,linkFree,LinkCycles);
        });
    }
    bool queued(Word pa) const {
        for (const auto &q:out) if (q.pa==line(pa)) return true;
        return false;
    }
    void waitForLine(Word now, Job j) {
        j.op=Wait;
        if (now+Retry>j.expires) ++stats.expired;
        else enqueue(now+Retry,j);
    }
    void admit(Word now, Job j) {
        ++stats.probes;
        const auto state=port.probe(line(j.pa));
        const bool duplicate=queued(j.pa);
        if (state==State::Conflict) {
            ++stats.contradictions; log(j,2,2,true); return;
        }
        if (state==State::Resident) {
            ++stats.present; log(j,2,1,true);
        } else if (state==State::Pending) {
            ++stats.inflight; log(j,2,2,true);
        } else if (duplicate) {
            ++stats.duplicates; log(j,2,3,true);
        } else if (out.size()>=planQueue) {
            ++stats.issue_full; log(j,2,4,true); return;
        } else {
            out.push_back({j.id,j.seq,line(j.pa),j.rel,j.expires,now+1,j.hop,j.source,j.va});
            stats.max_queue=std::max<Word>(stats.max_queue,out.size());
            log(j,3,0,true);
            port.packetReady(now+1);
        }
        if (j.source!=PointerPlan && !(j.source==ChildPlan && j.bytes) &&
            (j.source>=LocalPlan || j.hop>=cfg.depth || !hasRelation(j.pc))) return;
        if (state==State::Resident)
            schedule(now,j,Read,readFree,ReadCycles);
        else
            waitForLine(now,j);
    }
    void run(Word now, Job j) {
        switch (j.op) {
          case Observe:
            detector.observe(j.pc,j.va,j.value,j.bytes);
            ++stats.observations;
            detector.all([&](const Relation &r){ port.seen(r); });
            break;
          case Feedback:
            detector.feedback(j.rel,j.value!=0);
            break;
          case Root: root(now,j); break;
          case Tap: tap(now,j); break;
          case Link:
            if(j.source>=LocalPlan && now<nextPlan){
                enqueue(nextPlan,j);break;
            }
            if(j.source>=LocalPlan && !permitLaunch(now)){++stats.trigger_drops;break;}
            request(now,j); break;
          case Translate: {
            auto result=port.translate(j.va,j.pc,j.pa);
            if (result==Xlat::Fault) {
                ++stats.xlat_faults; log(j,2,6,false); break;
            }
            const bool hit=result==Xlat::Hit;
            if (hit) ++stats.xlat_hits; else ++stats.xlat_misses;
            j.op=Probe;
            j.value=hit;
            const Word due=now+(hit?HitCycles:MissCycles);
            if (due>j.expires) { ++stats.expired; log(j,2,8,false); }
            else if (!enqueue(due,j)) log(j,2,4,false);
            break;
          }
          case Probe:
          case Wait: {
            if (now<probeFree) {
                ++stats.probe_busy;
                if (probeFree>j.expires) {
                    ++stats.expired;
                    if (j.op==Probe) log(j,2,8,false);
                } else {
                    enqueue(probeFree,j);
                }
                break;
            }
            probeFree=now+1;
            if (j.op==Probe) {
                if (port.finishTranslation(j.va,j.pc,j.pa,j.value!=0)) {
                    admit(now,j);
                } else {
                    ++stats.xlat_rejected;
                    log(j,2,6,false);
                }
                break;
            }
            ++stats.probes;
            const auto state=port.probe(line(j.pa));
            if (state==State::Resident)
                schedule(now,j,Read,readFree,ReadCycles);
            else if (state==State::Pending || queued(j.pa)) {
                ++stats.retries;
                waitForLine(now,j);
            }
            break;
          }
          case Read: {
            if (!j.bytes) detector.each(j.pc,[&](const Relation &r){
                if (!j.bytes) j.bytes=r.bytes;
            });
            if (!j.bytes || (j.pa&63)+j.bytes>64) break;
            ++stats.read_attempts;
            Word value=0;
            if (port.read(j.pa,j.bytes,value)) {
                ++stats.reads;
                expand(now,j,value);
            } else if (port.probe(line(j.pa))==State::Resident) {
                ++stats.retries;
                schedule(now,j,Read,readFree,ReadCycles);
            }
            break;
          }
        }
    }
  public:
    Counters stats{};
    Engine(Config c,Port &p) : cfg(c),port(p) {
        if (c.depth<1 || c.depth>3 || !c.width || c.width>16 ||
            !c.distance || c.distance>128 || !c.lifetime || c.starts>15)
            throw std::invalid_argument("invalid M9 traversal limits");
    }
    void wakePlan(Word due) {port.wake(due);}
    void learnedLimits(unsigned spacing,unsigned capacity,unsigned budget) {
        planInterval=spacing;planQueue=capacity;planLimit=budget;
    }
    // The caller supplies an already authorized address at its result time.
    bool predict(Word start,Word ready,Word pc,Word va,Word seq,
                 bool root,int displacement=0) {
        Job j{Link};
        j.pc=pc;j.va=va;j.seq=seq;j.expires=start+cfg.lifetime;
        j.source=root?PointerPlan:LocalPlan;
        j.displacement=displacement;
        j.bytes=root?8:0;
        if(ready>=j.expires || ready<=start) {++stats.expired;return false;}
        return enqueue(ready,j);
    }
    bool predictChain(Word start,Word ready,Word pc,Word va,Word seq,
                      Relation first,Relation second) {
        Job j{Link};
        j.pc=pc;j.va=va;j.seq=seq;j.expires=start+cfg.lifetime;
        j.source=PointerPlan;j.bytes=first.bytes;j.chain={first,second};
        if(ready>=j.expires || ready<=start) {++stats.expired;return false;}
        return enqueue(ready,j);
    }
    void commit(Word now,Word pc,Word va,Word value,unsigned bytes) {
        if (!cfg.starts) return;
        Job j{Observe,pc,va,0,0,now+64,value,0,0,bytes};
        if (!schedule(now,j,Observe,trainFree,Detector::ObserveCycles))
            ++stats.skipped_observations;
    }
    void complete(Word now,Word pc,Word va,Word pa,Word value,unsigned bytes,Word seq) {
        if (!cfg.starts || !bytes || bytes>8 || (pa&63)+bytes>64) return;
        Job j{Root,pc,va,pa,seq,now+cfg.lifetime,value,0,0,bytes,0,0,cfg.width};
        if (!schedule(now,j,Root,triggerFree,Detector::LookupCycles))
            ++stats.trigger_drops;
    }
    void fill(Word now, Word pa) {
        if (!(cfg.starts&Fill)) return;
        Job j{Tap,0,0,line(pa),0,now+cfg.lifetime};
        if (!schedule(now,j,Tap,lookupFree,Detector::LookupCycles))
            ++stats.trigger_drops;
    }
    void feedback(Word now,Word id,bool useful) {
        if (!id) return;
        Job j{Feedback}; j.rel=id; j.value=useful;
        if (!enqueue(now+Detector::FeedbackCycles,j)) ++stats.feedback_lost;
    }
    void tick(Word now) {
        while (!jobs.empty() && jobs.begin()->first<=now) {
            auto j=jobs.begin()->second;
            jobs.erase(jobs.begin());
            run(now,j);
        }
        if (!jobs.empty()) port.wake(jobs.begin()->first);
    }
    Word pendingJobs() const { return jobs.size(); }
    Word ready() const {
        return out.empty()?Never:std::max(recheckFree,out.front().ready);
    }
    Word occupancy() const { return out.size(); }
    template<class F> void relations(F fn) const { detector.all(fn); }
    template<class F> void pending(F fn) const { for (const auto &r:out) fn(r); }
    bool pop(Word now,Request &r) {
        // The final tag/MSHR recheck has a single dedicated port. Even
        // a duplicate or expired queue head consumes the current cycle.
        if (ready()<=now) {
            recheckFree=now+1;
            r=out.front(); out.pop_front();
            auto state=port.probe(r.pa);
            if (now<=r.expires && state==State::Missing) {
                ++stats.hops[r.hop]; return true;
            }
            unsigned why=2;
            if (now>r.expires) { ++stats.expired; why=8; }
            else if (state==State::Resident) { ++stats.present; why=1; }
            else ++stats.inflight;
            port.trace(2,why,r.id,r.seq,r.pa,true);
        }
        return false;
    }
};
} // namespace m9
