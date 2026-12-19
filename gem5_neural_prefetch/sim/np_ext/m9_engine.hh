// Cache-independent, cycle-scheduled M9 machinery. Addresses are bytes.
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <deque>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>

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
// Which local path proposed a request. Reporting only. Every LocalPlan
// request shares the same job slots, limits, deadlines and output queue.
enum Owner : unsigned { NoOwner=0, TreeOwner=1, ChaseOwner=2 };
enum class State { Missing, Pending, Resident, Conflict };
enum class Xlat { Hit, Miss, Fault };

struct Port {
    virtual ~Port() = default;
    virtual State probe(Word pa) = 0;
    virtual State probeFor(Word pa,bool) {return probe(pa);}
    virtual bool separateLeafQueue() const {return false;}
    virtual bool waitOnMigration() const {return false;}
    virtual unsigned readCycles(Word) const {return 10;}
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
    Word xlat_rejected=0, probe_busy=0, relay_miss_drops=0;
    Word probes=0, read_attempts=0, reads=0, retries=0, expired=0;
    Word jobs_full=0, issue_full=0, present=0, inflight=0, duplicates=0;
    Word max_jobs=0, max_queue=0, contradictions=0, feedback_lost=0;
    Word hops[4]{};
    // Multi-consumer roots only. Children count additional first-hop lines
    // scheduled for launch, before translation and cache admission.
    Word list_reads=0, list_children=0, list_duplicates=0;
    // Count a concrete address once, at its modeled ready time. A previous
    // root and child may both match one A. cross_path counts their union.
    Word proposal_a=0, proposal_root=0, proposal_child=0;
    Word a_after_root=0, a_after_child=0, root_after_a=0, child_after_a=0;
    Word same_path=0, cross_path=0, cross_same_trigger=0, cross_tie=0;
    Word cross_before_queue=0, cross_queued=0, cross_pending=0, cross_resident=0;
    Word queue_cross=0, queue_same=0;
    Word mask_keep=0, mask_drop=0, mask_wait=0, mask_wait_cycles=0, mask_expired=0;
    // Why a line that would have continued a walk was not issued.
    Word follow_present=0, follow_inflight=0, follow_duplicate=0, follow_expired=0;
    Word follow_translation=0, follow_full=0;
    void overlap(std::map<std::string,Word> &out) const {
        out["proposal_a"]=proposal_a;
        out["proposal_root"]=proposal_root;
        out["proposal_child"]=proposal_child;
        out["a_after_root"]=a_after_root;
        out["a_after_child"]=a_after_child;
        out["root_after_a"]=root_after_a;
        out["child_after_a"]=child_after_a;
        out["same_path"]=same_path;
        out["cross_path"]=cross_path;
        out["cross_same_trigger"]=cross_same_trigger;
        out["cross_tie"]=cross_tie;
        out["cross_before_queue"]=cross_before_queue;
        out["cross_queued"]=cross_queued;
        out["cross_pending"]=cross_pending;
        out["cross_resident"]=cross_resident;
        out["queue_cross"]=queue_cross;
        out["queue_same"]=queue_same;
        out["mask_keep"]=mask_keep;
        out["mask_drop"]=mask_drop;
        out["mask_wait"]=mask_wait;
        out["mask_wait_cycles"]=mask_wait_cycles;
        out["mask_expired"]=mask_expired;
    }
};
struct Request {
    Word id, seq, pa, rel, expires, ready;
    unsigned hop, source;
    Word va=0;
    bool terminal=false;
    unsigned follow=0; // local-only field mask and remaining continuation count
    unsigned owner=0;  // simulator attribution only
};

class Engine {
    enum Op { Observe, Feedback, Root, Tap, Link, Translate, Probe, Read, Wait, Authorize };
    struct Observation {
        bool cross=false, probed=false, active=false;
        Word firstLink=Never; // Diagnostic only, one timestamp per marked proposal.
    };
    using Mark=std::shared_ptr<Observation>;
    using Chain = std::array<Relation,2>;
    struct Branch {
        Word va=0;
        Chain chain{};
        bool sameFieldAndLink(const Branch &b) const {
            const auto &x=chain[1], &y=b.chain[1];
            return va==b.va && x.consumer==y.consumer && x.bytes==y.bytes &&
                   x.base==y.base && x.shift==y.shift;
        }
    };
    // Each sibling consumes one of the existing 96 full job slots, even
    // before the shared root returns. The simulator groups them by handle.
    // Hardware can link those slots with 7 bits per job including null (84 B).
    struct Siblings {
        unsigned n=0;
        std::array<Branch,3> entries{};
    };
    struct Job {
        Op op;
        Word pc=0, va=0, pa=0, seq=0, expires=0, value=0, id=0, rel=0;
        unsigned bytes=0, hop=0, source=0, lanes=1;
        int displacement=0;
        bool hitOnly=false;
        bool walk=false; // A field read that continues a local walk.
        Chain chain{};
        std::shared_ptr<const Siblings> siblings{};
        Mark mark{}; // simulator attribution only
        unsigned owner=0; // simulator attribution only
        unsigned slots() const {return siblings?1+siblings->n:1;}
    };
    // Simulator counters only. One failed enqueue counts once even for a
    // multi-slot root. Keep Link launch spacing separate from the transform
    // pipeline (linkFree) and the output FIFO (issue_full).
    struct Schedule {
        std::array<Word,Authorize+1> full{};
        Word issueFull=0, retryFull=0, first=0, retry=0, busy=0, busyFirst=0;
        Word denied=0, launch=0, launchRetry=0, waitCycles=0;
        Word expiredFirst=0, expiredLaunch=0, expiredRetry=0, atDeadline=0;
        Word busyTransform=0, busyTranslate=0, busyProbe=0, busyRead=0, busyOther=0;
        void busyExpiry(Op op) {
            if (op==Link) ++busyTransform;
            else if (op==Translate) ++busyTranslate;
            else if (op==Probe || op==Wait) ++busyProbe;
            else if (op==Read) ++busyRead;
            else ++busyOther;
        }
    };
    bool tracingSchedule=false;
    std::array<Schedule,4> schedules{};
    Schedule &scheduleCounts(unsigned source) {
        return schedules[source==PointerPlan?0:source==ChildPlan?1:source==LocalPlan?2:3];
    }
    enum class Visit { Busy, Denied, Launch };
    void countLink(Word now,const Job &j,Visit result) {
        auto &s=scheduleCounts(j.source);
        // Every learned Link has its own proposal mark. Conventional links
        // skip the launch meter and have no retries.
        const bool retry=j.mark && j.mark->firstLink!=Never;
        if (retry) ++s.retry;
        else {
            if (j.mark) j.mark->firstLink=now;
            ++s.first;
            s.expiredFirst+=now>j.expires;
        }
        if (result==Visit::Busy) {
            ++s.busy;
            s.busyFirst+=!retry;
        } else if (result==Visit::Denied) {
            ++s.denied;
        } else {
            ++s.launch;
            s.expiredLaunch+=now>j.expires;
            s.atDeadline+=now==j.expires;
            if (retry) {
                ++s.launchRetry;
                s.expiredRetry+=now>j.expires;
                s.waitCycles+=now-j.mark->firstLink;
            }
        }
    }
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
    unsigned occupied=0;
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
    static constexpr unsigned HitCycles=2, MissCycles=32;
    static constexpr unsigned LinkCycles=2, Retry=16;
    static unsigned index(Word pc) { return (pc ^ (pc>>5)) & 31; }

    // Statistics only. A call may enqueue a result with a future ready cycle.
    // Sorting those events avoids treating a later CNN output as an earlier
    // proposal. No observer adds a wakeup or changes a port reservation.
    struct Proposal {
        Word at=0, va=0, seq=0;
        unsigned source=0;
        Mark mark{};
    };
    std::multimap<Word,Proposal> announced;
    std::deque<Proposal> recent;
    std::unordered_map<Word,std::array<Proposal,3>> prior;
    Mark propose(Word ready,Word va,Word seq,unsigned source) {
        auto mark=std::make_shared<Observation>();
        announced.emplace(ready,Proposal{ready,line(va),seq,source,mark});
        return mark;
    }
    static unsigned path(unsigned source) {
        return source==LocalPlan?0:source==PointerPlan?1:2;
    }
    void observe(Word now) {
        while (!announced.empty() && announced.begin()->first<=now) {
            const auto p=announced.begin()->second;
            announced.erase(announced.begin());
            while (!recent.empty() && p.at-recent.front().at>cfg.lifetime) {
                const auto &old=recent.front();
                auto &row=prior.at(old.va);
                auto &slot=row[path(old.source)];
                if (slot.mark==old.mark) slot={};
                if (!row[0].mark && !row[1].mark && !row[2].mark) prior.erase(old.va);
                recent.pop_front();
            }
            auto &row=prior[p.va];
            const auto &a=row[0], &root=row[1], &child=row[2];
            if (p.source==LocalPlan) {
                ++stats.proposal_a;
                if (a.mark) ++stats.same_path;
                if (root.mark) ++stats.a_after_root;
                if (child.mark) ++stats.a_after_child;
            } else {
                if (root.mark || child.mark) ++stats.same_path;
                if (p.source==PointerPlan) {
                    ++stats.proposal_root;
                    if (a.mark) ++stats.root_after_a;
                } else {
                    ++stats.proposal_child;
                    if (a.mark) ++stats.child_after_a;
                }
            }
            bool same=false,tie=false,early=false;
            for (const auto &q:row) {
                if (!q.mark || (p.source==LocalPlan)==(q.source==LocalPlan)) continue;
                p.mark->cross=true;
                same |= p.seq==q.seq;
                tie |= p.at==q.at;
                early |= q.mark->active && !q.mark->probed;
            }
            if (p.mark->cross) {
                ++stats.cross_path;
                stats.cross_same_trigger+=same;
                stats.cross_tie+=tie;
                stats.cross_before_queue+=early;
            }
            auto &current=row[path(p.source)];
            // Coalesced siblings retain the queued representative for a
            // later A proposal. They still contribute to same-path counts.
            if (current.mark && current.mark->active && !p.mark->active &&
                current.at==p.at && current.seq==p.seq) continue;
            current=p;
            recent.push_back(p);
        }
    }
    void propose(Job &j,Word ready) {
        if (ready<=j.expires) j.mark=propose(ready,j.va,j.seq,j.source);
    }

    void log(const Job &j, unsigned stage, unsigned reason, bool physical) {
        port.trace(stage,reason,j.id,j.seq,physical ? j.pa : j.va,physical);
    }
    bool enqueue(Word due, Job j) {
        if (occupied+j.slots()>Slots) {
            if (tracingSchedule) {
                auto &s=scheduleCounts(j.source);
                ++s.full[j.op];
                if (j.op==Link && j.mark && j.mark->firstLink!=Never) ++s.retryFull;
            }
            ++stats.jobs_full; return false;
        }
        occupied+=j.slots();
        if (j.mark) j.mark->active=true;
        jobs.emplace(due,j);
        stats.max_jobs=std::max<Word>(stats.max_jobs,occupied);
        port.wake(due);
        return true;
    }
    // Stages reserve their own pipelined port. A job never reserves a port
    // after its deadline. A rejected job cannot acquire an unbounded backlog.
    bool schedule(Word now, Job j, Op op, Word &free, unsigned latency) {
        const Word start=std::max(now,free);
        j.op=op;
        if (start+latency>j.expires) {
            if (tracingSchedule && now+latency<=j.expires)
                scheduleCounts(j.source).busyExpiry(op);
            ++stats.expired; return false;
        }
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
                schedule(now,f,Read,readFree,port.readCycles(f.pa));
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
                schedule(now,f,Read,readFree,port.readCycles(f.pa));
                --remaining;
            }
            if (!remaining) break;
        }
        if (remaining==cfg.width) ++stats.untyped_fills;
        else ++stats.filled;
    }
    // A returned field can beat a neural decision to the engine. Keep it in
    // the job's existing value register until the list can be released. A
    // decision beyond the link deadline cannot delay viable siblings.
    bool awaitMask(Word now,Job j,Word value) {
        Word due=now;
        for (unsigned i=0;i<j.slots();++i) {
            const auto &r=(i?j.siblings->entries[i-1].chain:j.chain)[0];
            if (r.decision<=j.expires && j.expires-r.decision>=LinkCycles)
                due=std::max(due,r.decision);
        }
        if (due==now) return false;
        ++stats.mask_wait;
        stats.mask_wait_cycles+=due-now;
        j.op=Authorize;
        j.value=value;
        enqueue(due,j);
        return true;
    }
    bool allow(Word now,const Relation &r) {
        if (r.decision>now) {
            ++stats.mask_expired;
            ++stats.expired;
            return false;
        }
        if (r.drop) {++stats.mask_drop;return false;}
        ++stats.mask_keep;
        return true;
    }
    void expandList(Word now, const Job &j, Word value) {
        // Reserve one transform per cycle, including candidates that collide.
        // A list becomes visible after its last in-time result. Its entries
        // then compete in rank order for the same launch port as every plan.
        std::array<Branch,4> lanes{};
        unsigned n=0;
        Word ready=0;
        for (unsigned i=0;i<j.slots();++i) {
            const auto &chain=i?j.siblings->entries[i-1].chain:j.chain;
            if (!allow(now,chain[0])) continue;
            const Word start=std::max(now,linkFree);
            if (start+LinkCycles>j.expires) {
                if (tracingSchedule && now+LinkCycles<=j.expires)
                    scheduleCounts(ChildPlan).busyExpiry(Link);
                ++stats.expired;continue;
            }
            linkFree=start+1;
            ready=start+LinkCycles;
            lanes[n++]={chain[0].apply(value),chain};
        }
        // Same virtual line implies the same translation here. Preserve any
        // distinct dependent fields on that line, including a later candidate
        // with a continuation when the first candidate was terminal.
        std::array<Mark,4> marks{};
        for (unsigned i=0;i<n;++i)
            marks[i]=propose(ready,lanes[i].va,j.seq,ChildPlan);
        std::array<bool,4> merged{};
        for (unsigned i=0;i<n;++i) {
            if (merged[i]) continue;
            auto &first=lanes[i];
            std::shared_ptr<Siblings> rest;
            for (unsigned k=i+1;k<n;++k) {
                const auto &lane=lanes[k];
                if (merged[k] || line(first.va)!=line(lane.va)) continue;
                merged[k]=true;
                ++stats.list_duplicates;
                if (!lane.chain[1].bytes) continue;
                if (!first.chain[1].bytes) {first=lane; continue;}
                if (first.sameFieldAndLink(lane)) continue;
                if (!rest) rest=std::make_shared<Siblings>();
                bool repeated=false;
                for (unsigned a=0;a<rest->n;++a)
                    repeated |= rest->entries[a].sameFieldAndLink(lane);
                if (!repeated) rest->entries[rest->n++]=lane;
            }
            Job child=j;
            child.op=Link;
            child.source=ChildPlan;
            child.va=first.va;
            child.pc=first.chain[0].consumer;
            child.bytes=first.chain[1].bytes;
            child.chain=first.chain;
            child.siblings=rest;
            child.mark=marks[i];
            child.id=0;
            child.hop=1;
            if (enqueue(ready,child) && i) ++stats.list_children;
        }
    }
    void expand(Word now, const Job &j, Word value) {
        if (j.source==PointerPlan && j.chain[0].bytes) {
            if (awaitMask(now,j,value)) return;
            if (j.siblings) {
                expandList(now,j,value);
                return;
            }
            if (!allow(now,j.chain[0])) return;
        }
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
            propose(child,std::max(now,linkFree)+LinkCycles);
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
            propose(child,std::max(now,linkFree)+LinkCycles);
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
    const Request *queued(Word pa,bool terminal=false) const {
        // An LLC-only line cannot satisfy an L2 operand read. Conversely,
        // a pending private fill already covers a terminal request.
        for (const auto &q:out) if (q.pa==line(pa)) {
            if (!terminal && q.terminal && port.separateLeafQueue()) continue;
            return &q;
        }
        return nullptr;
    }
    void waitForLine(Word now, Job j) {
        j.op=Wait;
        if (now+Retry>j.expires) ++stats.expired;
        else enqueue(now+Retry,j);
    }
    void readFields(Word now, Job j) {
        // The root keeps its complete list during the one shared field read.
        // Only a resident first-hop line splits into individual read jobs.
        if (j.source!=ChildPlan || !j.siblings) {
            schedule(now,j,Read,readFree,port.readCycles(j.pa));
            return;
        }
        const auto rest=j.siblings;
        j.siblings.reset();
        schedule(now,j,Read,readFree,port.readCycles(j.pa));
        for (unsigned i=0;i<rest->n;++i) {
            const auto &b=rest->entries[i];
            j.va=b.va;
            j.pa=line(j.pa)+(j.va&63);
            j.pc=b.chain[0].consumer;
            j.bytes=b.chain[1].bytes;
            j.chain=b.chain;
            schedule(now,j,Read,readFree,port.readCycles(j.pa));
        }
    }
    void admit(Word now, Job j) {
        ++stats.probes;
        const bool terminal=j.source==LocalPlan || (j.source==ChildPlan && !j.bytes);
        const auto state=port.probeFor(line(j.pa),terminal);
        const auto *duplicate=queued(j.pa,terminal);
        if (j.mark) {
            j.mark->probed=true;
            if (j.mark->cross) {
                if (state==State::Resident) ++stats.cross_resident;
                else if (state==State::Pending) ++stats.cross_pending;
                else if (state==State::Missing && duplicate) ++stats.cross_queued;
            }
        }
        if (state==State::Conflict) {
            ++stats.contradictions; log(j,2,2,true); return;
        }
        const bool walking=j.source==LocalPlan && !j.bytes && j.displacement;
        const auto notSent=[&](bool resident){
            if (walking && skipped)
                skipped(now,{j.id,j.seq,line(j.pa),j.rel,j.expires,now,j.hop,j.source,j.va,
                             terminal,unsigned(j.displacement),j.owner},resident);
        };
        if (state==State::Resident) {
            ++stats.present; stats.follow_present+=walking; log(j,2,1,true);
            notSent(true);
        } else if (state==State::Pending) {
            ++stats.inflight; stats.follow_inflight+=walking; log(j,2,2,true);
            notSent(false);
        } else if (duplicate) {
            stats.follow_duplicate+=walking;
            if (duplicate->source>=LocalPlan && j.source>=LocalPlan) {
                if ((j.source==LocalPlan)!=(duplicate->source==LocalPlan)) ++stats.queue_cross;
                else ++stats.queue_same;
            }
            ++stats.duplicates; log(j,2,3,true);
            notSent(false);
        } else if (out.size()>=planQueue) {
            if (tracingSchedule) ++scheduleCounts(j.source).issueFull;
            ++stats.issue_full; stats.follow_full+=walking; log(j,2,4,true); return;
        } else {
            out.push_back({j.id,j.seq,line(j.pa),j.rel,j.expires,now+1,j.hop,j.source,j.va,terminal,
                           j.source==LocalPlan && !j.bytes?unsigned(j.displacement):0u,j.owner});
            stats.max_queue=std::max<Word>(stats.max_queue,out.size());
            log(j,3,0,true);
            port.packetReady(now+1);
        }
        // An A query needs the returned field even on a cache hit.
        // Use the same field port, translation path and retry budget as B.
        if (j.source==LocalPlan && j.bytes) {
            if (state==State::Resident) readFields(now,j);
            else waitForLine(now,j);
            return;
        }
        if (j.source!=PointerPlan && !(j.source==ChildPlan && j.bytes) &&
            (j.source>=LocalPlan || j.hop>=cfg.depth || !hasRelation(j.pc))) return;
        if (state==State::Resident)
            readFields(now,j);
        else
            waitForLine(now,j);
    }
    void run(Word now, Job j) {
        switch (j.op) {
          case Authorize:
            expand(now,j,j.value);
            break;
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
                if (tracingSchedule) countLink(now,j,Visit::Busy);
                enqueue(nextPlan,j);break;
            }
            if(j.source>=LocalPlan && !permitLaunch(now)){
                if (tracingSchedule) countLink(now,j,Visit::Denied);
                ++stats.trigger_drops;break;
            }
            if (tracingSchedule) countLink(now,j,Visit::Launch);
            request(now,j); break;
          case Translate: {
            auto result=port.translate(j.va,j.pc,j.pa);
            const bool walking=j.source==LocalPlan && !j.bytes && j.displacement;
            if (result==Xlat::Fault) {
                ++stats.xlat_faults; stats.follow_translation+=walking; log(j,2,6,false); break;
            }
            const bool hit=result==Xlat::Hit;
            if (hit) ++stats.xlat_hits; else ++stats.xlat_misses;
            // A pointer from an ordinary response has little head start.
            // Cancel at the DTLB lookup, before allocating a walk or mapping.
            if (!hit && j.hitOnly) {
                ++stats.relay_miss_drops;
                log(j,2,6,false);
                break;
            }
            j.op=Probe;
            j.value=hit;
            const Word due=now+(hit?HitCycles:MissCycles);
            if (due>j.expires) { ++stats.expired; stats.follow_expired+=walking; log(j,2,8,false); }
            else if (!enqueue(due,j)) { stats.follow_full+=walking; log(j,2,4,false); }
            break;
          }
          case Probe:
          case Wait: {
            if (now<probeFree) {
                ++stats.probe_busy;
                if (probeFree>j.expires) {
                    if (tracingSchedule && now<=j.expires)
                        scheduleCounts(j.source).busyExpiry(j.op);
                    ++stats.expired;
                    stats.follow_expired+=j.source==LocalPlan && !j.bytes && j.displacement;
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
                    stats.follow_translation+=j.source==LocalPlan && !j.bytes && j.displacement;
                    log(j,2,6,false);
                }
                break;
            }
            ++stats.probes;
            const auto state=port.probe(line(j.pa));
            if (state==State::Resident)
                readFields(now,j);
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
                if (j.source==PointerPlan && j.siblings) ++stats.list_reads;
                if (j.walk) {
                    if (walkValue) walkValue(now,value,j.seq,unsigned(j.displacement));
                } else if (j.source==LocalPlan && j.bytes && queryResult)
                    queryResult(now,unsigned(j.displacement),value);
                else expand(now,j,value);
            } else {
                const State state=port.probe(line(j.pa));
                if (state==State::Resident) {
                    ++stats.retries;
                    schedule(now,j,Read,readFree,port.readCycles(j.pa));
                } else if (state==State::Pending && port.waitOnMigration()) {
                    // A newer private copy can be moving while an LLC field
                    // read is in flight. Re-probe under the same deadline.
                    ++stats.retries;
                    waitForLine(now,j);
                }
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
    // Enable before warmup. Reset only the totals at the ROI boundary.
    // A warmup survivor can retry in the ROI. Its first visit remains dated
    // to warmup and its entire wait is credited at launch.
    void traceSchedule() {tracingSchedule=true;}
    void resetSchedule() {schedules={};}
    void reportSchedule(std::map<std::string,Word> &fields) const {
        if (!tracingSchedule) return;
        static constexpr const char *sources[]={"root","child","local","other"};
        static constexpr const char *stages[]={"observe","feedback","root","tap","link",
                                                "translate","probe","read","wait","authorize"};
        for (unsigned i=0;i<schedules.size();++i) {
            const auto &s=schedules[i];
            const auto p=std::string("sched_")+sources[i]+"_";
            Word full=0;
            for (unsigned k=0;k<s.full.size();++k) {
                full+=s.full[k];
                fields[p+"jobs_full_"+stages[k]]=s.full[k];
            }
            fields[p+"jobs_full"]=full;
            fields[p+"issue_full"]=s.issueFull;
            fields[p+"link_retry_full"]=s.retryFull; // Subset of jobs_full_link.
            // Every visit has one outcome (busy, denied or launch). A launch
            // enters request() before address checks or translation. Waiting
            // time counts once per launched job, across all its busy visits.
            fields[p+"link_first"]=s.first;
            fields[p+"link_retry"]=s.retry;
            fields[p+"link_busy"]=s.busy;
            fields[p+"link_busy_first"]=s.busyFirst;
            fields[p+"link_denied"]=s.denied;
            fields[p+"link_launch"]=s.launch;
            fields[p+"link_launch_retry"]=s.launchRetry;
            fields[p+"link_wait_cycles"]=s.waitCycles;
            // Strictly past expiry. At equality even one translation cycle
            // cannot fit, so those launches get their own disjoint count.
            fields[p+"link_expired_first"]=s.expiredFirst;
            fields[p+"link_expired_launch"]=s.expiredLaunch;
            fields[p+"link_expired_retry"]=s.expiredRetry;
            fields[p+"link_at_deadline"]=s.atDeadline;
            // Only resource conflicts that turn an in-time stage into a
            // deadline rejection. Probe includes repeat line checks.
            fields[p+"busy_expired_transform"]=s.busyTransform;
            fields[p+"busy_expired_translate"]=s.busyTranslate;
            fields[p+"busy_expired_probe"]=s.busyProbe;
            fields[p+"busy_expired_read"]=s.busyRead;
            fields[p+"busy_expired_other"]=s.busyOther;
        }
    }
    std::function<void(Word,unsigned,Word)> queryResult;
    // A path can keep a continuing request alive when its line is not sent
    // because it is already resident (true) or on its way (false). The path
    // can then read one field of a resident line through the field port.
    std::function<void(Word,const Request &,bool)> skipped;
    std::function<void(Word,Word,Word,unsigned)> walkValue;
    bool readWalk(Word now,Word pa,Word seq,unsigned follow,unsigned owner=NoOwner) {
        Job j{Read};
        j.pa=pa;j.seq=seq;j.expires=now+cfg.lifetime;
        j.source=LocalPlan;j.owner=owner;
        j.displacement=int(follow);j.bytes=8;j.walk=true;
        return schedule(now,j,Read,readFree,port.readCycles(j.pa));
    }
    bool queryOperand(Word start,Word ready,Word pc,Word va,Word seq,int token,
                      unsigned owner=NoOwner) {
        Job j{Link};
        j.pc=pc;j.va=va;j.seq=seq;j.expires=start+cfg.lifetime;
        j.source=LocalPlan;j.bytes=8;j.displacement=token;j.owner=owner;
        if(ready>=j.expires || ready<=start){++stats.expired;return false;}
        propose(j,ready);
        return enqueue(ready,j);
    }
    Word queryDeadline(Word now)const{return now+cfg.lifetime;}
    void wakePlan(Word due) {port.wake(due);}
    static constexpr unsigned jobCapacity() {return Slots;}
    static constexpr unsigned packetCapacity() {return Queue;}
    void learnedLimits(unsigned spacing,unsigned capacity,unsigned budget) {
        planInterval=spacing;planQueue=capacity;planLimit=budget;
    }
    // The caller supplies an already authorized address at its result time.
    bool predict(Word start,Word ready,Word pc,Word va,Word seq,
                 bool root,int displacement=0,bool hitOnly=false,unsigned owner=NoOwner) {
        Job j{Link};
        j.pc=pc;j.va=va;j.seq=seq;j.expires=start+cfg.lifetime;
        j.source=root?PointerPlan:LocalPlan;
        j.owner=root?unsigned(NoOwner):owner;
        j.displacement=displacement;
        j.hitOnly=hitOnly;
        j.bytes=root?8:0;
        if(ready>=j.expires || ready<=start) {++stats.expired;return false;}
        propose(j,ready);
        return enqueue(ready,j);
    }
    bool predictChain(Word start,Word ready,Word pc,Word va,Word seq,
                      Relation first,Relation second) {
        Job j{Link};
        j.pc=pc;j.va=va;j.seq=seq;j.expires=start+cfg.lifetime;
        j.source=PointerPlan;j.bytes=first.bytes;j.chain={first,second};
        if(ready>=j.expires || ready<=start) {++stats.expired;return false;}
        propose(j,ready);
        return enqueue(ready,j);
    }
    // One authorized producer address and one field width. The caller groups
    // candidates by projected root. Each first edge owns its optional next
    // edge (zero bytes means terminal). All branches share the root deadline.
    bool predictList(Word start,Word ready,Word pc,Word va,Word seq,
                     const std::array<Relation,4> &first,
                     const std::array<Relation,4> &second,unsigned n) {
        if (!n || n>first.size() || !first[0].bytes) return false;
        if (n==1) return predictChain(start,ready,pc,va,seq,first[0],second[0]);
        if (ready>=start+cfg.lifetime || ready<=start) {++stats.expired;return false;}
        auto rest=std::make_shared<Siblings>();
        for (unsigned i=1;i<n;++i) {
            if (first[i].bytes!=first[0].bytes) return false;
            rest->entries[rest->n++].chain={first[i],second[i]};
        }
        Job j{Link};
        j.pc=pc;j.va=va;j.seq=seq;j.expires=start+cfg.lifetime;
        j.source=PointerPlan;j.bytes=first[0].bytes;j.chain={first[0],second[0]};
        j.siblings=rest;
        propose(j,ready);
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
        observe(now);
        while (!jobs.empty() && jobs.begin()->first<=now) {
            auto j=jobs.begin()->second;
            occupied-=j.slots();
            if (j.mark) j.mark->active=false;
            jobs.erase(jobs.begin());
            run(now,j);
        }
        if (!jobs.empty()) port.wake(jobs.begin()->first);
    }
    Word pendingJobs() const { return occupied; }
    Word ready() const {
        return out.empty()?Never:std::max(recheckFree,out.front().ready);
    }
    bool terminal() const {return !out.empty() && out.front().terminal;}
    Word occupancy() const { return out.size(); }
    template<class F> void relations(F fn) const { detector.all(fn); }
    template<class F> void pending(F fn) const { for (const auto &r:out) fn(r); }
    bool pop(Word now,Request &r) {
        // The final tag/MSHR recheck has a single dedicated port. Even
        // a duplicate or expired queue head consumes the current cycle.
        if (ready()<=now) {
            recheckFree=now+1;
            r=out.front(); out.pop_front();
            auto state=port.probeFor(r.pa,r.terminal);
            if (now<=r.expires && state==State::Missing) {
                ++stats.hops[r.hop]; return true;
            }
            unsigned why=2;
            if (now>r.expires) { ++stats.expired; stats.follow_expired+=r.follow!=0; why=8; }
            else if (state==State::Resident) { ++stats.present; stats.follow_present+=r.follow!=0; why=1; }
            else { ++stats.inflight; stats.follow_inflight+=r.follow!=0; }
            if (why!=8 && r.follow && skipped) skipped(now,r,why==1);
            port.trace(2,why,r.id,r.seq,r.pa,true);
        }
        return false;
    }
};

// One local path's handle on the shared issuer. It adds the owner tag and
// nothing else, so two paths cannot tell their requests apart in timing.
struct Issuer {
    Engine &engine;
    unsigned owner;
    bool predict(Word start,Word ready,Word pc,Word va,Word seq,
                 bool root,int displacement=0,bool hitOnly=false) {
        return engine.predict(start,ready,pc,va,seq,root,displacement,hitOnly,owner);
    }
    bool queryOperand(Word start,Word ready,Word pc,Word va,Word seq,int token) {
        return engine.queryOperand(start,ready,pc,va,seq,token,owner);
    }
    Word queryDeadline(Word now)const{return engine.queryDeadline(now);}
    void wakePlan(Word due) {engine.wakePlan(due);}
};
} // namespace m9
