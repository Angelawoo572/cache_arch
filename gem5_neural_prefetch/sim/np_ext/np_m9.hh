// M9 ports for the pinned x86 SE machine. No changes in the gem5 tree.
#pragma once
#include <memory>
namespace online {struct Interface;}
namespace brain {class Rob;}
#include "np_ext/brain_outcomes.hh"

#include <array>
#include <map>
#include <set>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>

#include "mem/cache/cache.hh"
#include "mem/cache/prefetch/stride.hh"
#include "np_ext/m9_engine.hh"
#include "np_ext/online_feedback.hh"
#include "np_ext/np_capture.hh"
#include "np_ext/np_spp_guard.hh"
#include "params/NpM9.hh"
#include "params/NpM9Cache.hh"
#include "params/NpM9Spp.hh"
#include "params/NpM9Sink.hh"
#include "params/NpM9Stride.hh"
#include "sim/eventq.hh"

namespace gem5 {

class RegOperands;
class NpM9;
class NpM9Cache : public Cache {
  public:
    explicit NpM9Cache(const NpM9CacheParams &p) : Cache(p) {}
    NpM9 *observer=nullptr;
    bool sendMSHRQueuePacket(MSHR *mshr) override;
    prefetch::Base *pf() const { return prefetcher; }
    bool field(Addr pa, unsigned bytes, uint64_t &value) const;
    unsigned fieldCycles() const { return static_cast<unsigned>(dataLatency); }
    unsigned inflight() const { return mshrQueue.numInService(); }
    bool full() const { return mshrQueue.isFull(); }
    bool writing(Addr line) const { return writeBuffer.findMatch(line,false); }
};

namespace prefetch {
// The passive LLC port uses the same authorized FIFO as the L2 adapter.
class NpM9Sink : public Base {
  public:
    explicit NpM9Sink(const NpM9SinkParams &p) : Base(p) {}
    NpM9 *owner=nullptr;
    PacketPtr getPacket() override;
    Tick nextPrefetchReadyTime() const override;
    RequestorID sourceId() const {return requestorId;}
    void notify(const CacheAccessProbeArg &,const PrefetchInfo &) override {}
};
class NpM9Stride : public Stride {
  public:
    uint64_t activeSeq=0;
    void calculatePrefetch(const PrefetchInfo &, std::vector<AddrPriority> &,
                           const CacheAccessor &) override;
    explicit NpM9Stride(const NpM9StrideParams &p) : Stride(p) {}
    NpM9 *owner=nullptr;
    PacketPtr getPacket() override;
    Tick nextPrefetchReadyTime() const override;
    RequestorID sourceId() const { return requestorId; }
    unsigned count() const { return pfq.size(); }
    void notify(const CacheAccessProbeArg &,const PrefetchInfo &) override;
};
class NpM9Spp : public NpSignaturePathV2 {
  public:
    explicit NpM9Spp(const NpM9SppParams &p) : NpSignaturePathV2(p) {}
    NpM9 *owner=nullptr;
    PacketPtr getPacket() override;
    Tick nextPrefetchReadyTime() const override;
    RequestorID sourceId() const { return requestorId; }
    unsigned count() const { return pfq.size(); }
    void notify(const CacheAccessProbeArg &,const PrefetchInfo &) override;
};
} // namespace prefetch

class NpM9 : public ProbeListenerObject, public m9::Port {
    using Word = uint64_t;
    using Inst = o3::DynInstPtr;
    using Data = std::pair<Inst,PacketPtr>;
    using RelKey = std::tuple<Word,Word,int,Word,unsigned>;
    struct Track {
        Word id,seq,pa,rel;
        unsigned unit;
        bool filled=false, late=false;
        unsigned source=0, owner=0;
    };
    // The same host-side outcomes, split by which learned part asked.
    // Path A, path C, B's root and child reads, and any other local request.
    struct Part { Word issued=0, filled=0, used=0, late=0, unused=0; };
    enum : unsigned { PartOther, PartA, PartC, PartRoot, PartChild, Parts };
    static unsigned part(unsigned source,unsigned owner) {
        if (source==m9::PointerPlan) return PartRoot;
        if (source==m9::ChildPlan) return PartChild;
        return owner==m9::TreeOwner?PartA:owner==m9::ChaseOwner?PartC:PartOther;
    }
    struct Level {
        Word issued=0, filled=0, used=0, late=0, unused=0, diverted=0;
        Word roots=0, children=0, local=0, squashed=0, fieldReads=0;
        Word committedHits=0, committedLate=0;
        Part parts[Parts]{};
        Part &of(const Track &t) { return parts[part(t.source,t.owner)]; }
    };
    struct Totals {
        Level ml[4]{};
        Word issued[17]{}, used[17]{}, late[17]{}, unused[17]{}, fills[17]{};
        Word pollsBlocked=0, samples=0, full1=0, full2=0, full3=0;
        Word in1=0,in2=0,in3=0,q1=0,q2=0,qb=0,max2=0,max3=0;
        Word unresolved=0, displaced=0, fastDropped=0, squashes=0, diverted=0;
    } totals;
    System *sys;
    const RequestorID requestor;
    NpM9Cache *l1,*l2,*l3;
    prefetch::NpM9Stride *stride;
    prefetch::NpM9Spp *spp;
    prefetch::NpM9Sink *sink;
    const bool allLLC;
    unsigned target(bool leaf) const { return sink && (allLLC || leaf) ? 3 : 2; }
    RequestorID mlId(unsigned level) const {
        return level==3 ? sink->sourceId() : requestor;
    }
    const std::string dir;
    const Word warm, measure;
    const bool record;
    m9::Meter meter;
    m9::Engine engine;
    std::shared_ptr<::online::Interface> learned;
    std::shared_ptr<::brain::Outcomes> outcomes;
    ::brain::LoadTiming timing;
    std::shared_ptr<::brain::Rob> robLog;
    std::shared_ptr<RegOperands> operandLog;
    std::ofstream demandTrace,fillTrace;
    void onStall(const Inst &inst);
    ::online::FeedbackDirectory feedbackTags;
    Word roiStart=0;
    EventFunctionWrapper work;
    Word committed=0, serial=0;
    bool roi=false, done=false, preferBtu=false;
    o3::NpStream s7,s10;
    // Host-side accounting only. The hardware feedback directory is
    // a separate finite structure. None of these maps drive prediction.
    std::set<RelKey> confirmed;
    std::map<Addr,Track> outstanding[4], staged[4];
    // One use per retired load and level. A late fragment overrides an early
    // fragment at the same level. Neither count changes L1/L2 outcomes.bin.
    std::unordered_map<Word,unsigned> mlOutcome;
    struct Credit { Addr pa=0; Word rel=0; bool filled=false; };
    std::array<Credit,128> credits{};
    Word creditConflicts=0;
    Word cycle() const;
    Tick at(Word) const;
    void begin();
    void end();
    void onCommit(const Inst &inst);
    void onComplete(const Data &arg);
    void onToCommit(const Inst &inst);
    void feedback(Addr pa,bool useful);
    void sample();
    void emit(const Track &,unsigned stage,unsigned why=0,Word consumer=0);
    void issue(unsigned level,const Track &);
    void report();
  public:
    const bool traceStride;
    o3::NpStream decisions;
    bool tracingStride() const { return traceStride && roi && record; }
    explicit NpM9(const NpM9Params &p);
    void regProbeListeners() override;
    void access(int level,unsigned stage,const CacheAccessProbeArg &arg);
    void squashed(NpM9Cache *cache,Addr pa);
    void invalidate(int level,const CacheDataUpdateProbeArg &arg);
    void fastQueue(unsigned level,Word trigger,const std::set<Addr> &lines);
    Tick next(Tick conventional,unsigned level) const;
    bool allowed();
    bool hasTraversal(unsigned level) const {
        return engine.occupancy() && level==target(engine.terminal());
    }
    PacketPtr conventional(unsigned level,PacketPtr pkt);
    PacketPtr traversal(bool fastReady,unsigned level);
    m9::State probe(Word pa) override;
    m9::State probeFor(Word pa,bool terminal) override;
    bool separateLeafQueue() const override {return sink && !allLLC;}
    bool waitOnMigration() const override {return allLLC;}
    unsigned readCycles(Word pa) const override;
    bool read(Word pa,unsigned bytes,Word &value) override;
    m9::Xlat translate(Word va,Word pc,Word &pa) override;
    bool finishTranslation(Word va, Word pc, Word &pa, bool hit) override;
    void wake(Word when) override;
    void packetReady(Word when) override;
    void trace(unsigned stage,unsigned why,Word id,Word seq,
               Word address,bool physical) override;
    void seen(const m9::Relation &r) override;
};
} // namespace gem5
