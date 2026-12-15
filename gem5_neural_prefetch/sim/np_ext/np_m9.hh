// M9 ports for the pinned x86 SE machine. No changes in the gem5 tree.
#pragma once
#include <memory>
namespace online {struct Interface;}
namespace brain {class Outcomes;}

#include <array>
#include <map>
#include <set>
#include <string>
#include <tuple>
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
#include "params/NpM9Stride.hh"
#include "sim/eventq.hh"

namespace gem5 {

class NpM9;
class NpM9Cache : public Cache {
  public:
    explicit NpM9Cache(const NpM9CacheParams &p) : Cache(p) {}
    NpM9 *observer=nullptr;
    bool sendMSHRQueuePacket(MSHR *mshr) override;
    prefetch::Base *pf() const { return prefetcher; }
    bool field(Addr pa, unsigned bytes, uint64_t &value) const;
    unsigned inflight() const { return mshrQueue.numInService(); }
    bool full() const { return mshrQueue.isFull(); }
    bool writing(Addr line) const { return writeBuffer.findMatch(line,false); }
};

namespace prefetch {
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
    };
    struct Totals {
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
    const std::string dir;
    const Word warm, measure;
    const bool record;
    m9::Meter meter;
    m9::Engine engine;
    std::shared_ptr<::online::Interface> learned;
    std::shared_ptr<::brain::Outcomes> outcomes;
    ::online::FeedbackDirectory feedbackTags;
    Word roiStart=0;
    EventFunctionWrapper work;
    Word committed=0, serial=0;
    bool roi=false, done=false, preferBtu=false;
    o3::NpStream s7,s10;
    // Host-side accounting only. The hardware feedback directory is
    // a separate finite structure. None of these maps drive prediction.
    std::set<RelKey> confirmed;
    std::map<Addr,Track> outstanding[3], staged[3];
    struct Credit { Addr pa=0; Word rel=0; bool filled=false; };
    std::array<Credit,128> credits{};
    Word creditConflicts=0;
    Word cycle() const;
    Tick at(Word) const;
    void begin();
    void end();
    void onCommit(const Inst &inst);
    void onComplete(const Data &arg);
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
    Tick next(Tick conventional,bool allowSlow) const;
    bool allowed();
    bool hasTraversal() const { return engine.occupancy()!=0; }
    PacketPtr conventional(unsigned level,PacketPtr pkt);
    PacketPtr traversal(bool fastReady);
    m9::State probe(Word pa) override;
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
