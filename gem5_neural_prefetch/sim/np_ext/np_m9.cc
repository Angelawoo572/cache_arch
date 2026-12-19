#include "np_ext/brain_path.hh"
#include "np_ext/imp_path.hh"
#include "np_ext/brain_hold.hh"
#include "np_ext/brain_outcomes.hh"
#include "np_ext/np_m9.hh"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <memory>
#include <vector>

#include "arch/generic/mmu.hh"
#include "arch/x86/regs/segment.hh"
#include "arch/x86/regs/misc.hh"
#include "arch/x86/page_size.hh"
#include "arch/x86/tlb.hh"
#include "base/logging.hh"
#include "cpu/o3/cpu.hh"
#include "cpu/o3/dyn_inst.hh"
#include "np_ext/brain_rob.hh"
#include "np_ext/reg_operands.hh"
#include "cpu/thread_context.hh"
#include "mem/cache/mshr.hh"
#include "mem/cache/tags/base.hh"
#include "sim/core.hh"
#include "sim/full_system.hh"
#include "sim/system.hh"

namespace gem5 {
namespace {
constexpr uint64_t FastId=uint64_t(1)<<63;
uint64_t sequence(PacketPtr pkt) {
    return pkt->req->hasInstSeqNum()?pkt->req->getReqInstSeqNum():0;
}
// In x86 SE the trie key includes CR3.PCID when CR4.PCIDE is set,
// even for a single process. Match X86ISA::TLB::translate without
// updating LRU or allocating an entry at the beginning of the pipe.
Addr dtbKey(ThreadContext *tc, X86ISA::TLB *dtb, Addr va)
{
    const X86ISA::CR4 cr4 = tc->readMiscRegNoEffect(X86ISA::misc_reg::Cr4);
    const X86ISA::CR3 cr3 = tc->readMiscRegNoEffect(X86ISA::misc_reg::Cr3);
    const uint64_t pcid = cr4.pcide ? uint64_t(cr3.pcid) : 0;
    return dtb->concAddrPcid(va & ~(X86ISA::PageBytes - 1), pcid);
}
bool prefetchPacket(PacketPtr pkt) {
    return pkt->cmd.isHWPrefetch() ||
           pkt->req->taskId()==context_switch_task_id::Prefetcher;
}
} // namespace

bool
NpM9Cache::sendMSHRQueuePacket(MSHR *mshr)
{
    const auto pkt=mshr->getTarget()->pkt;
    const bool hardware=pkt->cmd==MemCmd::HardPFReq;
    const Addr pa=m9::line(pkt->getAddr());
    // An upper cache snoop can consume and delete a hardware PF here.
    // Both pkt and mshr may have gone away when the base method returns.
    const bool retry=Cache::sendMSHRQueuePacket(mshr);
    if (observer && hardware && !retry && !inMissQueue(pa,false))
        observer->squashed(this,pa);
    return retry;
}

bool
NpM9Cache::field(Addr pa,unsigned bytes,uint64_t &value) const
{
    const CacheBlk *blk=tags->findBlock({pa,false});
    if (!blk || !blk->isSet(CacheBlk::ReadableBit) ||
        blk->getWhenReady()>curTick() || (pa&63)+bytes>64 || bytes>8)
        return false;
    value=0;
    std::memcpy(&value,blk->data+(pa&63),bytes);
    return true;
}

namespace prefetch {
// Snapshot both sides of the native calculation. findEntry does not touch
// replacement state. Training and address generation remain in gem5.
void
NpM9Stride::calculatePrefetch(const PrefetchInfo &pfi,
    std::vector<AddrPriority> &out, const CacheAccessor &cache)
{
    if (!owner || !owner->tracingStride() || !pfi.hasPC()) {
        Stride::calculatePrefetch(pfi,out,cache);
        return;
    }
    const int ctx=useRequestorId ? pfi.getRequestorId() : 0;
    const StrideEntry::KeyType key{pfi.getPC(),pfi.isSecure()};
    auto t=pcTables.find(ctx);
    const auto *before=t==pcTables.end() ? nullptr : t->second->findEntry(key);
    const Addr addr=useCachelineAddr ? blockAddress(pfi.getAddr()) : pfi.getAddr();
    const Addr last=before ? before->lastAddr : 0;
    const uint64_t step=before ? uint64_t(before->stride) : 0;
    const uint64_t conf=before ? uint64_t(before->confidence) : 0;
    const uint64_t flags=(before ? 1u : 0u) | (pfi.isWrite() ? 2u : 0u)
        | ((before && before->confidence.calcSaturation()>=threshConf) ? 4u : 0u)
        | (useCachelineAddr ? 8u : 0u);
    const auto n=out.size();
    Stride::calculatePrefetch(pfi,out,cache);
    const auto *after=pcTables.at(ctx)->findEntry(key);
    owner->decisions.append({curTick(),activeSeq,pfi.getPC(),addr,last,step,conf,
        flags,uint64_t(after->stride),uint64_t(after->confidence),
        out.size()-n,out.size()==n ? 0 : out[n].first,uint64_t(ctx)});
}

void
NpM9Stride::notify(const CacheAccessProbeArg &arg,const PrefetchInfo &pfi)
{
    activeSeq=sequence(arg.pkt);
    Stride::notify(arg,pfi);
    if (!owner) return;
    std::set<Addr> lines;
    for (const auto &e:pfq) lines.insert(e.pkt->getAddr());
    owner->fastQueue(1,sequence(arg.pkt),lines);
}
void
NpM9Spp::notify(const CacheAccessProbeArg &arg,const PrefetchInfo &pfi)
{
    NpSignaturePathV2::notify(arg,pfi);
    if (!owner) return;
    std::set<Addr> lines;
    for (const auto &e:pfq) lines.insert(e.pkt->getAddr());
    owner->fastQueue(2,sequence(arg.pkt),lines);
}
Tick
NpM9Stride::nextPrefetchReadyTime() const
{
    Tick t=Stride::nextPrefetchReadyTime();
    return owner?owner->next(t,1):t;
}
Tick
NpM9Spp::nextPrefetchReadyTime() const
{
    Tick t=NpSignaturePathV2::nextPrefetchReadyTime();
    return owner?owner->next(t,2):t;
}
Tick
NpM9Sink::nextPrefetchReadyTime() const
{
    return owner?owner->next(MaxTick,3):MaxTick;
}
PacketPtr
NpM9Sink::getPacket()
{
    if (!owner || !owner->hasTraversal(3) || !owner->allowed()) return nullptr;
    auto pkt=owner->traversal(false,3);
    if (pkt) {
        prefetchStats.pfIssued++;
        ++issuedPrefetches;
    }
    return pkt;
}
PacketPtr
NpM9Stride::getPacket()
{
    if (!owner) return Stride::getPacket();
    if (!owner->allowed())
        return nullptr;
    return owner->conventional(1,Stride::getPacket());
}
PacketPtr
NpM9Spp::getPacket()
{
    if (!owner) return NpSignaturePathV2::getPacket();
    // Preserve Queued::getPacket on native polls, including polls driven
    // by demand traffic. A BTU-only wake may never pull a future SPP packet.
    bool fastReady=NpSignaturePathV2::nextPrefetchReadyTime()<=curTick();
    if (!owner->allowed())
        return nullptr;
    bool slowPresent=owner->hasTraversal(2);
    if (auto pkt=owner->traversal(fastReady,2)) return pkt;
    if (!fastReady && slowPresent) return nullptr;
    return owner->conventional(2,NpSignaturePathV2::getPacket());
}
} // namespace prefetch

NpM9::NpM9(const NpM9Params &p)
    : ProbeListenerObject(p),sys(p.sys),requestor(sys->getRequestorId(this)),
      l1(p.l1d),l2(p.l2),l3(p.l3),
      stride(dynamic_cast<prefetch::NpM9Stride*>(l1->pf())),
      spp(dynamic_cast<prefetch::NpM9Spp*>(l2->pf())),
      sink(dynamic_cast<prefetch::NpM9Sink*>(l3->pf())),allLLC(p.ml_dest=="LLC"),
      dir(p.out_dir),warm(p.start_inst),measure(p.measure_insts),
      record(p.record_events),meter(p.budget),
      engine({p.starts,p.distance,p.depth,p.width,p.budget},*this),
      work([this]{
          if (learned) learned->tick(cycle());
          engine.tick(cycle());
      }, name()+".tick"),traceStride(p.trace_stride)
{
    fatal_if(FullSystem || !stride || !spp || l2->getBlockSize()!=64 ||
             !measure, "NpM9 requires the fixed x86 SE hierarchy and ROI");
    fatal_if((p.ml_dest!="L2" && !allLLC && p.ml_dest!="LEAF") ||
             (p.ml_dest!="L2")!=bool(sink) || (sink && p.neural_config.empty()),
             "ML destination and attached cache ports disagree");
    if (sink) {
        l3->observer=this;
        sink->owner=this;
    }
    l1->observer=l2->observer=this;
    stride->owner=this;
    spp->owner=this;
    if (std::getenv("NP_LOG_OPERANDS")) operandLog=std::make_shared<RegOperands>();
    if (std::getenv("NP_LOG_ROB")) robLog=std::make_shared<::brain::Rob>(dir);
    if (!p.neural_config.empty()) {
        fatal_if(p.starts, "Select one traversal policy per simulation");
        std::ifstream model(p.neural_config);
        std::string kind;
        model>>kind;
        if (kind=="imp1")
            learned=std::make_shared<::imp::Path>(model,engine);
        else if (kind=="joint1")
            learned=std::make_shared<::brain::Path>(p.neural_config,engine);
        else
            learned=std::make_shared<::online::Path>(p.neural_config,engine);
    }
}

void
NpM9::regProbeListeners()
{
    if (robLog)
        connectListener<ProbeListenerArg<NpM9,Inst>>(this,"CommitStall",&NpM9::onStall);
    connectListener<ProbeListenerArg<NpM9,Inst>>(this,"Commit",&NpM9::onCommit);
    connectListener<ProbeListenerArg<NpM9,Inst>>(this,"ToCommit",&NpM9::onToCommit);
    connectListener<ProbeListenerArg<NpM9,Data>>(
        this,"DataAccessComplete",&NpM9::onComplete);
    if (!sink && learned && learned->relayAt(3)) {
        // Observe the actual returning packet only. The issuer remains at L2.
        auto *pm=l3->getProbeManager();
        listeners.push_back(pm->connect<ProbeListenerArgFunc<CacheAccessProbeArg>>(
            "Fill",[this](const CacheAccessProbeArg &arg){access(3,4,arg);}));
    }
    for (int level=1;level<=(sink?3:2);++level) {
        ProbeManager *pm=(level==1?l1:level==2?l2:l3)->getProbeManager();
        for (unsigned stage:{1u,2u,4u}) {
            const auto label=stage==1?"Hit":stage==2?"Miss":"Fill";
            listeners.push_back(pm->connect<ProbeListenerArgFunc<CacheAccessProbeArg>>(
                label,[this,level,stage](const CacheAccessProbeArg &arg){
                    access(level,stage,arg);
                }));
        }
        listeners.push_back(pm->connect<ProbeListenerArgFunc<CacheDataUpdateProbeArg>>(
            "Data Update",[this,level](const CacheDataUpdateProbeArg &arg){
                invalidate(level,arg);
            }));
    }
}

uint64_t NpM9::cycle() const { return curTick()/l2->clockPeriod(); }
Tick NpM9::at(Word c) const { return c*l2->clockPeriod(); }
void
NpM9::wake(Word when)
{
    Tick t=at(when);
    if (!work.scheduled()) schedule(work,t);
    else if (work.when()>t) reschedule(work,t);
}
void
NpM9::packetReady(Word when)
{
    auto *dest=target(engine.terminal())==3?l3:l2;
    dest->schedMemSideSendEvent(at(meter.eligible(when)));
}
Tick
NpM9::next(Tick t,unsigned level) const
{
    if (hasTraversal(level) && engine.ready()!=m9::Never)
        t=std::min(t,at(engine.ready()));
    if (t==MaxTick) return t;
    return std::max(t,at(meter.eligible(cycle())));
}
bool
NpM9::allowed()
{
    if (meter.eligible(cycle())==cycle()) return true;
    if (roi) ++totals.pollsBlocked;
    return false;
}

m9::State
NpM9::probe(Word pa)
{
    return probeFor(pa,false);
}
m9::State
NpM9::probeFor(Word pa,bool terminal)
{
    if (l1->writing(pa) || l2->writing(pa)) return m9::State::Conflict;
    if (l1->inCache(pa,false) || l2->inCache(pa,false))
        return m9::State::Resident;
    if (l1->inMissQueue(pa,false) || l2->inMissQueue(pa,false))
        return m9::State::Pending;
    // A terminal LLC request cannot force promotion to an upper cache.
    // An intermediate LEAF request can still fetch a resident LLC line to L2.
    if (target(terminal)==3) {
        if (l3->writing(pa)) return m9::State::Conflict;
        if (l3->inCache(pa,false)) return m9::State::Resident;
        if (l3->inMissQueue(pa,false)) return m9::State::Pending;
    }
    return m9::State::Missing;
}
unsigned
NpM9::readCycles(Word) const
{
    // Charge the configured read path even if the line subsequently migrates.
    return (allLLC ? l3 : l2)->fieldCycles();
}
bool
NpM9::read(Word pa,unsigned bytes,Word &value)
{
    // A newer private copy can be dirty. Never fall through to a lower
    // level if an upper copy is present but unreadable or being written.
    const Addr line=m9::line(pa);
    if (l1->writing(line) || l2->writing(line)) return false;
    auto *src=l1->inCache(pa,false)?l1:l2;
    if (allLLC && src==l2 && !l2->inCache(pa,false)) {
        if (l3->writing(line) || l1->inMissQueue(line,false) ||
            l2->inMissQueue(line,false)) return false;
        src=l3;
    }
    if (!src->field(pa,bytes,value)) return false;
    if (roi && learned) ++totals.ml[src==l1?1:src==l2?2:3].fieldReads;
    return true;
}
m9::Xlat
NpM9::translate(Word va,Word,Word &)
{
    auto *tc=sys->threads[0];
    auto *mmu=tc->getMMUPtr();
    auto *dtb=dynamic_cast<X86ISA::TLB*>(mmu->dtb);
    fatal_if(!dtb,"Expected x86 DTLB");
    // A miss may not
    // publish a DTLB entry before its modeled service has elapsed.
    return dtb->lookup(dtbKey(tc,dtb,va),false)?m9::Xlat::Hit:m9::Xlat::Miss;
}

bool
NpM9::finishTranslation(Word va,Word pc,Word &pa,bool hit)
{
    auto *tc=sys->threads[0];
    auto *mmu=tc->getMMUPtr();
    auto *dtb=dynamic_cast<X86ISA::TLB*>(mmu->dtb);
    // A hit displaced during the pipe cannot use the short service time
    // for a miss. Drop it and count it separately with translation rejects.
    if (hit && !dtb->lookup(dtbKey(tc,dtb,va),false)) return false;
    auto req=std::make_shared<Request>(m9::line(va),64,Word(Request::PREFETCH) |
        Word(X86ISA::segment_idx::Ds),requestor,pc,tc->contextId());
    if (mmu->translateAtomic(req,tc,BaseMMU::Read)!=NoFault ||
        !req->hasPaddr() || req->isUncacheable() ||
        !sys->isMemAddr(req->getPaddr()))
        return false;
    panic_if(!dtb->lookup(dtbKey(tc,dtb,va),false),
             "DTLB timing probe disagrees with completed x86 SE translation");
    pa=req->getPaddr()+(va&63);
    return true;
}

void
NpM9::onStall(const Inst &inst)
{
    if (roi && !done && robLog) robLog->stall(inst,curTick());
}

void
NpM9::onCommit(const Inst &inst)
{
    if (done) return;
    if (!roi && committed==warm && (!inst->isMicroop() || inst->isFirstMicroop()))
        begin();
    hold::commit(inst);
    if (robLog) robLog->commit(inst,curTick());
    if (operandLog) operandLog->commit(inst,curTick());
    if (learned && learned->watchesComparisons()) {
        // Resolve committed sources before the destination overwrites them.
        bool writesFlags=false;
        for (size_t i=0;i<inst->numDestRegs();++i)
            writesFlags |= inst->destRegIdx(i).is(CCRegClass);
        if (writesFlags) {
            unsigned reg[2]={}, n=0;
            for (size_t i=0;i<inst->numSrcRegs();++i) {
                auto src=inst->srcRegIdx(i);
                if (!src.is(IntRegClass)) continue;
                if (n<2) reg[n]=src.index();
                ++n;
            }
            if (n==2 && reg[0]!=reg[1])
                learned->observeComparison(cycle(),inst->pcState().instAddr(),reg[0],reg[1]);
        }
        for (size_t i=0;i<inst->numDestRegs();++i) {
            auto dst=inst->destRegIdx(i);
            if (!dst.is(IntRegClass)) continue;
            auto v=inst->cpu->getArchReg(inst->flattenedDestIdx(i),inst->threadNumber);
            learned->observeInteger(inst->seqNum,dst.index(),v,inst->isLoad());
        }
    }
    const Word wait=timing.commit(inst->seqNum,curTick(),roi && inst->isLoad(),
                                  inst->isLoad()?inst->firstIssue:0);
    if (inst->isLoad()) {
        unsigned bytes=inst->effSize;
        Word value=0;
        if (inst->memData && bytes<=8)
            std::memcpy(&value,inst->memData,bytes);
        else
            bytes=0;
        unsigned flags=0;
        if (roi && learned) {
            auto it=mlOutcome.find(inst->seqNum);
            if (it!=mlOutcome.end()) {
                flags=it->second;
                for (unsigned l:{2u,3u}) {
                    unsigned state=(it->second>>(2*l))&3;
                    if (state&2) ++totals.ml[l].committedLate;
                    else if (state&1) ++totals.ml[l].committedHits;
                }
                mlOutcome.erase(it);
            }
        }
        if (roi && robLog) {
            // Retire order is the join key. Replay sorts by this run's issue time.
            Word issue=inst->firstIssue;
            if (issue<roiStart || issue>curTick()) issue=0;
            const Word row[2]={issue,m9::line(inst->physEffAddr)};
            demandTrace.write(reinterpret_cast<const char*>(row),sizeof(row));
        }
        if (outcomes)
            outcomes->commit(inst->pcState().instAddr(),inst->effAddr,inst->seqNum,flags,wait);
        engine.commit(cycle(),inst->pcState().instAddr(),inst->effAddr,value,bytes);
        if (learned) {
            learned->pressureSample(meter.eligible(cycle())>cycle());
            learned->commit(cycle(),inst->seqNum,inst->pcState().instAddr(),
                            inst->effAddr,value,bytes,inst->firstIssue/l2->clockPeriod());
        }
    }
    // Optional arbitration observes progress only after this micro-op retires.
    if (learned) learned->retired(cycle());
    if ((!inst->isMicroop() || inst->isLastMicroop()) && ++committed==warm+measure)
        end();
}

void
NpM9::onToCommit(const Inst &inst)
{
    if (!done) hold::writeback(inst);
    if (!done && robLog) robLog->writeback(inst,curTick());
    if (!done && operandLog) operandLog->writeback(inst,curTick());
    // Store-forwarded loads may have no DataAccessComplete notification.
    if (!done && inst->isLoad()) timing.complete(inst->seqNum,curTick(),false);
}

void
NpM9::onComplete(const Data &arg)
{
    const auto &inst=arg.first;
    if (!done && inst->isLoad()) hold::data(inst);
    if (!done && robLog && inst->isLoad()) robLog->data(inst,curTick());
    if (!done && inst->isLoad()) timing.complete(inst->seqNum,curTick(),true);
    if (learned && inst->isLoad() && !inst->isSquashed())
        learned->complete(inst->seqNum,cycle());
    if (!inst->isLoad() || !inst->memData || !inst->effSize ||
        inst->effSize>8 || inst->isSquashed()) return;
    Word value=0;
    std::memcpy(&value,inst->memData,inst->effSize);
    if (learned && !done)
        learned->returned(cycle(),inst->seqNum,inst->pcState().instAddr(),
                          inst->effAddr,inst->effSize);
    engine.complete(cycle(),inst->pcState().instAddr(),inst->effAddr,
                    inst->physEffAddr,value,inst->effSize,inst->seqNum);
}

void
NpM9::emit(const Track &t,unsigned stage,unsigned why,Word consumer)
{
    if (roi && record)
        s7.append({curTick(),t.unit|(stage<<8)|(why<<16),t.id,t.seq,
                   FastId|(t.pa>>6),consumer});
}

void
NpM9::trace(unsigned stage,unsigned why,Word id,Word seq,Word addr,bool physical)
{
    if (roi && record)
        s7.append({curTick(),16u|(stage<<8)|(why<<16),id,seq,
                   (physical?FastId:0)|(addr>>6),0});
}

void
NpM9::seen(const m9::Relation &r)
{
    if (roi) confirmed.emplace(r.producer,r.consumer,r.shift,r.base,r.bytes);
}

void
NpM9::fastQueue(unsigned level,Word trigger,const std::set<Addr> &lines)
{
    // Observe only for logging. Conventional generation and native filtering
    // stay encapsulated. Candidates rejected before native enqueue are unseen.
    auto &q=staged[level];
    for (auto i=q.begin();i!=q.end();) {
        if (lines.count(i->first)) ++i;
        else { emit(i->second,2,9); i=q.erase(i); }
    }
    for (Addr pa:lines) {
        if (q.count(pa)) continue;
        Track t{FastId|++serial,trigger,pa,0,level};
        emit(t,1); emit(t,3);
        q.emplace(pa,t);
    }
}

void
NpM9::issue(unsigned level,const Track &t)
{
    panic_if(!meter.take(cycle()),"M9 issue cap exceeded");
    auto &q=outstanding[level];
    auto old=q.find(t.pa);
    if (old!=q.end()) {
        emit(old->second,8);
        if (roi) ++totals.displaced;
    }
    if (level==2) {
        auto &c=credits[(t.pa>>6)%credits.size()];
        if (c.pa==t.pa) c={};
    }
    q[t.pa]=t;
    if (roi) ++totals.issued[t.unit];
    emit(t,4);
}

PacketPtr
NpM9::conventional(unsigned level,PacketPtr pkt)
{
    if (!pkt) return nullptr;
    auto *cache=level==1?l1:l2;
    const Addr pa=m9::line(pkt->getAddr());
    auto &q=staged[level];
    auto it=q.find(pa);
    Track t{};
    if (it!=q.end()) { t=it->second; q.erase(it); }
    else { t={FastId|++serial,0,pa,0,level}; emit(t,1); }
    if (cache->inCache(pa,false) || cache->inMissQueue(pa,false) ||
        cache->writing(pa)) {
        emit(t,2,cache->inCache(pa,false)?1:2);
        if (roi) ++totals.fastDropped;
        // Return to BaseCache, which rejects the packet and maintains the
        // original gem5 counters. Do not charge a discarded packet.
        return pkt;
    }
    if (level==2) preferBtu=true;
    issue(level,t);
    if (learned)
        feedbackTags.issue(level,pa,level==1 ? ::online::FeedbackDirectory::Stride
                                             : ::online::FeedbackDirectory::Spp);
    return pkt;
}

PacketPtr
NpM9::traversal(bool fastReady,unsigned level)
{
    if (!hasTraversal(level) || (fastReady && !preferBtu)) return nullptr;
    m9::Request r{};
    const bool ready=engine.pop(cycle(),r);
    // The calling cache polls its own queue again. An expired or redundant
    // head can also expose a request destined for the other port.
    auto handoff=[&]{
        if (engine.occupancy() && !hasTraversal(level))
            packetReady(std::max(cycle()+1,engine.ready()));
    };
    if (!ready) { handoff(); return nullptr; }
    if (level==2) preferBtu=false;
    auto req=std::make_shared<Request>(r.pa,64,0,mlId(level));
    req->taskId(context_switch_task_id::Prefetcher);
    auto *pkt=new Packet(req,MemCmd::HardPFReq);
    pkt->allocate();
    issue(level,{r.id,r.seq,r.pa,r.rel,16,false,false,r.source,r.owner});
    handoff();
    if (learned) {
        if (roi) {
            auto &m=totals.ml[level];
            ++m.issued;
            ++m.parts[part(r.source,r.owner)].issued;
            if (r.source==m9::LocalPlan) ++m.local;
            else if (r.source==m9::PointerPlan) ++m.roots;
            else ++m.children;
        }
        feedbackTags.issue(level,r.pa,::online::FeedbackDirectory::Learned);
        learned->issued(cycle(),r);
    }
    if (r.rel) {
        auto &c=credits[(r.pa>>6)%credits.size()];
        if (c.rel && roi) ++creditConflicts;
        c={r.pa,r.rel};
    }
    return pkt;
}

void
NpM9::feedback(Addr pa,bool useful)
{
    auto &c=credits[(pa>>6)%credits.size()];
    if (c.pa==pa && c.rel) {
        engine.feedback(cycle(),c.rel,useful);
        c={};
    }
}

void
NpM9::sample()
{
    if (!roi) return;
    const Word a=l1->inflight(), b=l2->inflight(), c=l3->inflight();
    const Word p=stride->count(), q=spp->count(), r=engine.occupancy();
    ++totals.samples;
    totals.in1+=a; totals.in2+=b; totals.in3+=c;
    totals.full1+=l1->full(); totals.full2+=l2->full(); totals.full3+=l3->full();
    totals.q1+=p; totals.q2+=q; totals.qb+=r;
    totals.max2=std::max(totals.max2,b); totals.max3=std::max(totals.max3,c);
    // S10: in service, not all allocated entries. FF = not exposed.
    // Extra bytes 6,7 identify the traversal and L1 queues.
    if (record)
        s10.append({curTick(),b|(c<<8)|((q+r)<<16)|(Word(0xffff)<<32)|
                    (r<<48)|(p<<56)});
}

void
NpM9::access(int level,unsigned stage,const CacheAccessProbeArg &arg)
{
    auto pkt=arg.pkt;
    if (pkt->isSecure() || pkt->req->isInstFetch()) return;
    const Addr pa=m9::line(pkt->getAddr());
    if (!done && stage==4 && learned && learned->relayAt(level) &&
        pkt->isResponse() && !pkt->isError() && pkt->hasData() &&
        pkt->getSize()==64 && pkt->getAddr()==pa && !pkt->req->isUncacheable()) {
        const auto extra=(pkt->headerDelay+pkt->payloadDelay+l2->clockPeriod()-1)/l2->clockPeriod();
        learned->response(cycle(),pa,pkt->getConstPtr<uint8_t>(),extra,level);
    }
    if (level==3 && !sink) return;
    auto &q=outstanding[level];
    auto it=q.find(pa);
    auto &credit=credits[(pa>>6)%credits.size()];
    const bool tracked=level==2 && credit.rel && credit.pa==pa;
    const bool fill=stage==4;
    if (level<=2 && outcomes && !pkt->isEviction())
        outcomes->access(level,stage,curTick(),pa,sequence(pkt),prefetchPacket(pkt),
            pkt->cmd.isSWPrefetch(),stage==1 && arg.cache.hasBeenPrefetched(pa,false));
    if (fill) {
        if (learned) {
            const auto id=pkt->req->requestorId();
            unsigned source=0;
            if (id==mlId(level)) source=::online::FeedbackDirectory::Learned;
            else if (id==stride->sourceId()) source=::online::FeedbackDirectory::Stride;
            else if (id==spp->sourceId()) source=::online::FeedbackDirectory::Spp;
            feedbackTags.fill(level,pa,source);
        }
        if (tracked && pkt->req->requestorId()==requestor)
            credit.filled=true;
        // The fill ablation must not include demand fills or restart
        // traversal on a BTU-owned response.
        if (level==2 && prefetchPacket(pkt) &&
            pkt->req->requestorId()!=requestor &&
            pkt->hasData() && pkt->getSize()==64)
            engine.fill(cycle(),pa);
        if (it==q.end() || it->second.filled) return;
        auto &t=it->second;
        const RequestorID expected=t.unit==16?mlId(level):
                                    t.unit==1?stride->sourceId():spp->sourceId();
        if (pkt->req->requestorId()!=expected) return;
        t.filled=true;
        emit(t,5);
        if (roi) {
            ++totals.fills[t.unit];
            if (robLog) {
                // One record per measured tracked fill, including warm-up survivors.
                Word src=t.unit;
                if (src==16) src=!learned?6:t.source==m9::LocalPlan?3:
                                 t.source==m9::PointerPlan?4:5;
                const Word row[2]={curTick(),pa|src};
                fillTrace.write(reinterpret_cast<const char*>(row),sizeof(row));
            }
            if (t.unit==16 && learned) {
                ++totals.ml[level].filled;
                ++totals.ml[level].of(t).filled;
            }
        }
        if (t.late) q.erase(it);
        return;
    }
    const bool demand=!prefetchPacket(pkt) && !pkt->cmd.isSWPrefetch() &&
                      !pkt->isEviction() && !pkt->isUpgrade() &&
                      !pkt->req->isCacheMaintenance();
    if (!done && learned && level==1 && demand && pkt->isRead() && !pkt->isWrite()
        && pkt->req->hasPC() && pkt->req->hasVaddr())
        learned->request(cycle(),sequence(pkt),pkt->req->getPC(),pkt->req->getVaddr(),pa,
                        pkt->req->getSize(),stage==2);
    if (!done && level==2 && stage==2 && demand && pkt->isRead() && !pkt->isWrite())
        timing.miss(sequence(pkt),curTick());
    if (learned) {
        const auto result=feedbackTags.observe(level,pa,stage==2,demand,!pkt->isWrite(),
            demand && stage==1 && arg.cache.hasBeenPrefetched(pa,false));
        if (result.flags) learned->mark(sequence(pkt),result.flags);
        if (result.rescued) learned->used(pa,sequence(pkt));
    }
    // Feedback is independent of unbounded reporting maps. Only a
    // surviving tagged credit can modify the detector.
    if (tracked && stage==1 && credit.filled)
        feedback(pa,demand && arg.cache.hasBeenPrefetched(pa,false));
    else if (tracked && demand && stage==2 && !credit.filled)
        feedback(pa,false);
    // L1 prefetches and other non-demand accesses may consume an L2
    // prefetch mark. Never credit a later unmarked demand as a first use.
    if (stage==1 && it!=q.end() && it->second.filled &&
        (!demand || !arg.cache.hasBeenPrefetched(pa,false))) {
        emit(it->second,10,2,sequence(pkt));
        if (roi) {
            ++totals.diverted;
            if (it->second.unit==16 && learned) ++totals.ml[level].diverted;
        }
        q.erase(it);
        if (level==2 && demand) sample();
        return;
    }
    if (!demand) return;
    if (level==2) sample();
    if (it==q.end() || it->second.late) return;
    auto &t=it->second;
    if (!t.filled && stage==2) {
        t.late=true;
        if (roi) {
            ++totals.late[t.unit];
            if (t.unit==16 && learned) {
                ++totals.ml[level].late;
                ++totals.ml[level].of(t).late;
                if (sequence(pkt)) mlOutcome[sequence(pkt)]|=2u<<(2*level);
            }
        }
        emit(t,6,2,sequence(pkt));
    } else if (t.filled && stage==1) {
        if (roi) {
            ++totals.used[t.unit];
            if (t.unit==16 && learned) {
                ++totals.ml[level].used;
                ++totals.ml[level].of(t).used;
                if (sequence(pkt)) mlOutcome[sequence(pkt)]|=1u<<(2*level);
            }
        }
        emit(t,6,1,sequence(pkt));
        q.erase(it);
    }
}
void
NpM9::squashed(NpM9Cache *cache,Addr pa)
{
    const unsigned level=cache==l1?1:cache==l2?2:3;
    if (learned) feedbackTags.discard(level,pa,false);
    if (cache==l2) feedback(pa,false);
    auto &q=outstanding[level];
    auto it=q.find(pa);
    if (it==q.end() || it->second.filled) return;
    emit(it->second,10,1);
    if (roi) {
        ++totals.squashes;
        if (it->second.unit==16 && learned) ++totals.ml[level].squashed;
    }
    q.erase(it);
}

void
NpM9::invalidate(int level,const CacheDataUpdateProbeArg &arg)
{
    if (arg.isSecure || !arg.newData.empty() || arg.oldData.empty()) return;
    auto &q=outstanding[level];
    Addr pa=m9::line(arg.addr);
    if (learned) feedbackTags.discard(level,pa,true);
    const auto &credit=credits[(pa>>6)%credits.size()];
    if (level==2 && credit.pa==pa && credit.filled) feedback(pa,false);
    auto it=q.find(pa);
    if (it==q.end() || !it->second.filled) return;
    if (roi) {
        ++totals.unused[it->second.unit];
        if (it->second.unit==16 && learned) {
            ++totals.ml[level].unused;
            ++totals.ml[level].of(it->second).unused;
        }
    }
    emit(it->second,7);
    q.erase(it);
}
void
NpM9::begin()
{
    totals={};
    creditConflicts=0;
    feedbackTags.conflicts=0;
    engine.stats={};
    roiStart=curTick();
    timing.begin(roiStart);
    hold::begin(dir);
    if (operandLog) operandLog->begin(dir);
    if (robLog) {
        robLog->begin(roiStart);
        demandTrace.open(dir+"/demands.bin",std::ios::binary);
        fillTrace.open(dir+"/fills.bin",std::ios::binary);
        fatal_if(!demandTrace || !fillTrace,"Cannot open group trace");
    }
    if (learned) learned->reset();
    if (std::getenv("NP_LOG_OUTCOMES"))
        outcomes=std::make_shared<::brain::Outcomes>(dir,true);
    if (record) {
        if (traceStride) decisions.open(dir,"stride",13);
        s7.open(dir,"s7",6);
        s10.open(dir,"s10",2);
    }
    roi=true;
    engine.relations([this](const m9::Relation &r){seen(r);});
    // Warmup survivors are left-censored. Do not count them as new issues.
    for (unsigned l=1;l<=(sink?3u:2u);++l) {
        for (const auto &e:outstanding[l]) emit(e.second,9,e.second.filled?2:1);
        for (const auto &e:staged[l]) emit(e.second,9,3);
    }
    engine.pending([this](const m9::Request &r){
        emit({r.id,r.seq,r.pa,r.rel,16},9,3);
    });
}
void
NpM9::end()
{
    for (unsigned l=1;l<=(sink?3u:2u);++l) {
        for (const auto &e:outstanding[l]) {
            if (!e.second.late) {
                emit(e.second,8);
                ++totals.unresolved;
            }
        }
        for (const auto &e:staged[l]) emit(e.second,8,3);
    }
    engine.pending([this](const m9::Request &r){
        emit({r.id,r.seq,r.pa,r.rel,16},8,3);
    });
    roi=false; done=true;
    if (outcomes) {outcomes->finish();outcomes.reset();}
    if (traceStride && record) decisions.close();
    s7.close(); s10.close();
    report();
}
void
NpM9::report()
{
    std::ofstream rel(dir+"/m9_relations.csv");
    rel<<"producer,consumer,shift,base,bytes\n";
    for (const auto &key:confirmed) {
        const auto &[producer,consumer,shift,base,bytes]=key;
        rel<<producer<<','<<consumer<<','<<shift<<','<<base<<','<<bytes<<'\n';
    }
    rel.close();
    fatal_if(!rel,"M9 relation output failed");
    std::map<std::string,Word> fields;
    fields["online_ticks"]=curTick()-roiStart;
    timing.report(fields);
    hold::report(fields);
    if (operandLog) operandLog->report(fields);
    if (robLog) {
        robLog->report(fields);
        demandTrace.close();
        fillTrace.close();
        fatal_if(!demandTrace || !fillTrace,"Incomplete group trace");
    }
    if (learned) learned->report(fields);
    if (learned) {
        fields["learned_feedback_conflicts"]=feedbackTags.conflicts;
        fields["ml_root_level"]=target(false);
        fields["ml_leaf_level"]=target(true);
        fields["ml_read_cycles"]=readCycles(0);
        fields["ml_field_reads_l1"]=totals.ml[1].fieldReads;
        for (unsigned l:{2u,3u}) {
            const auto &m=totals.ml[l];
            std::string suffix="_l"+std::to_string(l);
            fields["issued_btu"+suffix]=m.issued;
            fields["filled_btu"+suffix]=m.filled;
            fields["used_btu"+suffix]=m.used;
            fields["late_btu"+suffix]=m.late;
            fields["unused_btu"+suffix]=m.unused;
            fields["diverted_btu"+suffix]=m.diverted;
            fields["squashed_btu"+suffix]=m.squashed;
            fields["ml_field_reads"+suffix]=m.fieldReads;
            fields["ml_local"+suffix]=m.local;
            fields["ml_roots"+suffix]=m.roots;
            fields["ml_children"+suffix]=m.children;
            fields["ml_committed_hits"+suffix]=m.committedHits;
            fields["ml_committed_late"+suffix]=m.committedLate;
            static constexpr const char *names[Parts]={"other","a","c","root","child"};
            for (unsigned i=0;i<Parts;++i) {
                const auto &q=m.parts[i];
                const std::string tail=std::string("_")+names[i]+suffix;
                fields["part_issued"+tail]=q.issued;
                fields["part_filled"+tail]=q.filled;
                fields["part_used"+tail]=q.used;
                fields["part_late"+tail]=q.late;
                fields["part_unused"+tail]=q.unused;
            }
        }
    }
    auto &s=engine.stats;
    fields["roi_insts"]=committed-warm;
    fields["s7_rows"]=s7.rows(); fields["s10_rows"]=s10.rows();
    fields["pressure_samples"]=totals.samples;
    fields["budget_denied_polls"]=totals.pollsBlocked;
    fields["in_service_l1d_sum"]=totals.in1;
    fields["in_service_l2_sum"]=totals.in2;
    fields["in_service_l3_sum"]=totals.in3;
    fields["in_service_l2_max"]=totals.max2;
    fields["in_service_l3_max"]=totals.max3;
    fields["full_l1d_samples"]=totals.full1;
    fields["full_l2_samples"]=totals.full2;
    fields["full_l3_samples"]=totals.full3;
    fields["stride_q_sum"]=totals.q1; fields["spp_q_sum"]=totals.q2;
    fields["btu_q_sum"]=totals.qb;
    fields["post_issue_squashes"]=totals.squashes;
    fields["non_demand_or_unmarked"]=totals.diverted;
    fields["unresolved"]=totals.unresolved;
    fields["displaced"]=totals.displaced;
    fields["conventional_redundant"]=totals.fastDropped;
    fields["credit_conflicts"]=creditConflicts;
    fields["confirmed_relations"]=confirmed.size();
    for (unsigned id:{1u,2u,16u}) {
        std::string unit=id==1?"stride":id==2?"spp":"btu";
        fields["issued_"+unit]=totals.issued[id];
        fields["filled_"+unit]=totals.fills[id];
        fields["used_"+unit]=totals.used[id];
        fields["late_"+unit]=totals.late[id];
        fields["unused_"+unit]=totals.unused[id];
    }
    for (unsigned i=0;i<=3;++i) fields["hop_"+std::to_string(i)]=s.hops[i];
#define M9_COUNT(key) fields[#key]=s.key
    M9_COUNT(observations); M9_COUNT(skipped_observations);
    M9_COUNT(trigger_drops); M9_COUNT(step); M9_COUNT(opened);
    M9_COUNT(filled); M9_COUNT(returned); M9_COUNT(untyped_fills);
    M9_COUNT(xlat_hits); M9_COUNT(xlat_misses); M9_COUNT(xlat_faults);
    M9_COUNT(xlat_rejected); M9_COUNT(probe_busy);
    M9_COUNT(xlat_busy); M9_COUNT(probes); M9_COUNT(read_attempts);
    M9_COUNT(reads); M9_COUNT(retries); M9_COUNT(expired);
    M9_COUNT(jobs_full); M9_COUNT(issue_full); M9_COUNT(present);
    M9_COUNT(inflight); M9_COUNT(duplicates); M9_COUNT(max_jobs);
    M9_COUNT(max_queue); M9_COUNT(contradictions); M9_COUNT(feedback_lost);
    M9_COUNT(follow_present); M9_COUNT(follow_inflight); M9_COUNT(follow_duplicate);
    M9_COUNT(follow_expired); M9_COUNT(follow_translation); M9_COUNT(follow_full);
#undef M9_COUNT
    std::ofstream json(dir+"/m9.json");
    json<<"{";
    bool first=true;
    for (const auto &kv:fields) {
        json<<(first?"":",")<<"\n  \""<<kv.first<<"\": "<<kv.second;
        first=false;
    }
    json<<"\n}\n";
    json.close();
    fatal_if(!json,"M9 counter output failed");
}
} // namespace gem5
