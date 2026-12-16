// C++17 directed checks for the live shared-root path and its finite ports.
#include "../np_ext/m9_engine.hh"

#include <cassert>
#include <iostream>
#include <vector>

namespace {
using namespace m9;
using Edges=std::array<Relation,4>;
using Values=std::vector<Word>;
constexpr Word P=11, Root=0x123008, A=0x234000, B=0x345000, C=0x456000;
constexpr Word phys(Word va) {return 0x40000000+va;}

struct Memory : Port {
    Word now=100;
    unsigned delay=10;
    bool fault=false,split=false,migrate=false;
    bool separateLeafQueue() const override {return split;}
    bool waitOnMigration() const override {return migrate;}
    Values translated,translatedAt,reads,readAt;
    std::map<Word,Word> contents;
    std::map<Word,State> state;
    State probe(Word pa) override {
        assert(pa==line(pa));
        return state.count(pa)?state.at(pa):State::Missing;
    }
    std::vector<bool> probes;
    State probeFor(Word pa,bool terminal) override {
        probes.push_back(terminal);
        return probe(pa);
    }
    void install(Word va,Word value) {
        state[line(phys(va))]=State::Resident;
        contents[phys(va)]=value;
    }
    unsigned readCycles(Word) const override {return delay;}
    bool read(Word pa,unsigned bytes,Word &value) override {
        if(migrate && probe(line(pa))==State::Pending)return false;
        assert(probe(line(pa))==State::Resident && contents.count(pa));
        assert(bytes==4);
        reads.push_back(pa);
        readAt.push_back(now);
        value=contents.at(pa);
        return true;
    }
    Xlat translate(Word va,Word,Word &pa) override {
        translated.push_back(va);
        translatedAt.push_back(now);
        pa=phys(va);
        return fault?Xlat::Fault:Xlat::Hit;
    }
    void wake(Word at) override {assert(at>=now);}
    void packetReady(Word at) override {assert(at>now);}
    void trace(unsigned,unsigned,Word,Word,Word,bool) override {}
    void seen(const Relation &) override {assert(false);}
};

struct Run {
    Memory m;
    Engine e;
    explicit Run(unsigned lifetime=1024): e({0,1,2,1,2,lifetime},m) {
        e.learnedLimits(4,8,0);
    }
    void advance(unsigned cycles) {
        while (cycles--) e.tick(++m.now);
    }
    Request pop(unsigned hop,bool terminal) {
        assert(e.terminal()==terminal);
        Request r{};
        assert(e.pop(m.now,r));
        assert(r.seq==91 && r.hop==hop && r.terminal==terminal);
        assert(r.source==(hop?ChildPlan:PointerPlan));
        assert(m.probes.back()==terminal);
        return r;
    }
};

void sharedRoot()
{
    Run r;
    Edges first{{{P,21,A,4,2},{P,22,B,4,3}}};
    assert(r.e.predictList(100,101,P,Root,91,first,{},2));
    first={}; // The accepted descriptors must survive subsequent changes.
    r.advance(6);
    assert(r.e.pendingJobs()==2);
    auto root=r.pop(0,false);
    assert(root.pa==line(phys(Root)));
    r.m.state[root.pa]=State::Pending;
    r.advance(35);
    assert(r.m.reads.empty() && r.m.translated==Values{Root});
    r.m.install(Root,(Word(1)<<32)+37);
    r.advance(80);
    assert(r.m.reads==Values{phys(Root)});
    assert((r.m.translated==Values{Root,A+4*37,B+8*37}));
    assert(r.m.translatedAt[1]==r.m.readAt.front()+4); // two transforms and translation
    assert(r.m.translatedAt[2]==r.m.translatedAt[1]+4);
    assert(r.e.stats.list_reads==1 && r.e.stats.list_children==1);
    assert(!r.e.stats.list_duplicates && !r.e.pendingJobs());
    auto a=r.pop(1,true);
    r.advance(1);
    auto b=r.pop(1,true);
    assert(a.pa==line(phys(A+4*37)) && b.pa==line(phys(B+8*37)));
    assert(a.expires==root.expires && b.expires==root.expires && !r.e.occupancy());
}

void sharedChildLine()
{
    Run r;
    // One terminal child, two distinct fields, one repeated continuation.
    Edges first{{{P,21,A,4,2},{P,22,A+4,4,2},{P,23,A+8,4,2},{P,24,A+4,4,2}}};
    Edges second{{{}, {22,31,B,4,2},{23,32,C,4,3},{24,31,B,4,2}}};
    r.m.install(Root,1);
    assert(r.e.predictList(100,101,P,Root,91,first,second,4));
    second={};
    r.advance(24);
    assert(r.e.stats.list_reads==1 && r.e.stats.list_duplicates==3);
    assert(!r.e.stats.list_children && r.e.occupancy()==1);
    assert((r.m.translated==Values{Root,A+8}));
    auto child=r.pop(1,false);
    assert(child.pa==phys(A));
    r.m.state[child.pa]=State::Pending;
    r.advance(31);
    assert(r.m.reads==Values{phys(Root)} && r.e.pendingJobs()==2);
    r.m.install(A+8,7);
    r.m.install(A+12,15);
    r.advance(80);
    assert((r.m.reads==Values{phys(Root),phys(A+8),phys(A+12)}));
    assert(r.m.readAt[2]==r.m.readAt[1]+1);
    assert((r.m.translated==Values{Root,A+8,B+4*7,C+8*15}));
    assert(r.pop(2,true).va==B+4*7);
    r.advance(1);
    assert(r.pop(2,true).va==C+8*15);
    assert(!r.e.pendingJobs() && !r.e.occupancy());
}

void capacityAndExpiry()
{
    Run r;
    Edges first{{{P,21,A,4,2},{P,22,B,4,2},{P,23,C,4,2},{P,24,A+64,4,2}}};
    assert(!r.e.predictList(100,101,P,Root,91,first,{},0));
    assert(!r.e.predictList(100,101,P,Root,91,first,{},5));
    first[1].bytes=8;
    assert(!r.e.predictList(100,101,P,Root,91,first,{},2));
    first[1].bytes=4;
    r.m.fault=true;
    for (unsigned i=0;i<24;++i)
        assert(r.e.predictList(100,101,P,Root+4*i,91,first,{},4));
    assert(!r.e.predictList(100,101,P,Root,91,first,{},1));
    assert(r.e.stats.jobs_full==1 && r.e.pendingJobs()==96);
    r.advance(128);
    assert(!r.e.pendingJobs() && r.e.stats.xlat_faults==24 && r.m.reads.empty());
    Run stale(13);
    stale.m.install(Root,1);
    assert(stale.e.predictList(100,101,P,Root,91,first,{},2));
    stale.advance(64);
    assert(stale.e.stats.expired==1 && stale.m.reads.empty());
    assert(!stale.e.pendingJobs() && !stale.e.occupancy());
}

void differentDestinations()
{
    // A queued leaf in the LLC cannot supply an operand to an L2 chain.
    Run r;
    r.m.split=true;
    assert(r.e.predict(100,101,P,Root,91,false));
    assert(r.e.predictChain(100,102,P,Root,91,{P,21,A,4,2},{}));
    r.advance(10);
    assert(r.e.occupancy()==2 && !r.e.stats.duplicates);
    Request leaf{};
    assert(r.e.pop(r.m.now,leaf) && leaf.terminal && leaf.source==LocalPlan);
    r.advance(1);
    assert(r.pop(0,false).va==Root);
    r.m.install(Root,12);
    r.advance(48);
    assert(r.pop(1,true).va==A+48);

    Run moved;
    moved.m.migrate=true;
    moved.m.install(Root,42);
    assert(moved.e.predictChain(100,101,P,Root,91,{P,21,A,4,2},{}));
    moved.advance(8);
    moved.m.state[line(phys(Root))]=State::Pending;
    moved.advance(8);
    assert(!moved.e.occupancy() && moved.e.pendingJobs()==1);
    moved.m.install(Root,37);
    moved.advance(48);
    assert(moved.pop(1,true).va==A+4*37 && moved.e.stats.retries==1);
}

void postReturnMask()
{
    Run r;
    Edges first{{{P,21,A,4,2},{P,22,A+4,4,2},{P,23,A+8,4,2},{P,24,B,4,2}}};
    Edges second{{{21,31,B,4,2},{},{23,32,C,4,3},{24,33,C,4,2}}};
    first[0].drop=true; first[0].decision=138;
    first[1].decision=130;
    first[2].decision=137;
    first[3].drop=true; first[3].decision=129;
    r.m.install(Root,1);
    // First, denied, would require a missing field on the same resident
    // cache line as the third, authorized. Only the third field may be read.
    r.m.install(A+12,7);
    assert(r.e.predictList(100,101,P,Root,91,first,second,4));
    first={};second={};
    r.advance(37);
    assert(r.m.translated==Values{Root} && r.m.reads==Values{phys(Root)});
    assert(r.e.pendingJobs()==4 && !r.e.stats.proposal_child);
    r.m.install(Root,999); // The pending decision uses the latched return.
    r.advance(70);
    assert((r.m.translated==Values{Root,A+12,C+56}));
    assert((r.m.reads==Values{phys(Root),phys(A+12)}));
    assert(r.m.translatedAt[1]==142);
    assert(r.e.stats.mask_wait==1 && r.e.stats.mask_wait_cycles==24);
    assert(r.e.stats.mask_keep==2 && r.e.stats.mask_drop==2);
    assert(r.e.stats.list_reads==1 && r.e.stats.list_duplicates==1);
    assert(r.e.stats.proposal_child==3 && r.e.stats.same_path==1);
    assert(r.pop(2,true).va==C+56 && !r.e.pendingJobs());

    Run denied;
    denied.m.install(Root,1);
    Relation drop{P,21,A,4,2};
    drop.drop=true;
    drop.decision=139;
    assert(denied.e.predictChain(100,101,P,Root,91,drop,{}));
    denied.advance(60);
    assert(denied.m.translated==Values{Root} && denied.e.stats.mask_drop==1);
    assert(!denied.e.stats.proposal_child && !denied.e.pendingJobs());

    Run late(60);
    first[0]={P,21,A,4,2};first[0].decision=170;
    first[1]={P,22,B,4,2};
    late.m.install(Root,2);
    assert(late.e.predictList(100,101,P,Root,91,first,{},2));
    late.advance(40);
    assert(late.e.stats.mask_expired==1 && late.e.stats.mask_keep==1);
    assert(!late.e.stats.mask_wait && late.pop(1,true).va==B+8);
}

void overlapBeforeFilter()
{
    Run r;
    // The root call is first, but the A address is available earlier.
    assert(r.e.predictChain(100,102,P,Root,91,{P,21,A,4,2},{}));
    assert(r.e.predict(100,101,P,line(Root),91,false));
    assert(r.e.predict(100,103,P,Root+4,92,false));
    r.advance(15);
    const auto &s=r.e.stats;
    assert(s.proposal_a==2 && s.proposal_root==1 && !s.proposal_child);
    assert(s.root_after_a==1 && s.a_after_root==1);
    assert(s.cross_path==2 && s.same_path==1 && s.cross_same_trigger==1);
    assert(s.cross_before_queue==2 && s.cross_queued==2);
    assert(s.queue_cross==1 && s.queue_same==1 && s.duplicates==2);
    assert(r.e.occupancy()==1);

    Run b;
    b.m.install(Root,0);
    b.m.state[phys(A)]=State::Pending;
    assert(b.e.predictChain(100,101,P,Root,91,{P,21,A,4,2},{}));
    assert(b.e.predict(100,113,P,A+8,92,false));
    assert(b.e.predict(100,118,P,A+16,93,false));
    b.advance(25);
    assert(b.e.stats.child_after_a==1 && b.e.stats.a_after_child==1);
    assert(b.e.stats.cross_pending==2 && !b.e.stats.cross_queued);
    b.m.install(A,0);
    assert(b.e.predict(125,130,P,A,94,false));
    b.advance(15);
    assert(b.e.stats.cross_resident==1 && b.e.stats.cross_path==3);

    Run tie;
    tie.m.fault=true;
    assert(tie.e.predict(100,101,P,line(Root),91,false));
    assert(tie.e.predictChain(100,101,P,Root,91,{P,21,A,4,2},{}));
    tie.advance(1100);
    assert(tie.e.stats.cross_tie==1 && tie.e.stats.cross_path==1);
    assert(tie.e.predict(1200,1201,P,line(Root),92,false));
    tie.advance(5);
    std::map<std::string,Word> totals;
    tie.e.stats.overlap(totals);
    assert(totals.at("cross_path")==1 && !totals.at("same_path"));
    assert(totals.at("proposal_a")==2 && totals.at("proposal_root")==1);
}

void singleEdge()
{
    Run a,b;
    Edges first{{{P,21,A,4,2}}};
    for (Run *r : {&a,&b}) {
        r->m.delay=23;
        r->m.install(Root,2);
    }
    assert(a.e.predictChain(100,101,P,Root,91,first.front(),{}));
    assert(b.e.predictList(100,101,P,Root,91,first,{},1));
    a.advance(64);
    b.advance(64);
    assert(a.m.readAt==Values{127} && b.m.readAt==a.m.readAt);
    assert(a.m.translatedAt==b.m.translatedAt);
    assert(a.pop(1,true).va==b.pop(1,true).va);
    assert(!b.e.stats.list_reads && !b.e.stats.list_children);
}
} // namespace

int main()
{
    sharedRoot();
    sharedChildLine();
    capacityAndExpiry();
    singleEdge();
    differentDestinations();
    postReturnMask();
    overlapBeforeFilter();
    std::cout << "Shared reads, list issue, coalescing, timing and slot checks passed\n";
}
