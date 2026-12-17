// Exercise a real IMP plan through translation, cache read and issue.
#include "../np_ext/imp_path.hh"
#include <cassert>
#include <sstream>
#include <vector>

namespace {
using namespace m9;
constexpr Word Index=0x10000, Data=0x20000;

struct Memory : Port {
    Word now=0, future=0, payload=0, returned=0;
    bool fault=true;
    std::vector<Word> queries;
    State probe(Word pa) override {
        return pa==line(future)?State::Resident:State::Missing;
    }
    bool read(Word pa,unsigned width,Word &v) override {
        assert(pa==future && width==4);
        returned=now;
        v=payload;
        return true;
    }
    Xlat translate(Word va,Word,Word &pa) override {
        if (!fault && queries.size()) assert(returned && now>returned);
        queries.push_back(va);
        pa=va;
        return fault?Xlat::Fault:Xlat::Hit;
    }
    void wake(Word) override {}
    void packetReady(Word) override {}
    void trace(unsigned,unsigned,Word,Word,Word,bool) override {}
    void seen(const Relation &) override { assert(false); }
};

void trial(unsigned lead, Word payload, bool fault, unsigned capacity=8) {
    Memory m;
    Engine issuer({0,32,1,1,2},m);
    std::istringstream config(std::to_string(lead) + (capacity==8?"":" "+std::to_string(capacity)));
    imp::Path policy(config,issuer);
    Word seq=0;
    auto advance=[&](unsigned n){
        while(n--){
            ++m.now;
            policy.tick(m.now);
            issuer.tick(m.now);
        }
    };
    auto access=[&](Word pc,Word va,Word v,bool miss){
        policy.demand(m.now,++seq,pc,va,4,miss);
        policy.commit(m.now,seq,pc,va,v,4,0);
        advance(Detector::ObserveCycles);
    };
    // Fail warm-up translations but retain the trained predictor.
    for (unsigned i=0;i<24;++i) {
        Word value=(19*i+3)%37;
        access(11,Index+4*i,value,false);
        access(12,Data+4*value,0,true);
    }
    advance(128);
    assert(!issuer.pendingJobs());
    policy.reset();
    std::map<std::string,Word> counters;
    policy.report(counters);
    assert(counters["imp_update_capacity"]==capacity);
    assert(counters["imp_output_capacity"]==8 && counters["imp_launch_spacing"]==4);
    m.fault=fault;
    m.future=Index+4*(24+lead);
    m.payload=payload;
    m.queries.clear();
    // Supply only the address of the current element. No value is provided.
    policy.demand(m.now,++seq,11,Index+4*24,4,false);
    assert(m.queries.empty());
    advance(100);
    assert(m.queries.size()==(fault?1:2) && m.queries[0]==m.future);
    if (fault) {
        assert(!m.returned && !issuer.occupancy());
    } else {
        assert(m.queries[1]==Data+4*payload);
        Request r{};
        assert(issuer.pop(m.now,r) && r.source==ChildPlan && r.va==Data+4*payload);
    }
}
} // namespace

int main() {
    trial(16,571,false);
    trial(16,401,false,96);
    trial(32,201,false);
    trial(8,65,true);
}
