// Paired counterfactual replay. Every pass shares a frozen gate schedule.
// Shadow state never feeds back into the admission or address streams.
#define PLAN_TRACE_TEST
#include "plan_trace.cc"
#include "discover_stream.hh"

namespace check {
using namespace plan;
using discover::Edge;
struct Pick {
    Edge edge;
    int vote;
    int delta;
    bool shared = false;
};
using Stream = std::vector<Pick>;
struct Timing {
    U busy, mac, queryDrops, keyDrops, writeDrops;
};
struct Config {
    U period, base, horizon, delay;
    int distance, support, beta;
    unsigned duration;
};

// Keep one sidecar transform table with the same tag replacement and
// accepted write sequence. The real clock alone decides who gets through.
Stream replay(const std::vector<Load>& loads, const std::vector<I>& gates, const Config& cfg,
              const std::string& net, const std::string& original, bool charge, Timing& t) {
    discover::Sim sim;
    sim.net.load(net);
    sim.history = sim.net.h;
    sim.beta = charge ? cfg.beta : 0;
    sim.support = cfg.support;
    sim.clk.reserved = &gates;
    sim.clk.duration = cfg.duration;
    discover::Table shadow;
    Stream out;
    for (I i=0; i<loads.size(); ++i) {
        const auto& z = loads[i];
        I at = I(ceilDiv(z.commit,cfg.period)-cfg.base);
        for (const auto& pending : sim.m.pending) {
            if (pending.ready >= at) break;
            auto* row = shadow.get(pending.producer,i,false);
            if (row) row->learn(pending,cfg.beta);
        }
        U count = sim.accepted;
        sim.step(z,i,at,cfg.period);
        if (sim.accepted == count) continue;
        auto& r = *shadow.get(z.pc,i,true);
        int ctx = r.advance(z.va);
        if (sim.m.edges.size() == out.size()) continue;
        auto e = sim.m.edges.back();
        assert(e.ordinal == i && r.cons == e.consumer && r.step == e.stride);
        assert(r.support == e.support && r.stamp + e.age == at);
        assert(e.displacement == r.choose(ctx,sim.beta));
        out.push_back({e,r.choose(ctx,0),r.choose(ctx,cfg.beta)});
    }
    auto expected = read<Edge>(original);
    assert(sim.m.edges.size() == expected.size() && expected.size() == out.size());
    if (!expected.empty()) {
        assert(!std::memcmp(sim.m.edges.data(),expected.data(),expected.size()*sizeof(Edge)));
    }
    t = {sim.clk.busy,sim.clk.mac,sim.skipped,sim.late,sim.m.discard};
    return out;
}

void align(Stream& a,Stream& b) {
    size_t i=0, j=0;
    while (i<a.size() && j<b.size()) {
        const Edge& x = a[i].edge;
        const Edge& y = b[j].edge;
        if (x.ordinal < y.ordinal) { ++i; continue; }
        if (x.ordinal > y.ordinal) { ++j; continue; }
        assert(x.producer == y.producer);
        a[i].shared = b[j].shared = x.consumer == y.consumer;
        ++i; ++j;
    }
}

struct Results {
    U events=0, verified=0, gap=0, lines=0, root=0;
    U differences=0, lineChange=0, rootRead=0, rootChange=0, delay=0;
    void print() const {
        std::cout<<','<<events<<','<<verified<<','<<gap<<','<<lines<<','<<root
                 <<','<<differences<<','<<lineChange<<','<<rootRead<<','<<rootChange<<','<<delay;
    }
};
using Key = std::tuple<U,U,bool>;
using Pair = std::map<Key, std::array<Results,4>>;
using RootIds = std::map<Key, std::map<I,Byte>>;
using Masks = std::array<std::vector<Byte>,2>;

// One set per metric. Bit j means this dynamic instance was reached by
// policy j. Duplicates from another producer or root contribute only once.
void inspect(const Stream& stream, const std::vector<Load>& loads, const Image& image,
             const Audit& labels, const Config& cfg, int schedule, Pair& pairs,
             Masks& all, Masks& common, RootIds& ids) {
    Context state;
    auto cycle = [&](U t) { return I(ceilDiv(t,cfg.period)-cfg.base); };
    I pos=0;
    for (const auto& p:stream) {
        const Edge& e = p.edge;
        auto& r = pairs[{e.producer,e.consumer,p.shared}];
        const auto& z = loads[e.ordinal];
        I at = cycle(z.commit);
        while (pos<e.ordinal && cycle(loads[pos].commit)+cfg.delay<at) {
            auto& x = loads[pos++];
            state.get(x.pc).add(x,cycle(x.commit),ceilDiv(x.service,cfg.period));
        }
        auto& s = state.get(z.pc);
        U service = std::max<U>(1,s.pc==z.pc ? s.service : ceilDiv(z.service,cfg.period));
        U rootAddress = z.va + int64_t(e.stride)*cfg.distance;
        U word = image.word(rootAddress);
        // Same 25-cycle logging delay as plan_targets.records, before contention.
        U ready = at + e.pad + 25 + service;
        I match = 0;
        for (size_t j=e.ordinal+1; j<loads.size() && j<=e.ordinal+16; ++j) {
            const auto& d = loads[j];
            if (d.commit > z.commit+cfg.horizon*cfg.period || d.pc == e.producer) break;
            if (d.pc == e.consumer) { match=j; break; }
        }
        auto changed = [&](U v) { return (v+p.vote)/64 != (v+p.delta)/64; };
        for (int variant=0; variant<2; ++variant) {
            int code = 2*schedule+variant;
            int offset = variant ? p.delta : p.vote;
            Results& m = r[code];
            ++m.events;
            m.differences += p.vote != p.delta;
            m.lineChange += changed(z.value);
            m.delay += e.pad;
            if (match) {
                const auto& observed = loads[match];
                bool exact = observed.va == z.value+offset;
                m.verified += exact;
                m.lines += observed.va/64 == (z.value+offset)/64;
                if (exact && observed.gap()) {
                    ++m.gap;
                    all[0][match] |= 1u<<code;
                    if (p.shared) common[0][match] |= 1u<<code;
                }
            }
            if (!word) continue;
            ++m.rootRead;
            m.rootChange += changed(word);
            Response target = labels.check(word+offset,e.consumer,z.commit);
            if (target.id == missing || target.due < ready) continue;
            ++m.root;
            all[1][target.id] |= 1u<<code;
            ids[{e.producer,e.consumer,false}][target.id] |= 1u<<code;
            if (p.shared) ids[{e.producer,e.consumer,true}][target.id] |= 1u<<code;
            if (p.shared) common[1][target.id] |= 1u<<code;
        }
    }
}

void experiment(int argc,char** argv) {
    if (argc != 11) throw std::runtime_error("window period base horizon delay graph distance support beta interval");
    std::string w = argv[1], raw = "raw/plan/"+w+"/", input = "raw/m11/"+w+"/";
    Config cfg{std::stoull(argv[2]),std::stoull(argv[3]),std::stoull(argv[4]),std::stoull(argv[5]),
               std::stoi(argv[7]),std::stoi(argv[8]),std::stoi(argv[9]),unsigned(std::stoi(argv[10]))};
    auto l = read<Load>(input+"load.bin");
    auto gates = read<I>("raw/feedback/"+w+"/queries.bin");
    Audit labels(l,read<Byte>(input+"fragments.bin"),cfg.period,cfg.base,cfg.horizon);
    Image image(argv[6],l);
    std::string seed,fit,net,qtag,dtag;
    while (std::cin>>seed>>fit>>net>>qtag>>dtag) {
        std::string prefix=w+","+seed+","+fit+",";
        std::array<Timing,2> cost{};
        auto q = replay(l,gates,cfg,net,raw+"edges_"+qtag+".bin",false,cost[0]);
        auto d = replay(l,gates,cfg,net,raw+"edges_"+dtag+".bin",true,cost[1]);
        align(q,d);
        Pair by;
        RootIds ids;
        Masks all{std::vector<Byte>(l.size()),std::vector<Byte>(2*labels.gaps)};
        Masks common = all;
        inspect(q,l,image,labels,cfg,0,by,all,common,ids);
        inspect(d,l,image,labels,cfg,1,by,all,common,ids);
        for (auto& [key,counts]:by) {
            auto [a,b,c]=key;
            for (int i=0;i<4;++i) {
                std::cout<<"pair,"<<prefix<<"0x"<<std::hex<<a<<",0x"<<b<<std::dec<<','<<c<<','<<i;
                counts[i].print();
                std::cout<<'\n';
            }
        }
        for (const auto& [key,records]:ids) {
            auto [a,b,c] = key;
            std::array<U,16> bins{};
            for (auto& elem:records) ++bins[elem.second];
            for (int k=1; k<16; ++k) {
                if (!bins[k]) continue;
                std::cout<<"root_pair,"<<prefix<<"0x"<<std::hex<<a<<",0x"<<b<<std::dec
                         <<','<<c<<','<<k<<','<<bins[k]<<'\n';
            }
        }
        for (int i=0;i<2;++i) {
            auto& t = cost[i];
            std::cout<<"cost,"<<prefix<<i<<','<<t.busy<<','<<t.mac<<','<<t.queryDrops
                     <<','<<t.keyDrops<<','<<t.writeDrops<<'\n';
            for (bool c:{false,true}) {
                std::array<U,16> bins{};
                for (auto mask:(c?common:all)[i]) ++bins[mask];
                for (int k=1; k<16; ++k) {
                    std::cout<<"mask,"<<prefix<<(i?"root":"direct")<<','<<c<<','<<k<<','<<bins[k]<<'\n';
                }
            }
        }
    }
    if (!std::cin.eof()) throw std::runtime_error("incomplete jobs");
}
} // namespace check

#ifndef DELTA_CHECK_TEST
int main(int argc,char** argv) { check::experiment(argc,argv); }
#endif
