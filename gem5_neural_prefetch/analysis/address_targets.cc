// Offline labels. No file from this pass is needed to generate a prediction.
// Use the frozen issuer's actual handoffs, including slots that ended up empty.
#define M12_REPLAY_TEST
#include "indicator_replay.cc"

namespace address {
using namespace m12;
enum Flags : Byte { Observed=1, Fixed128=2, Preset=4 };

// Little endian. The half-open CSR edge range ends at Row::end. Cycle fields
// share the aligned 16-cycle epoch origin used in frozen_schedule.cc.
struct Row { I event, slot, at, end; };
struct Target {
    I id; // 2 * gap ordinal + line fragment
    int16_t delta;
    Byte flags, spare;
    I deadline, issue;
};
struct Outcome {
    U ticks;
    Byte need, pf_obs, pf_fixed, d32, onset, pad[3];
};
static_assert(sizeof(Row)==16 && sizeof(Target)==16 && sizeof(Outcome)==16);

I deadline(const Edge &e, int service) {
    return service < 0 ? e.observedDeadline : (e.issue >= I(service) ? e.issue-service : 0);
}

// Verify the previous full-system results independently from the frozen slots,
// including chronological ownership of fragments shared between taps.
struct Audit {
    std::vector<Byte> fixed, packed, pf;
    U fixedBy[3]{}, packedBy[3]{}, positive=0, timely=0;
    std::vector<std::pair<I,I>> candidates;
    explicit Audit(size_t n): fixed(n), packed(n), pf(n) {}

    void accept(const Dataset &d,I i,const I *slots,I width,int service) {
        auto &ev=d.events[i];
        candidates.clear();
        bool positiveNow=false;
        for (I j=i?d.events[i-1].end:0;j<ev.end;++j) {
            const auto &e=d.edges[j];
            const I due=deadline(e,service);
            if (due<slots[0]) continue;
            I g=e.id/2;
            Byte bit=1u<<(e.id&1);
            if (ev.tap==Commit) { ++timely; positiveNow=true; }
            if (e.preset<width && slots[e.preset]<=due) {
                if (ev.tap!=Commit) pf[g]|=bit;
                if (!(fixed[g]&bit)) ++fixedBy[ev.tap];
                fixed[g]|=bit;
            }
            if (!(packed[g]&bit)) candidates.emplace_back(due,e.id);
        }
        positive+=positiveNow;
        std::sort(candidates.begin(),candidates.end());
        I lane=0;
        for (auto [due,id]:candidates) {
            Byte bit=1u<<(id&1);
            if (due<slots[lane] || (packed[id/2]&bit)) continue;
            packed[id/2]|=bit;
            ++packedBy[ev.tap];
            if (++lane==width) break;
        }
    }
    void report(const Dataset &d,int service) const {
        for (bool ideal : {false,true}) {
            const auto &m=ideal?packed:fixed;
            const auto &hits=ideal?packedBy:fixedBy;
            Counts total,other;
            for (size_t i=0;i<m.size();++i) {
                const auto &g=d.gaps[i];
                if ((m[i]&g.need)==g.need) total.record(g);
                if ((pf[i]&g.need)==g.need) other.record(g);
            }
            std::cout<<service<<','<<(ideal?"packed":"preset")<<','<<timely<<','<<positive
                     <<','<<other.n<<','<<other.ticks;
            std::cout<<','<<total.n<<','<<total.ticks<<','<<total.onset<<','<<total.onsetTicks;
            for (auto tap:{Commit,Producer,Fill}) std::cout<<','<<hits[tap];
            std::cout<<'\n';
        }
    }
};

struct Labels {
    std::vector<Row> rows;
    std::vector<Target> edges;
    std::vector<Outcome> gaps;
    Audit obs,sim;
    explicit Labels(size_t n):obs(n),sim(n){}

    void collect(const Dataset &d, const std::vector<Header> &h, const std::vector<Load> &loads,
                 const std::vector<Byte> &gate, const std::vector<I> &book,I width) {
        std::vector<U> lines;
        for (auto &x:loads) if (x.gap()) lines.push_back(x.va>>6);
        assert(lines.size()==d.gaps.size() && gate.size()==h.size() && h.size()==d.events.size());
        size_t ptr=0;
        for (I i=0;i<h.size();++i) {
            if (gate[i]!=7) continue;
            I n=h[i].tap==Fill?width:1;
            assert(ptr+n<book.size() && book[ptr]==i);
            const I *slots=&book[ptr+1];
            ptr+=1+n;
            obs.accept(d,i,slots,n,-1);
            sim.accept(d,i,slots,n,128);
            if (h[i].tap!=Commit) continue;
            auto &e=d.events[i];
            auto &x=loads.at(h[i].ordinal);
            assert(x.commit==h[i].tick);
            for (I j=i?d.events[i-1].end:0;j<e.end;++j) {
                auto &a=d.edges[j];
                int64_t delta=int64_t(lines[a.id/2]+(a.id&1))-int64_t(x.va>>6);
                assert(delta && delta>=-64 && delta<=64);
                Byte flags=(slots[0]<=a.observedDeadline?Observed:0) |
                           (slots[0]<=deadline(a,128)?Fixed128:0) | (a.preset==0?Preset:0);
                edges.push_back({a.id,int16_t(delta),flags,0,a.observedDeadline,a.issue});
            }
            assert(edges.size()<=UINT32_MAX);
            rows.push_back({i,slots[0],e.at,I(edges.size())});
        }
        assert(ptr==book.size());
        for (size_t i=0;i<d.gaps.size();++i) {
            auto &g=d.gaps[i];
            gaps.push_back({g.ticks,g.need,obs.pf[i],sim.pf[i],g.d32,g.onset,{}});
        }
    }
};

template<class T> void save(const std::string &path,const std::vector<T> &data) {
    std::ofstream out(path,std::ios::binary);
    out.exceptions(std::ios::failbit|std::ios::badbit);
    out.write(reinterpret_cast<const char*>(data.data()),data.size()*sizeof(T));
    out.close();
}
} // namespace address

#ifndef ADDRESS_TARGETS_TEST
int main(int argc,char **argv) {
    if (argc!=8) throw std::runtime_error("usage: address_targets graph state schedule out period enable fill_width");
    std::string src=std::string(argv[1])+"/",state=std::string(argv[2])+"/",
                schedule=std::string(argv[3])+"/",out=std::string(argv[4])+"/";
    U period=std::stoull(argv[5]), enable=std::stoull(argv[6]);
    const auto loads=read<Load>(src+"load.bin");
    const auto h=read<Header>(state+"anchors.bin");
    m12::Dataset d;
    d.encode(loads,read<Byte>(src+"fragments.bin"),h,read<Byte>(src+"events.bin"),
             read<m12::Epoch>(src+"issuer.bin"),period,enable);
    address::Labels y(d.gaps.size());
    y.collect(d,h,loads,read<Byte>(schedule+"gate.u8"),read<I>(schedule+"slots.bin"),std::stoul(argv[7]));
    address::save(out+"rows.bin",y.rows);
    address::save(out+"edges.bin",y.edges);
    address::save(out+"gaps.bin",y.gaps);
    std::cout<<"service,choice,timely_edges,positive_commits,pf_hit,pf_ticks,hit,hit_ticks,"
                "hit_onset,hit_onset_ticks,fragments_C,fragments_P,fragments_F\n";
    y.obs.report(d,-1);
    y.sim.report(d,128);
}
#endif
