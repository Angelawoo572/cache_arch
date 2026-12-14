// Ordered observations from the same published updates as the scalar gate.
#define M12_TEST
#include "indicator_state.cc"

namespace history {
constexpr unsigned Depth = 16;
struct Step {
    Byte flags=0, interval=0, service=0, delta=128;
};
using Sequence = std::array<Step, Depth>;
using Row = std::array<std::array<Byte,8>, Depth>;
static_assert(sizeof(Sequence)==64 && sizeof(Row)==128);

Byte encode(U cycles) {
    return Byte(31-__builtin_clz(1u+clip(cycles)));
}

struct History {
    State state;
    std::vector<Sequence> sequences;

    History(unsigned slots, unsigned shift, unsigned delay, unsigned fifo)
        : state(slots,shift,delay,fifo), sequences(slots) {}

    Sequence &at(U pc) {
        return sequences[&state.slot(pc)-state.table.data()];
    }

    Features query(const Header &h, const Signal &s, U t, U pressure) {
        // The baseline gate invokes this hook after each visible commit.
        return state.query(h,s,t,pressure,[this](const Entry &e) {
            auto &seq=at(e.pc);
            if (e.used==1) seq={};
            std::move(seq.begin()+1,seq.end(),seq.begin());
            Byte mask=1 | ((e.gap&1)<<1) | ((e.late&1)<<2)
                        | ((e.stride&1)<<3) | ((e.spp&1)<<4);
            seq.back()={mask,encode(e.lastInterval),encode(e.lastService),Byte(e.step)};
        });
    }
    const Sequence &lookup(U pc) {
        static const Sequence empty{};
        auto &e=state.slot(pc);
        return e.used && e.pc==pc ? at(pc) : empty;
    }
};

Row expand(const Sequence &seq) {
    Row y{};
    for(unsigned i=0;i<Depth;++i) {
        const Step &v=seq[i];
        for (unsigned b=0;b<5;++b) y[i][b]=(v.flags>>b)&1;
        y[i][5]=v.interval;
        y[i][6]=v.service;
        y[i][7]=v.delta;
    }
    return y;
}
} // namespace history

#ifndef NEURAL_HISTORY_TEST
int main(int argc,char **argv) {
    using namespace history;
    if(argc!=8 && argc!=10)
        throw std::runtime_error("window period slots shift delay fifo dense|both|sample [tag outfile]");
    std::string dir=std::string(argv[1])+"/", mode=argv[7];
    const bool sample=mode=="sample", both=mode=="both";
    if(sample!=(argc==10) || (!sample && !both && mode!="dense"))
        throw std::runtime_error("history mode");
    std::ios_base::sync_with_stdio(false);
    U period=std::stoull(argv[2]);
    History hist(std::stoul(argv[3]),std::stoul(argv[4]),std::stoul(argv[5]),std::stoul(argv[6]));
    auto occ=read<Pressure>(dir+"occupancy.bin");
    std::ifstream anchors(dir+"anchors.bin",std::ios::binary),signals(dir+"signals.bin",std::ios::binary);
    std::vector<I> ids;
    std::vector<Features> reference;
    std::ofstream out;
    if(sample) {
        ids=read<I>(dir+"sample.bin");
        reference=read<Features>(dir+"sample"+argv[8]+".bin");
        if(ids.size()!=reference.size()) throw std::runtime_error("reference shape");
        out.open(argv[9],std::ios::binary);
    }
    U pos=0,n=0,checked=0,full=0,cold=0,valid=0;
    Header h;
    Signal s;
    while(anchors.read(reinterpret_cast<char*>(&h),sizeof h)) {
        if(!signals.read(reinterpret_cast<char*>(&s),sizeof s)) throw std::runtime_error("signals");
        while(pos<occ.size() && occ[pos].tick<h.tick) ++pos;
        auto x=hist.query(h,s,h.tick/period,pos?occ[pos-1].packed:0);
        if(sample) {
            if(checked<ids.size() && ids[checked]==n) {
                if(x!=reference[checked]) throw std::runtime_error("state mismatch");
                auto y=expand(hist.lookup(s.consumer));
                unsigned k=0;
                for(const auto &z:y) k+=z[0];
                if(k!=x[7]) throw std::runtime_error("history length");
                valid+=k;
                cold+=k==0;
                full+=k==Depth;
                out.write(reinterpret_cast<const char*>(&y),sizeof y);
                ++checked;
            }
        } else {
            const auto &seq=hist.lookup(s.consumer);
            if(both) std::cout.write(reinterpret_cast<const char*>(x.data()),sizeof x);
            std::cout.write(reinterpret_cast<const char*>(seq.data()),sizeof seq);
        }
        ++n;
    }
    if(!anchors.eof() || !n || checked!=ids.size() || !std::cout)
        throw std::runtime_error("history stream");
    if(sample) {
        out.close();
        if(!out) throw std::runtime_error("history samples");
        const auto &st=hist.state;
        std::cout<<n<<","<<st.hits<<","<<st.collisions<<","<<st.drops<<","<<st.peak
                 <<","<<checked<<","<<cold<<","<<full<<","<<valid<<"\n";
    }
}
#endif
