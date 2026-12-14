// Online distance control. No supervised labels, demand graph or target files.
#define M12_TEST
#include "indicator_state.cc"

namespace distance {
struct Ring {
    std::vector<int8_t> changes;
    unsigned count=0, strength=0;
    int sum=0, prediction=0;

    explicit Ring(size_t n):changes(n) { assert(n); }

    void publish(const Entry &e) {
        if (e.used==1) {
            count=0;
            sum=0;
            prediction=0;
            strength=0;
            return;
        }
        int step=int(e.step)-128;
        if (!step) return;
        if (std::abs(step)>64) {
            // A large jump breaks a run. Retain the learned distance.
            count=0;
            sum=0;
            return;
        }
        if (count==changes.size()) sum-=changes.front();
        else ++count;
        std::move(changes.begin()+1,changes.end(),changes.begin());
        changes.back()=int8_t(step);
        sum+=step;
        if (count!=changes.size() || !(e.gap&1) || !sum || std::abs(sum)>64) return;
        // Only completed gaps train the prediction. Disagreements weaken the
        // old distance. A new candidate wins when its predecessor loses support.
        if (!strength || sum==prediction) {
            prediction=sum;
            strength=std::min(3u,strength+1);
        } else {
            --strength;
            if (!strength) { prediction=sum; strength=1; }
        }
    }
};

struct Model {
    std::vector<Ring> rows;
    std::vector<int8_t> output;
    unsigned depth;
    Model(unsigned slots,unsigned n):rows(slots,Ring(n)),depth(n) {}
    void emit(size_t index,bool hit) {
        output.push_back(hit?int8_t(rows[index].prediction):0);
    }
};
} // namespace distance

#ifndef ADDRESS_TABLE_TEST
int main(int argc,char **argv) {
    if(argc<10) throw std::runtime_error(
        "usage: address_table state mask period slots smoothing delay fifo output H...");
    std::string src=std::string(argv[1])+"/", dst=std::string(argv[8])+"/";
    auto mask=read<Byte>(argv[2]);
    U period=std::stoull(argv[3]);
    unsigned slots=std::stoul(argv[4]);
    State state(slots,std::stoul(argv[5]),std::stoul(argv[6]),std::stoul(argv[7]));
    std::vector<distance::Model> models;
    for (int i=9;i<argc;++i) models.emplace_back(slots,std::stoul(argv[i]));
    std::ifstream anchors(src+"anchors.bin",std::ios::binary),signals(src+"signals.bin",std::ios::binary);
    auto publish=[&](const Entry &e) {
        size_t slot=&e-state.table.data();
        for (auto &m:models) m.rows[slot].publish(e);
    };
    Header h;
    Signal s;
    size_t n=0;
    while(anchors.read(reinterpret_cast<char*>(&h),sizeof h)) {
        if(!signals.read(reinterpret_cast<char*>(&s),sizeof s)) throw std::runtime_error("signals");
        auto x=state.query(h,s,h.tick/period,0,publish);
        if(h.tap==Commit && mask.at(n)==7) {
            size_t slot=&state.slot(s.pc)-state.table.data();
            for (auto &m:models) m.emit(slot,x[7]);
        }
        ++n;
    }
    if(!anchors.eof() || mask.size()!=n || !n) throw std::runtime_error("invalid trace");
    for (auto &m:models) {
        std::ofstream out(dst+"table"+std::to_string(m.depth)+".bin",std::ios::binary);
        out.exceptions(std::ios::failbit|std::ios::badbit);
        out.write(reinterpret_cast<const char*>(m.output.data()),m.output.size());
        out.close();
    }
    std::cout<<models[0].output.size()<<'\n';
}
#endif
