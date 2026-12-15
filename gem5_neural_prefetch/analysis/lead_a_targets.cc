// Label only reachable lines. No target data is visible to StreamA.
#include "distance_state.hh"
#include <fstream>

namespace lead {
using namespace dist;
enum Channel { Reachable, Timely, Onset, Loose, Columns };
using Targets=std::array<unsigned,Columns>;
inline void add(Targets &x, const Target &edge, const Outcome &gap, I ready, I lag) {
    // One line can complete this load only if it is the sole residual fragment.
    const unsigned missing = gap.need & ~gap.pf_obs;
    if (missing != (1u << (edge.id & 1)) || !(edge.flags & address::Observed)) return;
    ++x[Reachable];
    if (ready > edge.deadline) return;
    ++x[Timely];
    x[Onset] += gap.onset;
    x[Loose] += edge.deadline - ready >= lag;
}

void collect(const Record &r, const Shape &shape, Timing t, const std::vector<I> &ids,
             const std::vector<Meta> &meta, const std::vector<int8_t> &actions, std::ostream &out) {
    Compute engine(r);
    Recent recent;
    size_t next = 0;
    for (I i=0; i<r.commits.size(); ++i) {
        const auto &q=r.commits[i];
        I ready=engine.reserve(q.at,t);
        if (next<ids.size() && ids[next]==i) {
            for (I k=0; k<shape.bins; ++k) {
                const int delta=recent.choose(shape,meta[i].line,k);
                Targets x{};
                if (delta) for (I j=i?r.commits[i-1].end:0; j<q.end; ++j) {
                    const auto &edge=r.edges[j];
                    if (edge.delta==delta)
                        add(x,edge,r.gaps.at(edge.id/2),std::max(q.slot,ready),t.delay);
                }
                out.write(reinterpret_cast<const char *>(x.data()),sizeof(x));
            }
            ++next;
        }
        if (actions[i]) recent.push(meta[i].line+actions[i]);
    }
    assert(next==ids.size());
}
} // namespace lead

#ifndef LEAD_A_UNIT
int main(int argc,char **argv) {
    using namespace lead;
    auto r=load(argc,argv);
    auto ids=read<I>(r.dir+"sample.u32");
    auto meta=read<Meta>(r.old+"history_meta.bin");
    std::string name,prior;
    Shape z{};
    Timing t;
    while (std::cin>>name>>prior>>z.bins>>z.width>>z.stride>>z.depth>>z.decay>>z.slots>>z.horizon
                  >>t.delay>>t.work>>t.shared) {
        z.check();
        const auto logged=read<int8_t>(r.dir+prior);
        assert(logged.size()==r.commits.size() && meta.size()==logged.size());
        std::ofstream out(name,std::ios::binary);
        out.exceptions(std::ios::badbit|std::ios::failbit);
        collect(r,z,t,ids,meta,logged,out);
    }
}
#endif
