// Produce logged-policy features without reading the future match graph.
#include "distance_state.hh"
int main(int argc,char **argv) {
    using namespace dist;
    if(argc!=5) throw std::runtime_error("window slots horizon behavior");
    Record r;
    r.dir=std::string("raw/feedback/")+argv[1]+"/";
    r.old=std::string("raw/address/")+argv[1]+"/";
    r.commits=read<Row>(r.old+"rows.bin");
    Source src(r);
    auto ids=read<I>(r.dir+"sample.u32");
    auto pred=read<int8_t>(r.dir+argv[4]);
    Shape z{};
    z.slots=std::stoul(argv[2]);
    z.horizon=std::stoul(argv[3]);
    std::string key;
    I hist;
    while(std::cin>>key>>z.bins>>z.width>>z.stride>>z.depth>>z.decay>>hist) {
        Bank bank(z,src);
        std::vector<int8_t> v;
        const unsigned n=z.bins+3;
        v.reserve(ids.size()*(hist+1)*n);
        std::vector<int8_t> memory(hist*n*z.slots);
        size_t j=0;
        int8_t x[MaxInputs];
        for(I i=0;i<r.commits.size();++i) {
            const auto &q=r.commits[i];
            const auto &m=src.meta[i];
            assert(m.event==q.event);
            auto &e=bank.lookup(i,q.at,x);
            if(j<ids.size()&&i==ids[j]) {
                v.insert(v.end(),x,x+n);
                ++j;
            }
            if(hist) {
                auto *ptr=memory.data()+z.index(m.pc)*n*hist;
                if(!e.n) std::fill(ptr,ptr+n*hist,0);
                if(j && ids[j-1]==i) v.insert(v.end(),ptr,ptr+n*hist);
                std::move(ptr+n,ptr+n*hist,ptr);
                std::copy_n(x,n,ptr+(hist-1)*n);
            }
            e.add(z,{m.line,q.at,q.slot,pred[i],false});
        }
        assert(j==ids.size() && v.size()==ids.size()*(hist+1)*n);
        address::save(r.dir+key+".x",v);
    }
}
