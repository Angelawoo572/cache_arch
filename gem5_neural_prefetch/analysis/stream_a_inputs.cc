// Logged-policy training inputs. No target or issue-deadline file is read here.
#include "distance_state.hh"
#include <array>
#include <fstream>

namespace stream_inputs {
using namespace dist;
using Ctx = std::array<int16_t,42>;
constexpr unsigned H=8;
constexpr unsigned MaxDim=MaxInputs+3;

struct Events {
    std::array<int8_t,MaxDim> x{};
    I at=0;
};
struct Tail {
    std::array<Events,H> prev{};
    std::array<Events,H> pending{};
    unsigned begin=0,end=0;
    void append(const Events &e,I publish){
        pending[end%H]=e;
        pending[end%H].at=publish;
        ++end;
        if(end-begin>H) throw std::runtime_error("input pipeline exceeded its timing budget");
    }
    void visible(I now) {
        while(begin<end && pending[begin%H].at<now){
            std::move(prev.begin()+1,prev.end(),prev.begin());
            prev.back()=pending[begin++%H];
        }
    }
};
void extract(const Record &r,const Source &src,const std::vector<Ctx>& context,
        const std::vector<I>& ids,const std::vector<int8_t>& logged,const Shape &z,
        I delay,const std::string &name){
    Bank bank(z,src);
    std::vector<Tail> cache(z.slots);
    std::ofstream out(name,std::ios::binary);
    out.exceptions(std::ios::failbit|std::ios::badbit);
    unsigned f=z.bins+6, j=0;
    for(I i=0;i<r.commits.size();++i){
        auto &q=r.commits[i];
        auto &m=src.meta[i];
        Events e;
        auto &entry=bank.lookup(i,q.at,e.x.data());
        auto slot=z.index(m.pc);
        auto &tail=cache[slot];
        if(!entry.n) tail={};
        const auto &c=context[i];
        e.x[z.bins+3]=127*c[15];
        e.x[z.bins+4]=127*c[16];
        e.x[z.bins+5]=(127*c[11]+6)/12;
        tail.visible(q.at);
        if(j<ids.size() && ids[j]==i) {
            out.write(reinterpret_cast<const char*>(e.x.data()),f);
            for(auto &v:tail.prev) out.write(reinterpret_cast<const char*>(v.x.data()),f);
            ++j;
        }
        tail.append(e,q.at+delay);
        entry.add(z,{m.line,q.at,q.slot,logged[i],false});
    }
    assert(j==ids.size());
}
}
int main(int argc,char **argv) {
    using namespace stream_inputs;
    if(argc!=5) throw std::runtime_error("window slots horizon logged");
    std::string w=argv[1];
    Record r;
    r.dir="raw/feedback/"+w+"/";
    r.old="raw/address/"+w+"/";
    r.commits=read<Row>(r.old+"rows.bin");
    Source src(r);
    auto context=read<Ctx>(r.old+"features.bin");
    auto ids=read<I>(r.dir+"sample.u32");
    auto prediction=read<int8_t>(r.dir+argv[4]);
    assert(context.size()==r.commits.size()&&prediction.size()==r.commits.size());
    Shape z{};
    z.slots=std::stoul(argv[2]);
    z.horizon=std::stoul(argv[3]);
    std::string file;
    I delay;
    while(std::cin>>file>>z.bins>>z.width>>z.stride>>z.depth>>z.decay>>delay)
        extract(r,src,context,ids,prediction,z,delay,file);
}
