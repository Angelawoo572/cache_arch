// History construction uses only producer offers that were visible before a
// local query. An offer is a candidate, never an oracle for a future fill.
#include "trigger_common.hh"
#include "route_head.hh"

namespace {
using namespace study;
constexpr unsigned N = 4, D = 8;
struct Token {
    U pc;
    std::array<int8_t,D> x;
    I seen, publish;
};
struct Entry {
    U pc;
    std::array<Token,N> history;
};
struct Sample {
    std::array<int8_t,N*D> x{};
    std::array<Byte,N> valid{};
};
static_assert(sizeof(Sample)==36);
using Clock = std::array<I,3>;
}

int main(int argc,char **argv){
    if(argc!=6)throw std::runtime_error("path samples history delay horizon");
    std::string root=argv[1];
    auto queries=read<I>(argv[2]);
    auto times=read<Clock>(root+".clock");
    std::ifstream in(root+".choices",std::ios::binary);
    std::ofstream out(argv[3],std::ios::binary);
    const I delay=std::stoul(argv[4]),horizon=std::stoul(argv[5]);
    std::array<Entry,brain_c::Slots> rows{};
    std::array<Token,brain_c::Writes> pending{};
    I head=0, size=0, free=0, prior=0;
    size_t i=0,offers=0,drops=0;
    route::Candidate q{};
    while(in.read(reinterpret_cast<char*>(&q),sizeof(q))){
        const I now=times.at(q.ordinal)[0];
        assert(now>=prior && q.consumer);
        prior=now;
        while(size && pending[head].publish<now){
            const auto &v=pending[head];
            auto &entry=rows[brain_c::slot(v.pc)];
            if(entry.pc!=v.pc){entry={};entry.pc=v.pc;}
            auto &a=entry.history;
            for(unsigned j=1;j<N;j++)a[j-1]=a[j];
            a.back()=v;
            head=(head+1)%pending.size();
            --size;
        }
        if(q.lane){
            ++offers;
            if(size==pending.size()){++drops;continue;}
            const I start=std::max(free,now);
            free=start+1;
            auto &v=pending[(head+size)%pending.size()];
            v={q.consumer,{},now,start+delay};
            std::copy_n(q.x.begin(),D-1,v.x.begin());
            ++size;
        }else if(i<queries.size() && queries[i]==q.ordinal){
            ++i;
            const auto &entry=rows[brain_c::slot(q.consumer)];
            Sample sample{};
            if(entry.pc==q.consumer){
                for(unsigned j=0;j<N;j++){
                    auto &v=entry.history[j];
                    if(!v.pc || now-v.seen>horizon)continue;
                    assert(v.pc==q.consumer && v.publish<now);
                    sample.valid[j]=1;
                    auto dst=sample.x.begin()+j*D;
                    std::copy_n(v.x.begin(),D-1,dst);
                    dst[D-1]=int8_t(brain_c::lg(now-v.seen));
                }
            }
            out.write(reinterpret_cast<const char*>(&sample),sizeof(sample));
        }
    }
    if(i!=queries.size() || in.bad() || !out)
        throw std::runtime_error("sampling mismatch "+root);
    std::cout<<offers<<" "<<drops<<" "<<i<<"\n";
}
