// Matched early selection and held-out comparisons, charging the frozen
// indicator first on the original 32 MAC lanes for every query.
#include "distance_state.hh"
#include "stream_a.hh"

namespace trigger_a {
using namespace dist;
using Feature=std::array<int16_t,42>;
struct Candidate {
    const Record &r;
    const std::vector<Feature> &features;
    Bank bank;
    StreamA model;
    int cut;
    bool rule;
    Recent recent;
    Entry *slot=nullptr;
    Candidate(const Record &data,const std::vector<Feature> &f,const Source &src,
         Shape z,const std::string &path,int threshold):
            r(data),features(f),bank(z,src),cut(threshold),rule(path=="-") {
        if(!rule) model.load(path);
    }
    int pick(I i,bool available){
        auto at=r.commits[i].at;
        auto &z=bank.z;
        auto &m=bank.src.meta[i];
        int8_t x[MaxInputs];
        slot=&bank.lookup(i,at,x);
        int winner;
        if(rule) {
            winner=int(std::max_element(x,x+z.bins)-x);
            if(!x[winner]) return 0;
        } else {
            auto &f=features[i];
            model.set_context(f[15],f[16],f[11]);
            auto p=model.query(x,z.index(m.pc),!slot->n,at,available);
            if(p.second<cut) return 0;
            winner=p.first;
        }
        return available ? recent.choose(z,m.line,winner) : 0;
    }
    void resolve(I i,int delta,I ready,I handoff){
        if(!rule) model.publish_at(ready);
        auto line=bank.src.meta[i].line;
        bool sent=handoff!=UINT32_MAX;
        if(sent) recent.push(line+delta);
        slot->add(bank.z,{line,r.commits[i].at,sent?handoff:ready,int8_t(sent?delta:0),false});
    }
};
}
int main(int argc,char **argv) {
    using namespace trigger_a;
    auto r=load(argc,argv);
    const auto features=read<Feature>(r.old+"features.bin");
    assert(r.commits.size()==features.size());
    const Source src(r);
    Ledger ledger(r);
    std::string key,path;
    Shape z{};
    Timing t;
    int cut,hold;
    std::cout<<"key,service,updates,update_drops,peak_writes,"<<Stats::fields()<<"\n";
    while(std::cin>>key>>path>>z.bins>>z.width>>z.stride>>z.depth>>z.decay>>z.slots>>z.horizon
               >>cut>>t.delay>>t.work>>t.shared>>hold) {
        Candidate policy(r,features,src,z,path,cut);
        auto stats=simulate(r,ledger,policy,t,0,hold);
        std::cout<<key<<",-1,"<<policy.model.updates<<","<<policy.model.drops<<","<<policy.model.peak<<",";
        stats.print(std::cout);
    }
    if(!std::cin.eof()) throw std::runtime_error("unknown trial");
}
