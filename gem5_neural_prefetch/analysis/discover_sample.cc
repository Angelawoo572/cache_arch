#include "discover_features.hh"
#include <random>
using namespace discover;
struct Sample {
    std::vector<Frame> frames;
    U seen=0,positive=0,ties=0;
    std::mt19937 rng;
    Sample(I seed):rng(seed){}
    void collect(const Engine &m,const Load &x,I at,U period,unsigned cap){
        int n;
        auto mask=m.valid(x,at,16,n);
        if(!n)return;
        ++seen;
        positive+=mask!=0;
        ties+=__builtin_popcount(mask)>1;
        unsigned idx=seen<=cap ? seen-1:std::uniform_int_distribution<I>(0,I(seen)-1)(rng);
        if(idx>=cap)return;
        Frame f{};
        f.tick=x.commit;
        f.q=encode(x,false,period);
        f.mask=mask;
        f.exact=closest(m,x,mask);
        f.count=n;
        f.gap=x.gap();
        for(int i=0;i<n;++i)f.keys[i]=m.slot(i).key;
        if(idx==frames.size())frames.push_back(f);
        else frames[idx]=f;
    }
    void save(std::string where) {
        std::ofstream out(where,std::ios::binary);
        out.write((const char*)frames.data(),frames.size()*sizeof(Frame));
        if(!out)throw std::runtime_error("cannot write frame");
    }
};
int main(int argc,char **argv){
    if(argc!=6)throw std::runtime_error("window period enable cut seed");
    std::string w=argv[1];
    U period=std::stoull(argv[2]),base=std::stoull(argv[3])/period/16*16;
    U cut=std::stoull(argv[4]);
    auto x=read<Load>("raw/m11/"+w+"/load.bin");
    Sample train(std::stoul(argv[5])),later(std::stoul(argv[5])+1);
    Engine m;
    for(I i=0;i<x.size();++i){
        auto &e=x[i];
        I at=I(ceilDiv(e.commit,period)-base);
        auto &part=e.commit<cut?train:later;
        part.collect(m,e,at,period,8192);
        m.push(e,i,at,0,2,encode(e,true,period));
    }
    if(cut)train.save("raw/plan/"+w+"/discovery_train.bin");
    later.save("raw/plan/"+w+"/discovery_eval.bin");
    std::cout<<w<<','<<train.seen<<','<<train.positive<<','<<train.ties<<','<<later.seen<<','<<later.positive<<','<<later.ties<<'\n';
}
