// Derive delayed labels in a separate pass over the sampled offsets.
#include "typed_b.hh"
#include "trigger_common.hh"
#include <random>

namespace {
using namespace typed_b;
using study::Load;
using study::ceilDiv;
struct Frame {
    Vec query;
    Vec keys[History];
    uint8_t lag[History], trials[History], exact[History], gaps[History];
};
static_assert(sizeof(Frame)==200);

struct Item { I ix; Offer f; };
struct Pool {
    std::vector<Item> items;
    I count=0;
    void add(I i,const Offer &f,std::mt19937 &gen,I cap){
        ++count;
        I pos=count<=cap?count-1:std::uniform_int_distribution<I>(0,count-1)(gen);
        if(pos>=cap)return;
        if(pos==items.size())items.emplace_back();
        auto &item=items[pos];
        item.ix=i;item.f.n=f.n;item.f.q=f.q;
        std::copy_n(f.keys,f.n,item.f.keys);
    }
    void save(const std::vector<Load> &x,const std::string &file,U period,I limit){
        I useful=0,verified=0,ambiguous=0;
        std::ofstream out(file,std::ios::binary);
        for(auto &item:items){
            Frame f{};
            const auto &s=item.f;
            const auto &consumer=x[item.ix];
            f.query=s.q;
            bool gap=false,exact=false;
            ambiguous+=s.n>1;
            for(I j=0;j<s.n;++j){
                auto &p=s.keys[j];
                f.keys[j]=p.key;
                f.lag[j]=p.lag;
                // Re-test the same dynamic separation, exact byte address and width
                // on later instances with independently changing input values.
                for(I i=item.ix+1;i+p.lag<=item.ix+2*Ring && i+p.lag<limit;++i){
                    const auto &r=x[i];
                    const auto &c=x[i+p.lag];
                    if(c.commit-consumer.commit>period*Horizon)break;
                    if(r.pc!=p.producer||r.bytes!=p.width||!r.whole()||r.va==p.root)continue;
                    U v=field(r.value,p.width);
                    if(v==p.value)continue;
                    ++f.trials[j];
                    if(c.pc!=consumer.pc||c.bytes!=consumer.bytes||!c.whole())continue;
                    if(p.base+offset(v,p.shift)!=c.va)continue;
                    ++f.exact[j];
                    exact=true;
                    if(c.gap()){++f.gaps[j];gap=true;}
                }
            }
            verified+=exact;useful+=gap;
            out.write(reinterpret_cast<char*>(&f),sizeof(f));
        }
        if(!out)throw std::runtime_error(file);
        std::cout<<","<<count<<","<<items.size()<<","<<verified<<","<<useful<<","<<ambiguous;
    }
};
}
int main(int argc,char **argv){
    if(argc!=6)return 1;
    std::string w=argv[1],path="raw/brain/b/"+w;
    U period=std::stoull(argv[2]),cut=std::stoull(argv[3]);
    std::mt19937 gen(std::stoul(argv[4]));
    I cap=std::stoul(argv[5]);
    auto x=study::read<Load>("raw/m11/"+w+"/load.bin");
    Stream hist;
    Pool train,eval;
    I split=0;
    for(I i=0;i<x.size();++i){
        auto &l=x[i];
        if(l.commit<cut)split=i+1;
        I at=ceilDiv(l.commit,period),serv=ceilDiv(l.service,period);
        auto &c=hist.find(l.pc,i);
        I width=l.whole()?l.bytes:0;
        Offer f;
        hist.generate(c,at,i,l.va,width,serv,l.flags,History,false,f);
        hist.retire(c,at,i,l.va,width,l.value,serv);
        if(!f.n)continue;
        U end=l.commit<cut?cut:x.back().commit;
        if(end-l.commit>=Horizon*period)(l.commit<cut?train:eval).add(i,f,gen,cap);
    }
    std::cout<<w;
    train.save(x,path+"_train.bin",period,split);
    eval.save(x,path+"_eval.bin",period,x.size());
    std::cout<<"\n";
}
