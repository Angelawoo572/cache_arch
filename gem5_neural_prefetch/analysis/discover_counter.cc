#include "discover_online.hh"
using namespace discover;
int main(int argc,char **argv){
    if(argc!=4)throw std::runtime_error("window period enable");
    std::string w=argv[1];
    U period=std::stoull(argv[2]),base=std::stoull(argv[3])/period/16*16;
    auto x=read<Load>("raw/m11/"+w+"/load.bin");
    Engine m;
    I prev=0;
    for(I i=0;i<x.size();++i){
        auto &e=x[i];
        I at=I(ceilDiv(e.commit,period)-base);
        assert(at>=prev);
        prev=at;
        m.publish(at,i,0);
        int n;
        unsigned mask=m.valid(e,at,16,n);
        if(mask)m.queue(e,at+4,mask,__builtin_ctz(mask));
        m.push(e,i,at,0,2,{});
    }
    std::ofstream f("raw/plan/"+w+"/edges_counter.bin",std::ios::binary);
    f.write((const char*)m.edges.data(),sizeof(Edge)*m.edges.size());
    if(!f)throw std::runtime_error("write failed");
    std::cout<<w<<" "<<x.size()<<" "<<m.edges.size()<<"\n";
}
