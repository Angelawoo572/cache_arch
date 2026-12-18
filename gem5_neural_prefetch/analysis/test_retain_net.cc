// Input is one uint8[T][14] snapshot at a time. Zero tail denotes padding.
// Output is a stream of signed 32-bit per-hop logits in units of 1/1024.
#include "retain_models.hh"
#include <iostream>

int main(int argc,char **argv){
    if(argc!=4)return 2;
    std::ifstream model(argv[1]),data(argv[2],std::ios::binary);
    retain::Scorer net;
    net.load(model);
    const unsigned t=std::stoul(argv[3]);
    if(!t || t>pathmem::Max || !data)return 3;
    std::cerr<<net.macs(t)<<" "<<net.latency(t)<<" "<<net.rounds(t)<<" "<<net.cut<<"\n";
    pathmem::Snapshot snap{};
    const unsigned bytes=t*sizeof(successor::Input);
    while(data.read(reinterpret_cast<char*>(snap.features.data()),bytes)){
        snap.n=0;
        for(unsigned i=0;i<t;++i){
            auto &f=snap.features[i];
            if(std::any_of(f.begin(),f.end(),[](int v){return v!=0;})){
                if(i!=snap.n)return 4;
                ++snap.n;
            }
        }
        auto s=net.scores(snap);
        static_assert(sizeof(s[0])==4);
        std::cout.write(reinterpret_cast<const char*>(s.data()),t*4);
    }
    return data.eof() && data.gcount()==0 && std::cout ? 0:5;
}
