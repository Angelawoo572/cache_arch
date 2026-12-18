// Independent windows for one trained self-attention network. Historical
// candidates are unused by its key/value update. Only score the last event.
#include "tline_net.hh"
#include <fstream>
#include <iostream>

int main(int argc,char **argv) {
    if(argc!=2)return 1;
    std::ifstream file(argv[1]);
    tline::Net net;
    net.load(file);
    std::cerr<<net.macs()<<' '<<net.cycles()<<'\n';
    std::ios_base::sync_with_stdio(false);
    std::cin.tie(nullptr);
    const unsigned t=net.history();
    std::array<tline::Features,16> x;
    tline::Options c;
    static_assert(sizeof(x)==256 && sizeof(c)==32 && sizeof(int)==4);
    for(int n;(n=std::cin.get())!=EOF;) {
        if(n<1 || unsigned(n)>t)return 2;
        std::cin.read(reinterpret_cast<char*>(x.data()),t*sizeof(x[0]));
        std::cin.read(reinterpret_cast<char*>(&c),sizeof(c));
        if(!std::cin)return 3;
        net.reset();
        for(unsigned i=t-n;i<t-1;++i)net.step(x[i],{},{});
        auto scores=net.step(x[t-1],c,{});
        std::cout.write(reinterpret_cast<const char*>(scores.data()),sizeof(scores));
    }
    return std::cout ? 0 : 4;
}
