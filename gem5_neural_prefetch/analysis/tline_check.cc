// Each invocation starts a new trajectory. Records are packed as
// 16 feature bytes, four 8-byte option rows, then two predecessor lags.
#include "tline_net.hh"
#include <fstream>
#include <iostream>

int main(int argc,char **argv){
    if(argc!=2)return 1;
    std::ifstream f(argv[1]);
    tline::Net net;
    net.load(f);
    std::cerr<<net.macs()<<" "<<net.cycles()<<"\n";
    tline::Features x{};
    tline::Options c{};
    tline::Edges e{};
    static_assert(sizeof(x)+sizeof(c)+sizeof(e)==50 && sizeof(int)==4);
    while(std::cin.peek()!=std::char_traits<char>::eof()){
        std::cin.read(reinterpret_cast<char*>(&x),sizeof(x));
        std::cin.read(reinterpret_cast<char*>(&c),sizeof(c));
        std::cin.read(reinterpret_cast<char*>(&e),sizeof(e));
        if(!std::cin)return 2;
        auto scores=net.step(x,c,e);
        std::cout.write(reinterpret_cast<const char*>(scores.data()),sizeof(scores));
    }
    return std::cout ? 0 : 3;
}
