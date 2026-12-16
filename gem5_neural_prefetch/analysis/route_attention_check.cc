// Stream blocks of current row, then chronological history. The output
// contains eight signed 32-bit logits per input block on the x86 host.
#include "route_attention.hh"
#include <iostream>

int main(int argc,char **argv){
    if(argc!=2)return 1;
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    using route_attention::Head;
    Head model;
    model.load(argv[1]);
    std::array<int8_t,(1+Head::MaxSteps)*Head::Inputs> block{};
    const auto bytes=(1+model.steps)*Head::Inputs;
    static_assert(sizeof(int)==sizeof(int32_t));
    while(std::cin.read(reinterpret_cast<char*>(block.data()),bytes)){
        auto y=model.score(block.data(),block.data()+Head::Inputs);
        std::cout.write(reinterpret_cast<const char*>(y.data()),sizeof(int32_t)*y.size());
    }
    return std::cin.eof() && std::cin.gcount()==0 && std::cout.flush() ? 0 : 2;
}
