#include "route_mlp.hh"
#include <iostream>

// Read 24-byte feature vectors and return signed Q5 pairs for Python verification.
int main(int argc,char **argv) {
    if(argc!=2) throw std::runtime_error("usage: test_route_mlp <weights>");
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    Router model;
    model.load(argv[1]);
    std::array<int8_t,24> x{};
    while(std::cin.read(reinterpret_cast<char*>(x.data()),x.size())) {
        const auto y=model.score(x.data());
        int16_t scores[2]={int16_t(y.first),int16_t(y.second)};
        std::cout.write(reinterpret_cast<char*>(scores),sizeof(scores));
    }
    if(!std::cin.eof() || std::cin.gcount()) throw std::runtime_error("short verification record");
}
