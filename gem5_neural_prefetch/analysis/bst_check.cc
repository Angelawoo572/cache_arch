// Compare whole integer logits over real observations, including clamped fields.
#include "../sim/np_ext/bst_path.hh"
#include <iostream>
using namespace cmpwalk;
int main(int argc,char**argv){
    std::vector<successor::Mlp> m;
    for(int j=1;j<argc;++j){
        std::ifstream f(argv[j]);
        m.emplace_back();m.back().load(f,6);
    }
    std::array<U,6> d;
    while(std::cin.read(reinterpret_cast<char*>(d.data()),sizeof(d))){
        auto x=Walker::input(unsigned(d[0]),Interval{d[1],d[2]},d[3],bool(d[4]),d[5]);
        for(auto &f:m){
            int32_t y=f.score(x);
            std::cout.write(reinterpret_cast<char*>(&y),sizeof(y));
        }
    }
}
