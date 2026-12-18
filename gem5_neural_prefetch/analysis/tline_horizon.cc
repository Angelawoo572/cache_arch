// Replay scorer history only. Address-table features come from the recorded
// stream. No labels, deadlines, or threshold decisions enter the network.
#include "tline_net.hh"
#include <fstream>
#include <iostream>

namespace {
struct Event {
    tline::Features x;
    tline::Options c;
    tline::Edges e;
};
using Scores = std::array<int,4>;
static_assert(sizeof(Event)==50 && sizeof(Scores)==16);
}

int main(int argc,char **argv) {
    if(argc!=2)return 1;
    std::ifstream file(argv[1]);
    tline::Net full;
    full.load(file);
    std::cerr<<full.macs()<<' '<<full.cycles()<<'\n';
    tline::Net shortRun=full;
    constexpr unsigned windows[]={1,4,16,64};
    std::array<Event,64> recent{};
    std::ios_base::sync_with_stdio(false);
    std::cin.tie(nullptr);
    for(size_t end=1;std::cin.peek()!=std::char_traits<char>::eof();++end) {
        auto &event=recent[(end-1)%recent.size()];
        if(!std::cin.read(reinterpret_cast<char*>(&event),sizeof(event)))return 2;
        auto emit=[](const Scores &x){
            std::cout.write(reinterpret_cast<const char*>(x.data()),sizeof(x));
        };
        emit(full.step(event.x,event.c,event.e));
        for(unsigned w:windows) {
            shortRun.reset();
            Scores last{};
            for(size_t i=end>w ? end-w : 0;i<end;++i) {
                const auto &p=recent[i%recent.size()];
                last=shortRun.step(p.x,p.c,p.e);
            }
            emit(last);
        }
    }
    return std::cout ? 0 : 3;
}
