#include "stream_a.hh"
#include <iostream>

int main(int argc,char **argv) {
    if(argc!=2) return 1;
    StreamA a;
    a.load(argv[1]);
    unsigned at,slot,ready,n;
    int reset,enabled,gap,late,interval;
    while(std::cin>>at>>slot>>ready>>reset>>enabled>>gap>>late>>interval>>n) {
        std::vector<int8_t> x(n);
        for(auto &v:x) {
            int raw;
            if(!(std::cin>>raw)) return 1;
            v=int8_t(raw);
        }
        a.set_context(gap,late,interval);
        auto q=a.query(x.data(),slot,reset,at,enabled);
        a.publish_at(ready);
        std::cout<<q.first<<" "<<q.second<<" "<<a.updates<<" "<<a.drops<<" "
                 <<a.reads<<" "<<a.peak<<"\n";
    }
    return !std::cin.eof();
}
