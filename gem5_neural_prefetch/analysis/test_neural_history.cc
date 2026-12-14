// Directed publication, serialization, eviction, truncation and field checks.
#define NEURAL_HISTORY_TEST
#include "neural_history.cc"
using namespace history;

namespace {
constexpr U PC=0x12345678;

Features query(History &hist, U tick, Tap tap, U line, I service, Byte outcome, U pc=PC) {
    Signal s{pc,line*64,pc,0,service,outcome,8,0,0};
    return hist.query({tick,0,0,0,tap},s,tick,0);
}

void visibility() {
    History h(32,2,1,2);
    auto x=query(h,100,Commit,1000,21,2);
    assert(x[8] && !x[7]); // direct bypass only
    query(h,100,Commit,995,0,4);
    query(h,100,Commit,1012,4096,8);
    assert(h.state.drops==1);
    assert(!query(h,101,Producer,0,0,0)[7]);
    assert(query(h,102,Fill,0,0,0)[7]==1);
    auto first=expand(h.lookup(PC));
    assert((first.back()==std::array<Byte,8>{1,1,1,0,0,0,4,128}));
    for(unsigned j=0;j<Depth-1;++j)
        assert((first[j]==std::array<Byte,8>{0,0,0,0,0,0,0,128}));
    assert(query(h,103,Producer,0,0,0)[7]==2);
    auto second=expand(h.lookup(PC));
    assert(second[Depth-2]==first.back());
    assert((second.back()==std::array<Byte,8>{1,0,0,1,0,0,0,123}));
    query(h,108,Commit,1001,9999,8);
    query(h,110,Fill,0,0,0);
    auto third=expand(h.lookup(PC));
    assert((third.back()==std::array<Byte,8>{1,0,0,0,1,3,12,134}));
}

void replacement() {
    History h(1,2,8,16);
    query(h,100,Commit,10,1,1);
    query(h,101,Commit,12,3,2,PC+1);
    assert(!query(h,108,Fill,0,0,0)[7]);
    assert(query(h,109,Producer,0,0,0)[7]==1);
    assert(!query(h,110,Producer,0,0,0)[7]);
    assert(h.state.collisions==1);
    auto hit=expand(h.lookup(PC+1));
    assert(!h.lookup(PC).back().flags);
    assert(!hit[Depth-2][0] && hit.back()[0] && !hit.back()[5] && hit.back()[7]==128);
}

void rollover() {
    History h(8,1,1,4);
    for(unsigned i=0;i<Depth+3;++i)
        query(h,100+4*i,Commit,i%2?1000:100,3,Byte(1u<<(i%4)));
    auto x=query(h,300,Fill,0,0,0);
    assert(x[7]==Depth && x[10]==4 && x[11]==4 && x[12]==4 && x[13]==4 && x[14]==4);
    auto y=expand(h.lookup(PC));
    for(unsigned j=0;j<Depth;++j) {
        unsigned i=j+3;
        assert(y[j][0] && y[j][1]==(i%4<2) && y[j][2]==(i%4==1));
        assert(y[j][3]==(i%4==2) && y[j][4]==(i%4==3));
        assert(y[j][5]==2 && y[j][6]==2 && y[j][7]==(i%2?255:1));
    }
}
} // namespace

int main() {
    visibility();
    replacement();
    rollover();
    std::cout<<"Ordered history tests passed\n";
}
