#include "brain_c.hh"
#include <cassert>
#include <iostream>

using namespace brain_c;

int main(int argc, char **argv) {
    assert(argc==2);
    C state;
    state.load(argv[1]);
    const U p=0x2109, q=0x3113;
    assert(slot(p)!=slot(q));
    Edge e{p,8,3,2,4};
    auto initial=state.observe(10,p,0x800,4,17,8,true,{});
    assert(initial[0]==0 && initial[1]==32 && initial[6]==0);
    auto unready=state.observe(13,q,0x1100,8,1,4,false,e);
    assert(unready[0]==32 && unready[26]==0);
    auto mature=state.observe(14,q,0x1108,8,1,4,false,e);
    assert(mature[26]==4 && mature[29]==4 && mature[23]==4 && mature[12]==0);
    auto prior=state.observe(17,p,0x840,4,27,2,false,{});
    assert(prior[1]==32 && prior[2]==32 && prior[6]==4 && prior[9]==4);
    for(auto sample:{initial,unready,mature,prior}){
        auto a=state.score(sample);
        auto b=state.score(sample);
        assert(a.scoreA==b.scoreA && a.scoreB==b.scoreB && a.scoreJoint==b.scoreJoint);
        assert(a.b==bool(sample[0] && a.scoreB>=state.cutB));
        assert(a.a==(a.scoreA>=state.cutA && (!a.b || a.scoreJoint>=state.cutJoint)));
        assert(a.timing<3);
    }
    C burst;
    for(unsigned i=0;i<=Writes;++i)burst.observe(100,p,0,8,0,0,false,{});
    assert(burst.drops==1);
    C direct;
    assert(slot(p)==slot(p+(1u<<18)));
    direct.observe(20,p,64,8,1,1,false,{});
    direct.observe(24,p+(1u<<18),128,8,2,0,false,{});
    auto miss=direct.observe(28,p,192,8,3,0,false,{});
    assert(miss[6]==0 && miss[12]==0);
    std::cout<<"publication, rescue, FIFO, tags and integer heads passed\n";
}
