// Run in a scratch directory. The tiny model images are local test fixtures.
#include "../np_ext/brain_path.hh"
#include <cassert>
#include <cstdio>
#include <iostream>

namespace {
using namespace m9;

void fragments(){
    constexpr Word first=0x2fc0, second=0xa000;
    brain::Demand split;
    split.flags=16|1; // physical even fragment missed in L2
    split.use(second,ChildPlan,41);
    split.use(first,LocalPlan,23);
    split.align(first+60);
    assert(split.flags==(32|1));
    assert(split.rescued==3 && split.rescuedB==2);
    std::array<unsigned,2> times{};
    auto record=[&](unsigned mask,unsigned at){
        assert(mask==1 || mask==2);
        times[mask-1]=at;
    };
    split.repay(split.rescued,record);
    assert(times[0]==23 && times[1]==41);
    times={};
    split.repay(split.rescued&~split.rescuedB,record);
    assert(times[0]==23 && !times[1]);

    brain::Demand pair;
    pair.use(second,PointerPlan,17);
    pair.use(second+64,LocalPlan,17);
    pair.align(second);
    assert(pair.rescuedB==1);
    int writes=0;
    pair.repay(pair.rescued,[&](unsigned mask,unsigned at){
        assert(mask==3 && at==17);
        ++writes;
    });
    assert(writes==1);
}

constexpr char filter[]="local_feedback_filter.txt";

void readout(){
    std::ofstream(filter)<<"A2 8 4 4 16 4 32 1024 1 2 12 3 8 0\n"
                           "1\n2 -1 1\n-1 2\n";
    bitmap::Head a;
    a.load(filter);
    assert(a.ramp && a.macs==12 && a.ii==3 && a.latency==8);
    int8_t x[11]{};
    x[8]=3;
    x[9]=-3;
    x[10]=30;
    // At service 30 the first bin wins. The score is exactly the cut.
    a.cut=8*(2*3+3+30)-7*(2*30-127);
    auto plan=a.predict(x,100,{});
    assert(plan.n==1 && plan.delta[0]==1);
    ++a.cut;
    assert(a.predict(x,100,{}).n==0);
    x[10]=127;
    plan=a.predict(x,100,{});
    assert(plan.n==2 && plan.delta[0]==29 && plan.delta[1]==25);
    dist::Recent recent;
    for(unsigned i=129;i<=132;++i)recent.push(i);
    plan=a.predict(x,100,recent);
    assert(plan.n==1 && plan.delta[0]==25);
    a.service=0;
    plan=a.predict(x,100,{});
    assert(plan.n==2 && plan.delta[0]==1 && plan.delta[1]==5);

    // Reloading A1 restores its unscaled cutoff and stable ties.
    std::ofstream(filter)<<"A1 8 4 4 16 4 32 1024 1 2 11 3 7 136\n1\n2 -1 1\n";
    a.load(filter);
    assert(!a.ramp && !a.position && !a.service);
    plan=a.predict(x,100,{});
    assert(plan.n==2 && plan.delta[0]==1 && plan.delta[1]==5);
    ++a.cut;
    assert(a.predict(x,100,{}).n==0);
    x[3]=1;
    plan=a.predict(x,100,{});
    assert(plan.n==1 && plan.delta[0]==13);
    std::remove(filter);
}
}

int main(){
    fragments();
    readout();
    std::cout<<"Local feedback and spatial readout checks passed\n";
}
