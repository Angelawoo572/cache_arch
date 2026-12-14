#define M12_LABEL_TEST
#include "indicator_labels.cc"

using namespace labels;

int main() {
    Profile profile{};
    profile.pages=0;
    profile.relative=64;
    profile.span=1024;
    profile.decision=16;
    profile.translation=3;
    profile.service=128;
    profile.heads=3;
    profile.paths=3;
    profile.field_limit=64;

    Rules rules(profile,10);
    Header h{11,0,1,1,Commit};
    std::vector<Load> loads(3);
    std::vector<Covered> coverage(6);
    for (auto &x:loads) x.flags=1;
    // At a partial-cycle trigger the reference launch begins on cycle 2.
    // A needs a further 23 cycles before service. The first target is
    // one tick short of the 128-cycle deadline but passes its own service.
    loads[0].issue=1529; loads[0].service=123; loads[0].stall=33;
    loads[1].issue=1530; loads[1].service=1281; loads[1].stall=24;
    loads[2].issue=1600; loads[2].service=1300; loads[2].stall=11;
    const std::vector<Match> candidates{
        {0,0,0,1,Direct,0},{0,0,0,0,Scalar,0},{1,0,0,63,Direct,0},
        {4,0,0,64,Direct,0},{2,0,0,2,Direct,0}};
    auto y=rules.label(h,candidates,loads,coverage);
    assert(y.can_name==3 && y.timely128==2 && y.timelyObs==2);
    assert(y.stall128==4 && y.stallObs==4); // round once, not per load
    assert(y.lead==151 && y.service==13 && y.leadObs==151);
    assert(coverage[0].fixed==0 && coverage[0].observed==1);
    assert(coverage[1].fixed==1 && coverage[4].fixed==1);
    assert(!coverage[1].observed && !coverage[4].observed);
    auto late=rules.label(h,{{1,0,0,4,Direct,0},{2,0,0,3,Direct,0}},loads,coverage);
    assert(late.lead==151 && late.leadObs==158);
    auto invalid=rules.label(h,{{0,0,1,65,Direct,0},{1,0,1,0,Direct,0},
                                {2,0,0,0,Armed,64}},loads,coverage);
    assert(invalid.can_name==0 && invalid.service==0 && invalid.leadObs==0);

    h.tap=Producer;
    loads[0].issue=1540;
    auto p=rules.label(h,{{0,0,0,0,Scalar,0},{2,0,1,8,Direct,0}},loads,coverage);
    assert(p.can_name==1 && p.timely128==1 && p.timelyObs==1);
    assert(coverage[0].fixed==2 && coverage[0].observed==3);

    h.tap=Fill;
    loads[0].issue=1640;
    auto f=rules.label(h,{{0,0,0,0,Untyped,0},{0,0,0,0,Typed,1},
                          {0,0,0,0,Fixed,2}},loads,coverage);
    assert(f.can_name==1 && f.timely128==1 && f.timelyObs==1);
    assert(coverage[0].fixed==6 && coverage[0].observed==7);
    h.size=0;
    auto u=rules.label(h,{{0,0,0,0,Untyped,0}},loads,coverage);
    assert(!u.can_name && !u.stall128);

    // A split load can be reachable only by using two different taps.
    labels::Totals summary;
    summary.credit({1,4},{2,0},3,1,35);
    assert(!summary.whole && !summary.wholeObs);
    summary.credit({1,4},{2,0},3,7,35);
    assert(summary.whole==1 && summary.wholeTicks==35 && !summary.wholeObs);
    summary.credit({0,0},{2,2},2,2,35);
    assert(summary.whole==2 && summary.wholeObs==1);
    std::cout<<"M12 label checks passed\n";
}
