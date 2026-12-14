#define NEURAL_ISSUER_TEST
#include "neural_issuer.cc"

int main() {
    std::vector<Header> h = {{9,0,0,0,Fill}, {9,0,0,1,Producer}, {10,0,0,1,Commit},
                             {11,1,1,1,Commit}, {21,0,2,1,Fill}, {31,2,2,1,Commit}};
    // Two eligible events round up to cycle one. The first has a zero score.
    // It consumes the query opportunity, while the earlier untyped fill does not.
    Port one(h,10,1), two(h,10,2);
    assert(one.eligible == 5 && one.queries == 4 && two.queries == 2);
    std::vector<Score> scores = {{255,255},{0,2},{255,3},{2,0},{3,3},{4,4}};
    assert(one.filter(scores,1,0) == Bytes({0,0,0,1,1,1}));
    assert(one.filter(scores,0,1) == Bytes({0,1,0,0,1,1}));
    assert(two.filter(scores,3,3) == Bytes({0,0,0,0,1,0}));
    assert(one.filter(scores,3,4) == Bytes({0,0,0,0,0,1}));
    Dataset d;
    d.gaps={{12,1,false,false}, {7,1,false,false}, {50,3,false,false}};
    Pair packed(d, {1,2,3}, {0,3,1}, 1), preset(d, {1,2,3}, {0,3,1}, 2);
    assert(packed.gainedTicks == 12 && packed.lostTicks == 7 && packed.commonTicks == 50);
    assert(preset.gained == 1 && !preset.lost && preset.common == 1);
    // Gaps are recorded in commit order. Their issues can cross the cut.
    std::vector<Load> loads(3);
    for (auto &x : loads) x.flags = 1;
    loads[0].issue = 32;
    loads[1].issue = 9;
    loads[2].issue = 33;
    d.events = {{2,1,0},{8,3,1},{9,4,0}};
    d.edges = {{2,9,0},{0,32,0},{5,33,0},{4,33,0}};
    suffix(d, loads, 1, 10);
    assert(d.total.n == 2 && d.total.ticks == 62 && d.gaps[1].need == 3);
    assert(d.events[0].end == 2 && d.events[1].end == 3);
    assert(d.edges[0].id == 0 && d.edges[1].id == 3 && d.edges[2].id == 2);
    std::cout << "Neural issuer tests passed\n";
}
