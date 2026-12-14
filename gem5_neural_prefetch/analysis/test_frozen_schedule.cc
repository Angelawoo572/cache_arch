// Exercise the byte and slot formats without any demand graph.
#define FROZEN_SCHEDULE_TEST
#include "frozen_schedule.cc"

int main() {
    // With 2 ticks/cycle and enable tick 65, relative cycles begin at tick 64.
    std::vector<Header> h={
        {66,0,0,0,Fill}, {66,0,0,1,Producer}, {66,0,0,1,Commit},
        {69,1,0,1,Commit}, {72,1,0,1,Producer}, {78,1,0,1,Fill},
        {86,2,0,1,Commit}, {96,3,0,1,Commit}, {182,4,0,1,Commit}
    };
    Config z{};
    z.outputs=4; z.interval=4; z.queue=5;
    std::vector<Score> scores(h.size(),{1,38});
    scores[1].utility=0;
    scores[8].risk=37;
    std::ostringstream mask,slots;
    auto n=schedule(h,{{3,1}},scores,2,65,1,38,1,z,mask,slots);
    assert(n.events==9 && n.eligible==8 && n.queries==7);
    assert(n.selected==5 && n.accepted==3 && n.reserved==6);

    // Untyped fill, failed score consuming the only port, skipped commit,
    // acceptance, II rejection, four slots, queue rejection, acceptance, miss.
    Bytes flags{0,1,0,7,3,7,3,7,1};
    assert(mask.str()==std::string(reinterpret_cast<char*>(flags.data()),flags.size()));
    // The first epoch is closed. Fast leaves one handoff at relative cycle
    // 16. The last commit reserves a handoff beyond the last anchor.
    I expected[]={3,16,5,32,33,48,49,7,64};
    assert(slots.str()==std::string(reinterpret_cast<char*>(expected),sizeof expected));
    std::cout<<"Frozen schedule mask and slot checks passed\n";
}
