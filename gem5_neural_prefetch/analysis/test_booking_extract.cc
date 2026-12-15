// Verify the two masks, rejected traces and late projections across epochs.
#define BOOKING_EXTRACT_TEST
#include "booking_extract.cc"

int main() {
    using namespace booking;
    Dataset d;
    d.last=96;
    d.capacity={0,2,2,2,2,2,2};
    d.events={{1,1,Commit},{2,2,Producer},{5,5,Fill},{9,6,Producer},{10,6,Fill}};
    d.edges={
        {0,151,17,0},  // C outcomes come from rows.bin, never the P/F graph
        {1,178,48,0},  // would pass the gate but not the launch interval
        {0,160,31,1},  // slot 32 misses observed, passes 128 cycles
        {1,175,48,3},  // slot 48 passes observed, misses 128 cycles
        {2,200,63,4},  // fifth field cannot occupy a four-slot fill
        {3,177,49,0}
    };
    Config cfg{};
    cfg.decision=6;
    cfg.outputs=4;
    cfg.interval=4;
    cfg.queue=8;
    const std::vector<I> old={0,16, 2,29,32,33,48, 3,49};
    Inputs result;
    result.extract(d,cfg,{7,3,7,7,1},old,{{0,16,1,0}});
    assert(result.reserved==6 && result.commits==1 && result.producers==1 && result.fills==1);
    assert(result.selected.events.size()==4 && result.selected.events[1].slot==UINT32_MAX);
    assert(result.selected.graph.size()==4 && result.selected.graph[0].id==1);
    assert(result.accepted.events.size()==3 && result.accepted.events[0].end==0);
    assert(result.accepted.events[1].index==2 && result.accepted.events[1].end==2);
    assert(result.accepted.graph.size()==3 && result.accepted.graph[0].lane==1);
    assert(result.accepted.graph[0].deadline==31 && result.accepted.graph[1].lane==3);
    result.verify(old,{{0,3,2,1,0,0,{}},{0,2,2,2,0,0,{}}});
    std::cout<<"Frozen admissions, late lanes and both fixed P/F masks verified\n";
}
