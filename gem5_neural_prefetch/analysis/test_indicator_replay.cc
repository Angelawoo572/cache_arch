// Directed checks of the M12 admission boundary and demand accounting.
#define M12_REPLAY_TEST
#include "indicator_replay.cc"
using namespace m12;

static Config cfg() {
    return {"gate","scores.u8",100,16,128,1,4,1};
}

static void charge_false_starts() {
    Dataset d;
    d.gaps={{700,1,true,true}};
    d.last=200;
    for (auto &g:d.gaps) d.total.record(g);
    d.events={{100,0,Commit},{101,1,Commit},{107,2,Commit}};
    d.edges={{0,300,250},{0,300,250}};
    const auto z=cfg();
    // The first event is useless. The second collides with its II. The
    // third collides with the unserved output of the first event.
    auto a=run(d,z,{100,100,100});
    assert(a.free.n==1 && a.packed.n==0 && a.accepted[0]==1);
    assert(a.blockedII==1 && a.blockedQueue==1 && a.useful==0);
    auto b=run(d,z,{99,100,100});
    assert(b.packed.n==1 && b.packed.ticks==700 && b.packed.onsetTicks==700);
    assert(b.packed.onset==1 && b.accepted[0]==1 && b.useful==1);
    auto disabled=cfg();
    disabled.cutoff=256;
    auto c=run(d,disabled,{255,255,255});
    assert(c.selected[0]==0 && !c.free.n && !c.packed.n);
}

static void service_and_fast() {
    Dataset d;
    d.gaps={{700,1,false,false}};
    d.last=400;
    for (auto &g:d.gaps) d.total.record(g);
    d.events={{100,1,Commit}};
    // Earliest handoff at cycle 123. Fixed service needs 128 cycles.
    d.edges={{0,251,122}};
    Config z=cfg();
    auto fixed=run(d,z,{100});
    assert(fixed.packed.n==1);
    z.service=-1;
    auto observed=run(d,z,{100});
    assert(!observed.free.n && !observed.packed.n);
    assert(observed.accepted[0]==fixed.accepted[0] && observed.peak==fixed.peak);
    z.service=128;
    d.capacity.assign(9,2);
    d.capacity[7]=0; // Fast occupies the whole epoch covering cycle 123.
    auto late=run(d,z,{100});
    assert(late.free.n==1 && late.packed.n==0 && late.accepted[0]==1);
}

static void fragments_and_duplicates() {
    Dataset d;
    d.last=400;
    d.gaps={{100,3,true,false}};
    for (auto &g:d.gaps) d.total.record(g);
    d.events={{100,1,Commit},{140,2,Producer},{180,3,Fill}};
    d.edges={{0,400,300},{0,400,300},{1,400,300}};
    auto a=run(d,cfg(),{100,100,0});
    assert(!a.free.n && !a.packed.n && a.useful==1);
    auto b=run(d,cfg(),{100,100,100});
    assert(b.free.n==1 && b.packed.n==1 && b.useful==2 && b.productive==2);
    assert(b.byTap[Commit]==1 && b.byTap[Producer]==0 && b.byTap[Fill]==1);
}

static void deadline_and_costs() {
    Dataset d;
    d.last=500;
    d.gaps={{90,1,false,false},{300,1,true,true}};
    for (auto &g:d.gaps) d.total.record(g);
    d.events={{100,2,Fill}};
    d.edges={{0,270,200},{2,300,134}};
    auto z=cfg();
    z.service=-1;
    auto one=run(d,z,{255});
    assert(one.free.n==2 && one.packed.n==1 && one.packed.ticks==300);
    z.outputs=2;
    auto full=run(d,z,{255});
    assert(full.blockedQueue==1 && full.packed.n==0 && full.free.n==2);
    z.queue=2;
    // A legal field at position 1 cannot use the free position 0.
    d.edges[1].preset=1;
    auto two=run(d,z,{255});
    assert(two.preset.n==0);
    d.edges[1].preset=0;
    assert(run(d,z,{255}).preset.n==1);
    assert(two.peak==2 && two.packed.n==2 && two.packed.ticks==390);
    z.decision++;
    auto slower=run(d,z,{255});
    assert(slower.packed.n==1 && slower.packed.ticks==90);
}

static void join_dense_sparse() {
    std::vector<Load> l(3);
    for (auto &x:l) { x.pc=1; x.commit=800; }
    l[1].flags=17;
    l[1].issue=702;
    l[1].service=6;
    l[1].stall=20;
    std::vector<Header> anchors={{101,0,1,0,Fill},{101,0,1,1,Producer},{101,0,1,1,Commit}};
    Header h{101,0,1,2,Commit};
    Match matches[]={{1,0,2,0,Direct,0},{1,0,0,64,Direct,0}};
    std::vector<Byte> graph(sizeof h+sizeof matches);
    std::memcpy(graph.data(),&h,sizeof h);
    std::memcpy(graph.data()+sizeof h,matches,sizeof matches);
    Dataset d;
    d.encode(l,{1,1,1},anchors,graph,{{3,1}},2,64);
    assert(d.capacity[0]==0 && d.capacity[1]==1);
    assert(d.events[0].at==19 && d.events[1].end==0 && d.events[2].end==1);
    assert(d.edges.size()==1 && d.edges[0].observedDeadline==316);
    assert(d.total.n==1 && d.total.onset==1 && d.total.onsetTicks==20);
    Dataset ordered;
    h.tap=Producer;
    matches[0]={1,0,0,0,Fixed,1};
    matches[1]={1,0,0,0,Scalar,0};
    std::memcpy(graph.data(),&h,sizeof h);
    std::memcpy(graph.data()+sizeof h,matches,sizeof matches);
    ordered.encode(l,{1,1,1},anchors,graph,{},2,64);
    assert(ordered.edges.size()==1 && ordered.edges[0].preset==1);
    std::vector<Byte> masks;
    auto z=cfg();
    run(ordered,z,{0,255,0},{},&masks);
    assert(masks.size()==1 && masks[0]==1);
    z.outputs=2;z.queue=2;
    run(ordered,z,{0,255,0},{},&masks);
    assert(masks[0]==3);
}

static void adaptive_slots() {
    Dataset d;
    d.last=500;
    d.gaps={{30,1,false,false},{40,1,false,false}};
    for (auto &g:d.gaps) d.total.record(g);
    d.events={{100,0,Commit},{102,2,Commit},{103,2,Fill},{150,2,Producer}};
    d.edges={{0,300,300},{2,300,300}};
    auto z=cfg();
    z.outputs=4; z.interval=2; z.queue=4;
    auto all=run(d,z,{100,100,100,100});
    auto same=run(d,z,{100,100,100,100},{4,4,4,4});
    assert(all.reserved==8 && all.reserved==same.reserved && all.packed.n==0);
    auto mixed=run(d,z,{100,100,100,100},{0,2,1,7});
    assert(mixed.reserved==7 && mixed.clipped==2 && mixed.packed.n==2);
    assert(mixed.blockedII==1 && mixed.peak==4 && mixed.accepted[Commit]==2);
    auto narrow=run(d,z,{100,100,0,0},{1,1,0,0});
    assert(narrow.packed.n==1 && narrow.clipped==0 && narrow.reserved==2);
}

int main() {
    charge_false_starts();
    service_and_fast();
    fragments_and_duplicates();
    deadline_and_costs();
    join_dense_sparse();
    adaptive_slots();
    std::cout<<"M12 replay checks passed\n";
}
