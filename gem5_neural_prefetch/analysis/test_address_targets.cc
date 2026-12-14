// Two-fragment demand, reversed line order, slot boundary and shared ownership.
#define ADDRESS_TARGETS_TEST
#include "address_targets.cc"

int main() {
    using namespace address;
    std::vector<Header> anchors={{112,0,1,1,Commit}, {113,0,1,1,Fill},
                                 {119,1,2,1,Commit}, {123,0,2,1,Producer},
                                 {130,2,3,1,Commit}, {138,3,4,1,Commit}};
    std::vector<Load> loads(6);
    loads[0].va=101*64+1;
    loads[0].commit=112;
    loads[2].va=202*64+2;
    loads[2].commit=130;
    loads[3].commit=138;
    loads[4].flags=1;
    loads[4].va=98*64+63;
    loads[5].flags=1;
    loads[5].va=205*64;
    Dataset d;
    d.gaps={{8,3,true,false},{2,1,false,true}};
    d.events={{12,2,Commit},{13,3,Fill},{19,3,Commit},
              {23,4,Producer},{30,5,Commit},{38,5,Commit}};
    // Observed deadline for the first edge equals the handoff. Fragment 1
    // of the split load is independently available at fill lane 2.
    d.edges={{0,227,100,0},{1,230,99,255},{1,238,104,2},{0,246,117,0},{2,250,120,255}};
    Labels y(2);
    y.collect(d,anchors,loads,{7,7,3,7,7,7},{0,100,1,101,102,104,109,3,118,4,128,5,129},4);
    assert(y.rows.size()==3 && y.edges.size()==3);
    assert(y.rows[0].at==12 && y.rows[0].end==2 && y.rows[0].slot==100);
    assert(y.rows[1].event==4 && y.rows[1].end==3);
    assert(y.rows[2].event==5 && y.rows[2].end==3);
    assert(y.edges[0].delta==-3 && y.edges[0].flags==(Observed|Preset));
    assert(y.edges[1].delta==-2 && y.edges[1].flags==Fixed128);
    assert(y.edges[2].delta==3 && y.edges[2].flags==0);
    assert(y.obs.fixed[0]==3 && y.gaps[0].pf_obs==2);
    assert(y.sim.fixed[0]==3 && y.gaps[0].pf_fixed==3);
    assert(y.gaps[0].ticks==8 && y.gaps[0].d32 && !y.gaps[0].onset);
    assert(y.obs.fixedBy[Commit]==1 && y.sim.fixedBy[Commit]==0);
    assert(y.obs.positive==1 && y.sim.positive==1);
    std::cout<<"Address target checks passed\n";
}
