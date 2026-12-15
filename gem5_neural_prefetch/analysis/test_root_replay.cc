#define ROOT_REPLAY_TEST
#include "root_replay.cc"

int main() {
    using namespace relation;
    Record r;
    r.cfg.decision=6;r.cfg.interval=4;r.cfg.outputs=4;r.cfg.queue=8;
    r.bus.last=200;
    r.bus.capacity.assign(13,2);
    r.bus.capacity[0]=0;
    r.gaps={{100,1,0,0,0,0,{}},{100,1,0,0,0,0,{}}};
    Trace t;
    // Trigger 3, lookup 11, root sent 16 and response 36. The child
    // cannot launch before 36 and its first feasible handoff is 48.
    t.q={{3,0,4096,8192,20,0},{5,1,4104,8256,20,0}};
    t.labels={{0,48},{2,100}};
    Spec config{8,1,1,0,8,0};
    Calendar c(r.bus,r.cfg);
    relation::Result s(2);
    Planner b(r,t,config,s,c);
    b.before(36);
    assert(s.roots==1 && s.reuses==1 && s.children==0 && s.depth==2 && !s.matches);
    b.before(37);
    assert(s.children==1 && s.matches==1 && s.childBlocked==1 && s.via[0]==1);
    // An absent root still uses the bus. The validity flag only matters at response.
    Trace empty;
    empty.q={{3,0,4096,0,20,1}};
    empty.labels={{0,100}};
    Calendar cal(r.bus,r.cfg);
    relation::Result invalid(2);
    Planner no(r,empty,config,invalid,cal);
    no.before(35);
    assert(!invalid.invalid && invalid.roots==1);
    no.before(100);
    assert(invalid.invalid==1 && !invalid.children && !invalid.matches);
    // No gate admission implies no new work.
    config.gate=1;
    Calendar d(r.bus,r.cfg);
    relation::Result gated(2);
    Planner g(r,t,config,gated,d);
    g.before(100);
    assert(gated.triggers==2 && !gated.allowed && !gated.roots);
    // The score join distinguishes overlap, loss and net.
    relation::Result ref(2);
    ref.hit[1]=1;
    s.measure(r,ref);
    assert(s.add==1 && s.lost==1 && s.newNames==1 && s.ticks==0);
    std::cout<<"Root and child timing, coalescing, gate, validity and paired credit passed\n";
}
