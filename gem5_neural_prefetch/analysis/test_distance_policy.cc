#include "distance_policy.hh"
using namespace dist;

void check_booking() {
    Record r;
    r.cfg.decision=6;r.cfg.interval=4;r.cfg.outputs=4;r.cfg.queue=8;
    r.bus.last=100;
    r.bus.capacity={0,2,2,2,2,2,2};
    r.events={{3,16,0,0,Commit,1,{}},{7,21,1,1,Producer,1,{}}};
    r.commits={{0,16,3,1}};
    r.edges={{0,8,1,0,25,60}};
    r.pf={{2,21,60,0,{}}};
    r.gaps={{5,1,0,0,1,1,{}},{13,1,1,0,0,1,{}}};
    Ledger graph(r);
    rebook::Fixed send{{8}},skip{{0}};
    auto a=simulate(r,graph,send,Timing{});
    assert(a.gain==1 && !a.loss && a.base==1 && a.hit==2);
    auto d=simulate(r,graph,send,Timing{6});
    assert(d.issued==1 && d.shifted==1 && d.gain==1 && d.loss==1 && d.ticks==-8);
    assert(d.pfLoss==1 && d.cHits==1);
    auto q=simulate(r,graph,skip,Timing{6});
    assert(!q.issued && q.actual==1 && q.hit==1 && q.withdrawn==1);
    auto f=simulate(r,graph,send,Timing{6},1);
    assert(f.hit==2 && !f.loss);
    auto v=simulate(r,graph,send,Timing{10});
    assert(v.late==1 && !v.cHits);
    r.query={3,7,11};
    Compute port(r);
    auto t=port.reserve(3,Timing{6,3,4});
    assert(t>22 && port.wait==6);
}
void check_evidence() {
    Shape s{4,4,2,4,2,32,1024};
    s.check();
    Entry e; e.pc=8;
    e.add(s,{100,10,24,3,false});
    Update u{8,103,125,115,23,1,{}};
    e.observe(s,u);
    assert(!e.saved[0].useful && !e.mass[0]);
    ++u.due;
    e.observe(s,u);
    assert(e.saved[0].useful && e.mass[0]==1 && e.mass[1]==1 && !e.mass[2]);
    Entry f; f.pc=8;
    f.add(s,{100,10,24,3,false});
    // A rescued a line before demand. The Fast-gap bit is no longer required.
    f.observe(s,u,true,24);
    assert(f.mass[0]==1 && f.mass[1]==1 && f.saved[0].useful);
    e.observe(s,{9,103,150,134,111,1,{}});
    e.observe(s,{8,103,1500,1200,1100,1,{}});
    assert(e.mass[0]==1);
    Recent list;
    for(int v=1;v<=4;++v) {
        assert(list.choose(s,100,0)==v);
        list.push(100+v);
    }
    assert(list.choose(s,100,0)==0 && list.choose(s,100,1)==5);
    assert(!list.choose(s,100,s.bins));
    // A near miss cannot backpropagate through time.
    int8_t x[MaxInputs]{};
    f.input(s,24,{0,0},x);
    assert(!x[s.bins]);
    f.input(s,126,{0,0},x);
    assert(x[s.bins]==127);
}
int main(){
    check_booking();check_evidence();
    std::cout<<"Rebooking, deadline, sharing, confidence, overlapping bins and rescued-line checks passed\n";
}
