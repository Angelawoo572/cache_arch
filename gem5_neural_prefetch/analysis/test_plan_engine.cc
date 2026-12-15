#include "plan_engine.hh"
using namespace plan;

int main() {
    // A matching translation is too late unless the handoff fits service.
    std::vector<Load> trace{{7, 0x1800, 0, 0, 8, 150, 170, 40, 0, 1},
                            {9, 0x1808, 0, 0, 8, 180, 210, 20, 0, 1}};
    Audit audit(trace,{1,1},1,0,1024);
    auto first=audit.check(0x1818,7,109);
    assert(first.id==0 && first.due==110);
    assert(audit.check(0x1808,9,109).id==missing);
    assert(audit.check(0x1808,9,150).id==missing);
    assert(audit.check(0x1808,9,151).id==2);
    assert(audit.check(0x1808,7,151).id==missing);
    assert(audit.check(0,7,109).id==missing);
    assert(!audit.risk(7,150) && audit.risk(7,149));
    Buffer roots(1);
    *roots.find(9,0)={9,33,1};
    assert(roots.find(9,10)->ready==33);
    assert(roots.find(10,32)==nullptr && roots.find(10,33));
    Busy busy;
    busy.set(2);busy.set(3);busy.set(5);
    Unit cpu(busy,1);
    assert(cpu.reserve(0,1,3,4,78)==8);
    assert(cpu.reserve(2,2,2,3,58)==missing);
    assert(cpu.reserve(7,7,2,3,58)==10);
    assert(cpu.wait==3 && cpu.work==5 && cpu.drop==1 && cpu.mac==136);
    Opportunity offer{};
    offer.va=0x1900;offer.stride=-8;
    assert(offer.word(4)==0x18c0);
    Config cfg{};
    cfg.queue=2;cfg.outputs=1;cfg.interval=4;
    Dataset d;d.capacity={1,2,1,1};
    Calendar cal(d,cfg);
    assert(cal.admit(0,14,50,1)&&cal.slots[0]==14);
    assert(!cal.admit(2,15,50,1));
    assert(cal.admit(4,15,50,1)&&cal.slots[0]==16);
    Live live;
    X x=remote(offer,4,false);
    live.add(8,64,9);
    live.observe(x,cal,8,8,64);
    assert(x[1]==127 && x[19]==127 && x[20]==127 && x[21]==127);
    live.observe(x,cal,16,8,64);
    assert(x[19]==0 && x[20]==0 && x[21]==0);
    Context context;
    auto &recent=context.get(7);
    recent.add(trace[0],170,40);
    recent.context(x,200);
    assert(x[9]==logfeat(40)&&x[11]==logfeat(30));
    return 0;
}
