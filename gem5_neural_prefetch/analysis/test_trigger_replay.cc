// Synthetic boundary cases for the M11 event graph and replay scheduler.
#define M11_TEST
#include "trigger_events.cc"
#include "trigger_score.cc"

#define CHECK(test) do { if (!(test)) throw std::runtime_error(#test); } while (false)

static void demand_order()
{
    // A split load owns both lines at tick 10. The other load at tick 10
    // cannot claim the upper line. A later non-gap blocks both lines again.
    std::vector<Load> loads(5);
    for (auto &x : loads) {
        x.va=0x1ffc; x.bytes=8; x.flags=1;
    }
    loads[0].issue=loads[1].issue=10;
    loads[1].va=0x2000;
    loads[2].issue=30;
    loads[3].issue=20; loads[3].flags=0;
    loads[4].issue=40;
    auto g=targets(loads,{3,1,2,0,1});
    CHECK(g.size()==4);
    CHECK(g[0].idx==0 && g[0].fragment==0 && g[1].idx==0 && g[1].fragment==1);
    CHECK(g[2].idx==2 && g[2].fragment==1 && g[2].after==20);
    CHECK(g[3].idx==4 && g[3].fragment==0 && g[3].after==30);
}

static void prefix_and_controls()
{
    std::vector<Load> l;
    for (U i=0;i<3;++i)
        l.push_back({1,0x2000+4*i,0x7000+4*i,16*i,4,10+i,30+i,8,0,0});
    l[2].service=l[2].commit-l[2].issue;
    Front front(2,l);
    front.retire(0);
    U ready=l[0].commit+2*m9::Detector::ObserveCycles;
    front.publish(ready);
    CHECK(front.updates.size()==1);
    front.publish(ready+1);
    CHECK(front.updates.empty());

    Front f(2,l);
    f.retire(0); f.retire(1);
    f.active.push_back({1,2,0x4000,4,3,1});
    f.ds={1};
    // An arriving value can be forwarded without retiring it. The fixed
    // stride control still has only two committed samples at this instant.
    Line simultaneous{l[2].commit,0x7000,{}};
    f.prepare(Fill,nullptr,&simultaneous);
    f.choose(Fill,nullptr,2,2);
    CHECK(f.nextLine==Never);
    f.prepare(Producer,&l[2],nullptr);
    CHECK(f.actions.size()==1 && f.actions[0].line==(0x4100>>6));
    CHECK(f.arms.size()==1 && f.arms[0].pa==0x700c);
    CHECK(f.slot(1).value==16 && !f.slot(1).steady);
    f.retire(2);
    f.prepare(Commit,&l[2],nullptr);
    f.choose(Commit,&l[2],3,2);
    CHECK(f.nextLine==(0x2040>>6));

    Line line{60,0x7000,{U(8)<<32,16}};
    f.prepare(Fill,nullptr,&line);
    f.choose(Fill,nullptr,3,2);
    CHECK(f.simple.size()==2 && f.simple[0].line==256 && f.simple[1].line==257);
    line.pa=0x8000;
    f.prepare(Fill,nullptr,&line);
    f.choose(Fill,nullptr,3,2);
    CHECK(f.simple.empty());
}

static void arrival_and_deadline()
{
    const std::vector<Line> fills{{100,0x7000,{}},{112,0x7000,{U(8)<<32}}};
    Resolver resolver(fills);
    const std::vector<Root> plans{{{1,2,0x4000,4,3,1},0x7004,2}};
    resolver.resolve(plans,100,11);
    CHECK(resolver.hits.empty());
    resolver.resolve(plans,100,12);
    CHECK(resolver.hits.size()==1 && resolver.hits[0].tick==112 && resolver.hits[0].line==257);

    Profile z{};
    z.heads=3; z.paths=7; z.span=64; z.outputs=2;
    z.decision=2; z.translation=1; z.service=10;
    Header h{100,0,1,1,Commit};
    Load x{}; x.issue=160;
    auto check=[&](Match m){return times(z,h,m,x,2);};
    auto t=check({0,12,0,0,Armed,2});
    CHECK(t.ready==70 && t.last==70);
    CHECK(check({0,11,0,0,Armed,2}).ready==Never);
    x.issue=159;
    CHECK(check({0,12,0,0,Armed,2}).last==69);
    CHECK(check({0,0,0,0,Fixed,0}).ready==Never);
    z.control=2;
    CHECK(check({0,0,0,0,Fixed,1}).ready==59);
    CHECK(check({0,0,0,0,Fixed,2}).ready==Never);
    CHECK(check({0,0,1,1,Direct,1}).ready==Never);
    CHECK(check({0,0,0,0,Direct,2}).ready==57);
}

static void shared_budget()
{
    Profile z{};
    z.schedule=1; z.activation=4; z.interval=2; z.queue=2;
    Calendar cal(z,2,0,200,{{1,2},{2,1}});
    Header h{20,0,3,1,Commit};
    CHECK(!cal.open(h));
    h.commits=4;
    CHECK(cal.open(h));
    CHECK(!cal.book({16,31},0));
    CHECK(cal.book({16,32},0));
    CHECK(!cal.book({33,47},0));
    CHECK(cal.book({47,48},1));
    cal.launch(h,2);
    h.commits=8; h.tick=63;
    CHECK(!cal.open(h));
    h.tick=64;
    CHECK(cal.open(h) && cal.pending.size()==1);
    CHECK(cal.admitted==2 && cal.activations==1 && cal.blocked==2);
}

int main()
{
    demand_order();
    prefix_and_controls();
    arrival_and_deadline();
    shared_budget();
    std::cout<<"M11 replay checks passed\n";
}
