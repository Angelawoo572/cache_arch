#include "discover_stream.hh"
#include <iostream>
using namespace discover;
int main(int argc,char **argv) {
    if(argc==3){
        Net model;
        model.load(argv[1]);
        auto f=read<Frame>(argv[2]);
        Engine s;
        for(auto &r:f){
            const int n=std::min(model.h,int(r.count));
            for(int i=0;i<n;++i)s.ring[i].key=model.key(r.keys[i]);
            auto [v,margin]=model.rank(s,r.q,n);
            std::cout.write((const char*)&v,sizeof(v));
            std::cout.write((const char*)&margin,sizeof(margin));
        }
        return 0;
    }
    Record m;
    Event obs{1,2,0x5000,11,0,0,2,4};
    m.learn(obs,2);
    assert(!m.choose(0,2));
    m.learn(obs,2);
    assert(m.support==1 && m.links==1);
    obs.root+=8;obs.offset=4;
    m.learn(obs,2);
    // The normalized contextual key now predicts the new displacement.
    assert(m.choose(0,2)==4);
    obs.root+=8;obs.offset=-4;obs.context=1;
    m.learn(obs,2);
    assert(m.choose(0,2)==4);assert(m.choose(1,2)==-4);
    Sim s;
    s.beta=0;s.history=4;s.support=2;
    Load p{1,0x5000,0,0x9000,8,0,0,0,0,0};
    Load c{2,0x9000,0,0,4,0,0,0,0,0};
    s.step(p,0,10,1);s.step(c,1,11,1);
    p.va+=8;p.value+=32;c.va+=32;
    s.step(p,2,20,1);s.step(c,3,21,1);
    p.va+=8;
    s.step(p,4,25,1);
    assert(s.m.edges.empty()); // a same-tick update is invisible
    p.va+=8;
    s.step(p,5,26,1);
    assert(s.m.edges.size()==1&&s.m.edges.front().ordinal==5);
    // Traffic accounting respects an eight-entry finite FIFO.
    Clock q;
    q.capacity=8;q.trace=true;
    for(int j=0;j<8;++j){assert(q.reserve(5));q.dot(16);q.close();}
    assert(!q.reserve(5)&&q.blocked==1&&q.peak==8);
    assert(q.busy==16&&q.work.size()==16&&q.mac==128);
    assert(q.reserve(7));
    Engine history;
    history.push(p,0,42,0,2,{});
    int n;
    c.va=p.value+63;
    assert(history.valid(c,42,4,n)==1);
    c.va=p.value-63;
    assert(history.valid(c,42,4,n)==1);
    c.va=p.value-64;
    assert(history.valid(c,42,4,n)==0);
    c.va=p.value;
    assert(history.valid(c,42+1025,4,n)==0);
    c.pc=p.pc;
    assert(history.valid(c,42,4,n)==0);
    std::cout<<"Incremental delta, publication, duplicate-root and MAC FIFO checks passed\n";
}
