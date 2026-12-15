// Directed checks of producer fanout, publication order and root stride.
#include "../../analysis/typed_b.hh"
#include <cassert>
#include <iostream>

namespace {
using namespace typed_b;
constexpr U Producer=11;

Edge edge(U consumer,int shift=2,I width=4){
    Edge e{};
    e.consumer=consumer;
    e.base=0x10000*consumer;
    e.width=width;
    e.shift=shift;
    return e;
}

Learner model(I slots){
    Learner m;
    m.fanout=slots;
    m.required=2;
    m.leads[0]=8;
    m.leads[1]=32;
    m.leads[2]=2;
    return m;
}

void confirm(Learner &m,Edge e,I t,U pc=Producer){
    m.updates.push_back({pc,0x4000+4*t,t,e,t});
    m.publish(t+1);
}

void simultaneous(){
    auto m=model(2),single=model(1);
    auto a=edge(21,3),b=edge(22,2);
    for(I t=1;t<=4;t++){
        confirm(m,t%2?a:b,t);
        confirm(single,t%2?a:b,t);
    }
    assert(!single.lookup(Producer,5).consumer);
    assert(m.lookup(Producer,5).consumer==a.consumer);
    auto deny=[](auto...){return UINT32_MAX;};
    // Without an established nonzero stride neither edge can issue.
    assert(!m.step(10,1,Producer,0x5000,4,7,1,0,deny).consumer);
    m.updates.push_back({Producer,0x4100,9,b,20});
    auto first=m.step(20,2,Producer,0x5004,4,8,1,0,deny);
    auto pair=m.alternatives(Producer,20,4);
    assert(Learner::same(first,pair[0]) && pair[0].consumer==21);
    assert(pair[1].consumer==22 && !pair[2].consumer && !pair[3].consumer);
    assert(pair[0].stride==4 && pair[1].stride==4 && pair[1].support==2);
    assert(pair[0].apply(9)==a.base+72 && pair[1].apply(9)==b.base+36);
    first=m.step(21,3,Producer,0x5008,4,9,1,0,deny);
    pair=m.alternatives(Producer,21,4);
    assert(Learner::same(first,pair[0]) && pair[0].consumer==22);
    assert(pair[0].age==1 && pair[0].support==3 && pair[1].support==2);
    // Neither a repeated root nor a repeated payload earns a vote.
    m.updates.push_back({Producer,0x4100,10,b,22});
    m.updates.push_back({Producer,0x4104,9,b,23});
    m.publish(24);
    assert(m.read(Producer,22)->e.support==3);
    assert(!m.alternatives(Producer,24,8)[0].consumer);
    assert(!m.step(25,4,Producer,0x5008,4,10,1,0,deny).consumer);
    assert(!m.alternatives(Producer,25,4)[0].consumer);
}

void replacement(){
    auto m=model(4);
    for(I i=0;i<4;i++){
        confirm(m,edge(30+i),2*i+1);
        confirm(m,edge(30+i),2*i+2);
    }
    auto deny=[](auto...){return UINT32_MAX;};
    m.step(9,1,Producer,0x3004,4,1,1,0,deny);
    m.step(10,2,Producer,0x3000,4,2,1,0,deny);
    auto list=m.alternatives(Producer,10,4);
    for(I k=0;k<4;k++)assert(list[k].consumer==30+k && list[k].stride==-4);
    // An inconsistent transform weakens only that consumer's support.
    confirm(m,edge(31,-6),11);
    assert(m.read(Producer,31)->e.support==1);
    assert(!m.alternatives(Producer,12,4)[3].consumer);
    confirm(m,edge(31,-6),12);
    confirm(m,edge(31,-6),13);
    list=m.alternatives(Producer,14,4);
    assert(list[1].consumer==31 && list[1].distance==2 && list[1].support==2);
    // The fifth consumer displaces the oldest one. No stale support transfers.
    confirm(m,edge(35,0,8),14);
    assert(!m.read(Producer,30) && m.read(Producer,35)->e.support==1);
    confirm(m,edge(35,0,8),15);
    confirm(m,edge(35,0,8),16);
    assert(m.lookup(Producer,17).consumer==35);
    list=m.alternatives(Producer,17,4);
    assert(list[0].consumer==31 && list[2].consumer==33 && !list[3].consumer);
    // Four further producers sharing a set evict both primary and siblings.
    I inserted=0;
    for(U pc=100;inserted<4;pc++){
        if(Learner::set(pc)!=Learner::set(Producer))continue;
        confirm(m,edge(40+inserted),20+inserted,pc);
        assert(!m.read(pc,31));
        ++inserted;
    }
    assert(!m.read(Producer));
}

void discoverAndRefresh(){
    auto m=model(2);
    m.h=2;
    m.net.d=4;
    // Zero projections tie null at the inclusive learned cutoff. Each
    // consumer has exactly one legal key from the same changing producer.
    auto allow=[](I t,I mac,I rounds,I latency){
        assert(mac==72 && rounds==3);
        return t+latency;
    };
    for(I i=0;i<3;i++){
        U value=0x8000+128*i;
        auto e=m.step(1+20*i,1+3*i,Producer,0x4000+8*i,8,value,2,0,allow);
        if(i==2){
            assert(e.consumer==21);
            assert(m.alternatives(Producer,1+20*i,8)[1].consumer==22);
        }
        m.step(2+20*i,2+3*i,21,value,4,0,2,0,allow);
        m.step(3+20*i,3+3*i,22,value+32,4,0,2,0,allow);
    }
    assert(m.queries==6 && m.fast==2 && m.accepted==6);
    m.publish(60);
    assert(m.read(Producer,21)->e.support==3);
    assert(m.read(Producer,22)->e.support==3);
}
}

int main(){
    simultaneous();
    replacement();
    discoverAndRefresh();
    std::cout<<"Multi-consumer learner checks passed\n";
}
