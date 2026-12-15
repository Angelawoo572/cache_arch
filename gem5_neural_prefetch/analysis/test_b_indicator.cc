// Generate adversarial tap schedules and compare every byte to the original runtime.
#define NEURAL_INFER_TEST
#include "neural_infer.cc"
#include "b_indicator.hh"
#include <random>

int main(int argc,char **argv) {
    if(argc!=5)throw std::runtime_error("weights temporary_directory shift delay");
    const auto shift=std::stoul(argv[3]),delay=std::stoul(argv[4]);
    Model original(argv[2],std::string("test_b_indicator=")+argv[1],32);
    State state(32,shift,delay,8);
    std::ifstream file(argv[1]);
    indicator::Frozen live(file,shift,delay);
    std::mt19937 random(811);
    FlatRow cold{};
    flatten(Sequence{},original.flatSpan,cold);
    U t=0;
    for(I i=0;i<50000;++i) {
        // Dense simultaneous commits force a full update FIFO. Sparse phases
        // exercise saturated age, colliding tags and interrupted stride runs.
        if(i%256>=32)t+=(i%137==0)?9000:(random()%4);
        Header h{};
        h.tap=i%256<32?0:random()%3;
        h.tick=t;
        Signal s{};
        s.pc=1+4*(random()%64);
        s.consumer=h.tap==Commit?s.pc:1+4*(random()%64);
        s.address=random()%8192;
        s.width=1u<<(random()%4);
        s.value=random();
        s.service=h.tap==Fill?0:random()%8192;
        s.relations=random()%17;
        s.outcome=h.tap==Commit?(random()%16):0;
        auto x=state.query(h,s,t,0);
        auto expected=original.score(x,0,x[7],nullptr,i,cold);
        auto before=live.producer(t,s.consumer,s.address,s.width,s.service);
        indicator::Score actual{};
        if(h.tap==Commit)
            actual=live.commit(t,s.pc,s.address,s.width,s.service,s.relations,s.outcome);
        else if(h.tap==Producer)
            actual=live.producer(t,s.consumer,s.address,s.width,s.service,s.relations);
        else
            actual=live.fill(t,s.consumer,s.address,s.width,s.relations);
        auto after=live.producer(t,s.consumer,s.address,s.width,s.service);
        assert(before.utility==after.utility && before.risk==after.risk);
        assert(actual.utility==expected[0] && actual.risk==expected[1]);
    }
    assert(state.drops && state.drops==live.drops && state.collisions);
    std::cout<<"PASS 50000 tap comparisons, "<<state.drops<<" dropped updates, "
             <<state.collisions<<" collisions\n";
}
