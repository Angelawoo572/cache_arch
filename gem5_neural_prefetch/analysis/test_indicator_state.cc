// Directed event sequences for the causal Indicator state.
#define M12_TEST
#include "indicator_state.cc"

namespace {
constexpr U Consumer=0x12345678, Source=0x43800042;

Signal demand(U line, I service, Byte outcome, U pc=Consumer) {
    return {pc,line*64,pc,0,service,outcome,8,0,0};
}

Features step(State &state, Tap tap, U cycle, Signal s, U pressure=0) {
    return state.query({cycle,0,0,0,tap},s,cycle,pressure);
}

Signal link() {
    return {Source,0x21*64+7,Consumer,(U(1)<<63)|91,13,0,8,2,9};
}

void visibility() {
    State state(32,1,1,2);
    auto a=step(state,Commit,10,demand(101,24,2));
    assert(a[8]==1 && a[20]==24 && a[7]==0 && a[9]==0);
    auto b=step(state,Commit,10,demand(103,8,4));
    assert(b[8]==0 && b[7]==0 && b[19]==0);
    step(state,Commit,10,demand(999,300,8));
    assert(state.drops==1 && state.peak==2);

    // Same-cycle and ready-cycle reads cannot see pending writes.
    assert(step(state,Producer,10,link())[7]==0);
    assert(step(state,Fill,11,link())[7]==0);
    auto p=step(state,Producer,12,link());
    assert(p[7]==1 && p[8]==0 && p[9]==1 && p[12]==1);
    assert(p[15]==2 && p[18]==24 && p[19]==24 && p[20]==13);
    auto f=step(state,Fill,13,link());
    assert(f[7]==2 && f[5]==130 && f[9]==0);
    assert(f[10]==1 && f[12]==1 && f[13]==1 && f[14]==0);
    assert(f[15]==3 && f[16]==0 && f[17]==0);
    assert(f[18]==16 && f[19]==8 && f[22]==24 && f[31]==3);
    assert(state.queue.empty() && state.hits==2);
    assert(step(state,Producer,30,link())[7]==2);
}

void feedback() {
    State state(32,2,0,4);
    for (unsigned i=0;i<16;++i) {
        Byte tag=i<8 ? 2 : 4;
        step(state,Commit,104+4*i,demand(100-i,40,tag));
    }
    auto x=step(state,Commit,168,demand(84,8,8));
    assert(x[5]==127 && x[6]==14 && x[7]==16);
    assert(x[10]==0 && x[11]==8 && x[12]==8 && x[13]==8 && x[14]==0);
    assert(x[15]==4 && x[16]==4 && x[17]==4 && x[18]==40);
    assert(x[19]==40 && x[20]==8 && x[21]==80 && x[22]==40 && x[31]==36);
    auto y=step(state,Commit,180,demand(83,64,1));
    assert(y[6]==15 && y[7]==16 && y[8]==1);
    assert(y[11]==7 && y[12]==7 && y[13]==8 && y[14]==1);
    assert(y[18]==32 && y[19]==8 && y[20]==64 && y[21]==64);
    auto z=step(state,Producer,182,link());
    assert(z[6]==15 && z[7]==16 && z[9]==1 && z[10]==1);
    assert(z[15]==2 && z[16]==6 && z[17]==12);
    assert(z[18]==40 && z[19]==64 && z[22]==64 && z[31]==2);
}

void tagsAndLimits() {
    State state(1,0,0,2);
    step(state,Commit,1,demand(1000,17,2));
    step(state,Commit,9001,demand(1,6000,0));
    auto x=step(state,Producer,9002,link());
    assert(x[5]==1 && x[16]==MaxCycles && x[17]==MaxCycles);
    assert(x[18]==MaxCycles && x[19]==MaxCycles && x[31]==MaxCycles);
    // Identical low bits, same index, distinct full PC.
    auto miss=step(state,Commit,9003,demand(4,3,4,Consumer+(U(1)<<32)));
    assert(miss[2]==x[2] && miss[7]==0 && miss[19]==0);
    auto evicted=step(state,Producer,20000,link());
    assert(evicted[5]==128 && !evicted[7] && !evicted[22] && !evicted[31]);
    assert(state.collisions==1 && state.slot(Consumer).used==1);
}

void inputs() {
    State state(8,1,1,4);
    auto x=step(state,Producer,42,link(),0x8f00000000564321ULL);
    assert(x[0]==Producer && x[1]==0x42 && x[2]==0x5678);
    assert(x[3]==8 && x[4]==0x21 && x[5]==128 && x[7]==0);
    assert(x[23]==2 && x[24]==9 && x[25]==91 && x[26]==64);
    assert(x[27]==0x21 && x[28]==0x43 && x[29]==0x56 && x[30]==0x8f);
    auto f=step(state,Fill,42,{});
    assert(f[0]==Fill && !f[20] && !f[23] && !f[25] && !f[26]);
    assert(state.queue.empty() && state.hits==0);
}
}

int main() {
    visibility();
    feedback();
    tagsAndLimits();
    inputs();
    std::cout<<"M12 Indicator state tests passed\n";
}
