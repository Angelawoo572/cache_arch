// The address sidecar may observe misses and values only at their causal tap.
#define ADDRESS_HISTORY_TEST
#include "address_history.cc"

int main() {
    using namespace direct;
    assert(diff(0,Never)==-127 && diff(Never,0)==127 && diff(58,64)==-6);
    assert(bits(0)==0 && bits(Never)==64);

    Sample x;
    Trace past;
    auto commit=[&](History &a,U t,U pc,U addr,U data,Byte flags,bool accepted=true) {
        Header h{t,0,0,1,Commit};
        Signal s{pc,addr,pc,data,15,flags,4,0,0};
        assert(a.observe(h,s,t,accepted,x,past)==accepted);
    };
    History a(32,2,3,8);
    // A rejected trigger updates history. Equality with the publication
    // boundary is insufficient for a query to read its pending update.
    commit(a,1,10,4096+24,644,5,false);
    commit(a,4,10,4096+88,652,2);
    assert(!x[3] && !x[4] && x[15] && x[16] && !x[17] && !x[29]);
    assert((past==Trace{}));
    commit(a,5,10,4096+96,659,8);
    assert(x[3]==1 && x[4]==1 && x[5]==0 && x[9]==72 && x[10]==2);
    assert(x[12]==4 && x[13]==4 && !x[15] && x[18] && x[19] && x[27]==15);
    assert((past.back()==Step{1,0,0,4,1,0,1,0}));
    commit(a,8,10,4096+16,671,0);
    assert(x[3]==2 && x[4]==-1 && x[5]==1 && x[6]==-2 && x[9]==-72);
    assert((past.back()==Step{1,1,2,4,1,1,0,0}));
    assert(past[14][6]==1);
    // The most recent distinct PC remains accessible across repetitions.
    commit(a,9,11,8256,31,1,false);
    commit(a,13,10,8192,0,0);
    assert(x[29] && x[30]==-1 && x[32] && x[34]==31);
    commit(a,18,10,8192,3,0);
    assert(x[29] && x[34]==31);
    // The first linked producer write wins the port, one cycle later.
    auto producer=[&](U t,U value) {
        Header h{t,0,0,1,Producer};
        Signal s{13,64,10,value,4,0,4,1,8};
        assert(!a.observe(h,s,t,true,x,past));
    };
    producer(20,19); producer(20,99);
    commit(a,20,10,16,1,0);
    assert(!x[37] && a.skipped==1);
    commit(a,21,10,16,1,0);
    assert(x[37] && x[38]==1 && x[39]==19 && x[40]==5 && !x[41]);
    producer(22,8);
    commit(a,24,10,16,1,0);
    assert(x[39]==8 && x[41]==-11);

    History tiny(1,2,3,1);
    commit(tiny,1,10,640,0,0,false);
    commit(tiny,2,10,16,93,1,false);
    commit(tiny,5,11,64,0,0);
    assert(tiny.state.drops==1 && x[3]==0 && (past==Trace{}));
    commit(tiny,10,10,64,0,0);
    assert(tiny.state.collisions==1 && !x[3] && !x[27] && (past==Trace{}));
    commit(tiny,15,10,128,0,0);
    assert(x[3]==1 && past.back()[0] && !past[14][0]);
    std::cout<<"Address sidecar timing, same-cycle bypass, aliasing and history checks passed\n";
}
