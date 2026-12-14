// Hysteresis, aliasing, simultaneous query and visibility of published gaps.
#define ADDRESS_TABLE_TEST
#include "address_table.cc"

int main() {
    distance::Model model(1,2);
    auto &r=model.rows[0];
    Entry e;
    e.used=2;
    auto update=[&](int d, bool gap) {
        e.step=d+128;
        e.gap=gap;
        r.publish(e);
    };
    update(1,true);
    update(0,true);
    assert(!r.prediction && r.count==1);
    update(1,false);
    assert(!r.prediction && r.count==2);
    update(2,true);
    assert(r.prediction==3 && r.strength==1);
    update(1,true);
    assert(r.prediction==3 && r.strength==2);
    update(-2,true);
    assert(r.prediction==3 && r.strength==1);
    update(-1,true);
    assert(r.prediction==-3 && r.strength==1);
    update(127,true);
    assert(!r.count && !r.sum && r.prediction==-3);
    e.used=1;
    r.publish(e);
    assert(!r.count && !r.prediction && !r.strength);

    State state(1,2,3,8);
    auto event=[&](U t,U pc,U line,bool gap) {
        Header h{t,0,0,1,Commit};
        Signal s{pc,line<<6,pc,0,0,Byte(gap),8,0,0};
        auto x=state.query(h,s,t,0,[&](const Entry &v){r.publish(v);});
        model.emit(0,x[7]);
        return model.output.back();
    };
    assert(event(0,11,100,false)==0);
    assert(event(1,11,102,false)==0);
    assert(event(2,11,104,true)==0);
    assert(event(5,11,105,false)==0); // publication at 5 is not visible at 5
    assert(event(6,11,106,false)==4);
    assert(event(7,12,107,false)==0); // changed PC, no reuse of prior distance
    assert(event(11,11,108,false)==0);
    std::cout<<"Address table checks passed\n";
}
