#define DELTA_CHECK_TEST
#include "delta_check.cc"

int main() {
    auto pick = [](unsigned ordinal, unsigned target) {
        discover::Edge edge{};
        edge.consumer = target;
        edge.producer = 1;
        edge.ordinal = ordinal;
        return check::Pick{edge,0,0};
    };
    check::Stream q{pick(1,2),pick(3,2),pick(4,2)};
    check::Stream d{pick(2,2),pick(3,3),pick(4,2)};
    check::align(q,d);
    assert(!q[0].shared && !d[0].shared);
    assert(!q[1].shared && !d[1].shared);
    assert(q[2].shared && d[2].shared);
    // A mature majority vote and an updated phase can disagree even with
    // every admission and write held fixed.
    discover::Record r;
    discover::Event input{11,13,0x2000,10,0,1,1,4};
    for (int i=0; i<5; ++i) {
        input.root += 8;
        r.learn(input,2);
    }
    input.root+=8;
    input.context=2;
    input.offset=4;
    r.learn(input,2);
    assert(r.choose(2,0)==0 && r.choose(2,2)==4);
    assert(r.choose(1,0)==0 && r.choose(1,2)==0);
}
