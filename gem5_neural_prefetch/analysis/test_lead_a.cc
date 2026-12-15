#define LEAD_A_UNIT
#include "lead_a_targets.cc"

int main() {
    using namespace lead;
    Targets counts{};
    Target e{0,4,address::Observed,0,40,72};
    Outcome g{1,3,0,0,0,1,{}};
    add(counts,e,g,30,10); // Two missing fragments. One request cannot finish the load.
    assert((counts==Targets{}));
    g.pf_obs=1;
    add(counts,e,g,30,10); // Wrong line, already delivered.
    assert((counts==Targets{}));
    e.id=1;
    add(counts,e,g,41,10);
    assert((counts==Targets{1,0,0,0}));
    add(counts,e,g,40,10);
    assert((counts==Targets{2,1,1,0}));
    g.onset=0;
    add(counts,e,g,30,10);
    assert((counts==Targets{3,2,1,1}));
    e.flags=0;
    add(counts,e,g,1,10);
    assert((counts==Targets{3,2,1,1}));
}
