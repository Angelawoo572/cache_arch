// A collision can change the table only after a committed candidate is
// published. Score ties fall back to a consistent address-based winner.
#include "path_memory.hh"
#include <cassert>
#include <sstream>

using namespace pathmem;

void setup(Memory &m) {
    // One slot with a one-link path. The first feature is source service.
    Config c{1,18,1,1,1,8};
    m.setup(c);
    std::istringstream in("1 1 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 4");
    m.loadRetention(in);
}

constexpr U a=0x4000,b=0x5000,c=0x6000;
void offer(Memory &m,U now,U va,U cost) {
    m.retire(now,3,va,va+64,cost);
    m.retire(now+1,4,va+64,0,10);
}

int main() {
    Snapshot out{};
    Memory m;
    setup(m);
    offer(m,1,a,1);
    offer(m,3,b,90);
    offer(m,5,c,2);
    assert(!m.read(7,3,a,out));
    assert(m.read(8,3,a,out) && out.lines[0]==(a+64)/64);
    assert(!m.read(9,3,b,out));
    assert(m.read(10,3,b,out));
    assert(m.read(12,3,b,out));
    assert(m.updates==2 && m.retained==1);
    offer(m,300,c,2);
    assert(m.read(307,3,c,out)); // age protection expired
    m.reset();
    assert(m.read(308,3,c,out) && !m.updates && !m.retained);
    Memory masked;
    setup(masked);
    masked.maxReadAge=2;
    offer(masked,1,a,1);
    masked.retire(3,3,b,0,2);
    masked.retire(4,3,b+64,0,3);
    assert(masked.read(10,3,a,out)); // exactly two subsequent loads
    masked.reset();
    masked.retire(11,3,c,0,5);
    assert(!masked.read(12,3,a,out) && masked.maskedOld==1);
    masked.maxReadAge=0;
    assert(masked.read(13,3,a,out)); // suppressing a read never evicts the row
    Memory x,y;
    setup(x);
    setup(y);
    offer(x,1,a,1);
    offer(x,3,b,1);
    offer(y,1,b,1);
    offer(y,3,a,1);
    assert(x.read(30,3,a,out)==y.read(30,3,a,out));
    assert(x.read(31,3,b,out)==y.read(31,3,b,out));
}
