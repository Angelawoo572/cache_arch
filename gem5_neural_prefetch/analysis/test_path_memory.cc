// Minimal adversarial checks for the same history implementation used by gem5.
#include "path_memory.hh"
#include <cassert>
#include <sstream>
using namespace pathmem;

int main() {
    Config cfg;
    std::istringstream f("64 18 4 2 1 28");
    cfg.read(f);
    auto walk=[](Memory &m,U first,U dest){
        // The second word is the pointer. Repeating a line must not advance a hop.
        U at=100;
        for(unsigned j=0;j<6;++j){
            U va=j==0?first:dest+64*j;
            m.retire(at++,11,va,0,300);
            m.retire(at++,12,va+16,dest+64*(j+1),300);
        }
    };
    Memory a;
    a.setup(cfg);
    Snapshot s;
    constexpr U line=0x500000;
    assert(!a.read(1,11,line,s));
    walk(a,line,line-4096);
    assert(!a.read(113,11,line,s)); // publication at 110+3 remains invisible
    assert(a.read(114,11,line,s));
    assert(s.n==4 && s.lines[0]==(line-4096+128)/64 && s.lines[3]==(line-4096+320)/64);
    assert(!a.read(114,11,line,s) && a.collisions==1);
    assert(!a.read(115,10,line,s));
    assert(!a.read(116,11,line+8,s));
    a.reset();
    assert(a.read(117,11,line,s) && !a.collisions);
    Memory b;
    b.setup(cfg);
    walk(b,line,line+(1u<<25));
    assert(!b.read(120,11,line,s) && b.overflow==1);
    Memory c;
    c.setup(cfg);
    for(unsigned j=0;j<6;++j)c.retire(100+j,11,line+64*j,0,60);
    assert(!c.read(120,11,line,s));
    Memory d;
    d.setup(cfg);
    for(unsigned j=0;j<6;++j)d.retire(100+j,11,line+64*j,j==3?0:line+64*(j+1),60);
    assert(d.read(120,11,line,s) && s.n==2);
}
