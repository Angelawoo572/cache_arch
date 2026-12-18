// Directed causal history, arbitration and integer score tests.
#include "relay.hh"
#include <cassert>
#include <iostream>

int main(int argc,char **argv) {
    relay::Relay m;
    const uint64_t base=0x800000;
    auto visit=[&](unsigned t,unsigned i,unsigned offset) {
        auto a=base+i*64;
        m.history.retire(t,1,a,10,8);
        m.history.retire(t,2,a+offset,a+64,8);
    };
    visit(4,0,8);
    visit(7,1,16);
    assert(!m.history.read(10,1,base+128).n);
    auto first=m.history.read(11,1,base+128);
    assert(first.n==1 && first.word[0]==1);
    visit(13,2,16);
    auto fork=m.history.read(18,1,base+192);
    assert(fork.n==2 && fork.word[0]==2 && fork.word[1]==1);
    assert(!m.history.read(18,3,base+192).n);
    assert(!m.history.read(18,1,base+200).n);
    m.arm(42,base,3,{2,51},3,true);
    m.arm(43,base,4,{4,52},3,true);
    assert(m.merges==1 && !m.take(44,base+64).mask);
    auto w=m.take(45,base);
    assert(w.mask==2 && w.ready==51 && w.seq==3 && w.fromDemand);
    assert(!m.take(49,base).mask);
    m.arm(50,base,4,{4,56},3,true);
    assert(!m.take(1075,base).mask);
    for(unsigned i=0;i<=relay::Slots;++i)m.arm(2000,base+64*i,1,{2,2010},16,true);
    assert(m.full==1);
    assert(relay::Relay::hint(2,0)==0 && relay::Relay::hint(2,3)==770);
    if(argc==1)return 0;
    assert(argc==3);
    std::ifstream image(argv[1]), data(argv[2],std::ios::binary);
    m.net.load(image,relay::Features);
    uint8_t row[12];
    while(data.read(reinterpret_cast<char*>(row),12)){
        successor::Input x{};
        std::copy(row+4,row+12,x.begin());
        int32_t s=m.net.score(x);
        std::cout.write(reinterpret_cast<const char*>(&s),sizeof(s));
    }
    assert(data.eof());
}
