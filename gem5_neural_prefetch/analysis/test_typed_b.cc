// Unit checks plus the independent C++ side of integer logit parity.
#include "typed_b.hh"
#include <cassert>
#include <iostream>
using namespace typed_b;
namespace {
void verifyTransform(int shift){
    Learner m;
    m.mode=1;m.required=2;m.h=1;
    m.leads[0]=8;m.leads[1]=32;m.leads[2]=2;
    auto deny=[](auto...){return UINT32_MAX;};
    const I width=shift?4:8;
    for(I i=0;i<3;i++){
        U v=shift ? (i+1)*71 : 0x8000+i*128;
        U va=(shift?0x50000:8)+offset(v,shift);
        auto out=m.step(10*i+1,2*i,1,0x1000+i*width,width,v,5,0,deny);
        m.step(10*i+2,2*i+1,2,va,4,0,10,1,deny);
        if(i<2||shift)assert(!out.consumer);
        else assert(out.consumer==2 && out.support==2);
    }
    auto r=m.step(40,6,1,0x1000+3*width,width,0,5,0,deny);
    assert(r.consumer==2 && r.stride==int(width));
    assert(r.distance==m.leads[r.form()]);
    // Bitmap transformations are equivalent on some value sequences.
    for(U v:{71,142,213})assert(r.apply(v)==(shift?0x50000:8)+offset(v,shift));
    assert(m.lookup(1,40).stride==0);
}

void publishTiming(){
    Learner m;
    m.mode=3;m.required=2;m.h=1;m.net.d=4;
    auto allow=[](I at,I mac,I rounds,I latency){
        assert(mac==72 && rounds==3 && latency==4);
        return at+latency;
    };
    auto deny=[](auto...){return UINT32_MAX;};
    // At t=20 the update is still hidden (ready must precede the read).
    m.step(1,0,1,0x1000,8,0x8000,3,0,allow);
    m.step(2,1,2,0x8000,4,0,3,0,allow);
    m.step(11,2,1,0x1008,8,0x8100,3,0,allow);
    m.step(12,3,2,0x8100,4,0,3,0,allow);
    assert(!m.step(20,4,1,0x1010,8,0x8200,3,0,allow).consumer);
    // The current load itself is another consumer. Its dropped training
    // update cannot block the unrelated stable edge being read.
    m.step(21,5,3,0x7000,8,0x1018,3,0,deny);
    Edge e=m.step(22,6,1,0x1018,8,0x8300,3,0,deny);
    assert(m.discards==1 && e.consumer==2 && e.support==2);
    assert(e.apply(0x8300)==0x8300 && e.stride==8 && e.age==2);
    assert(!m.step(25,7,1,0x1018,8,0,3,0,deny).consumer);
}

void noRepeatedEvidence(){
    Learner m;
    m.mode=1;m.required=2;m.h=1;
    auto unused=[](auto...){return 0u;};
    for(I i=0;i<5;i++){
        m.step(10*i+1,i*2,1,0x2000+i*8,8,0x8000,2,0,unused);
        m.step(10*i+2,i*2+1,2,0x8000,4,0,2,0,unused);
    }
    assert(m.read(1)->e.support==1 && !m.lookup(1,100).consumer);
}

void parity(const std::string &model){
    Learner m;
    m.load(model);
    struct Row { Vec q,k[History]; uint8_t lag[History],extra[3*History]; } row;
    static_assert(sizeof(row)==200);
    while(std::cin.read(reinterpret_cast<char*>(&row),sizeof(row))){
        Offer f;
        f.q=row.q;
        for(I j=0;j<m.h && row.lag[j] && row.lag[j]<=m.h;j++)f.keys[f.n++].key=row.k[j];
        int margin=0,pick=f.n?m.net.rank(f,margin):-1;
        std::cout.write(reinterpret_cast<const char*>(&pick),sizeof(pick));
        std::cout.write(reinterpret_cast<const char*>(&margin),sizeof(margin));
    }
}
}
int main(int argc,char **argv){
    if(argc>1){parity(argv[1]);return 0;}
    for(int shift:Forms)verifyTransform(shift);
    publishTiming();
    noRepeatedEvidence();
}
