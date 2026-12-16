// Only this offline pass consults future loads. Decision features were written
// by the same gem5 path as the deployed gate before a root or A plan could issue.
#include "trigger_common.hh"
#include "route_head.hh"

namespace {
using namespace study;
struct Clock { I at, issue, service; };
struct Label {
    route::Vector x;
    I query,target,possible;
    Byte split,lane,multi,nonempty;
};
static_assert(sizeof(Label)==32);
bool gap(Byte flags) {return (flags&3)==1 || (flags&3)==2;}
}

int main(int argc,char **argv){
    if(argc!=12)throw std::runtime_error("prefix fast-load fast-u8 paired-u8 period split horizon A-delay B-delay span output");
    std::string path=argv[1];
    auto ref=read<Load>(argv[2]);
    auto fast=read<Byte>(argv[3]);
    auto paired=read<Byte>(argv[4]);
    auto clock=read<Clock>(path+".clock");
    U period=std::stoull(argv[5]),split=std::stoull(argv[6]);
    I horizon=std::stoul(argv[7]),local=std::stoul(argv[8]),linked=std::stoul(argv[9]);
    assert(clock.size()==ref.size() && fast.size()==ref.size() && paired.size()==ref.size());
    assert(split<clock.size()); // Zero assigns the full later window to evaluation.
    std::ifstream in(path+".choices",std::ios::binary);
    const U span=std::stoul(argv[10]);
    std::ofstream out(argv[11],std::ios::binary);
    route::Candidate q{};
    while(in.read(reinterpret_cast<char*>(&q),sizeof(q))){
        const I i=q.ordinal;
        const I start=clock.at(i).at;
        const I last=start+horizon;
        if(last>=clock.back().at)break;
        if(i<split && last>=clock[split].at)continue;
        Label l{q.x,i,0,0,Byte(i>=split),q.lane,Byte(q.fanout>1),Byte(q.delta[0]>0)};
        const U line=ref[i].va>>6;
        if(!q.lane)assert(q.consumer==ref[i].pc);
        U child=Never,ready=Never;
        for(I j=i+1;clock[j].at<=last;++j){
            auto &load=ref[j];
            if(q.lane && child==Never && load.pc==ref[i].pc && load.va==q.root &&
               load.bytes==q.width && load.whole()){
                U v=typed_b::field(load.value,q.width);
                child=(q.base+typed_b::offset(v,q.shift))>>6;
                // Service is observed only by the labeller. A known resident
                // root could be faster. Translation misses and contention can delay it.
                ready=start+linked+ceilDiv(load.service,period)+q.lane-1;
            }
            if(!gap(fast[j]) || !load.whole() || clock[j].issue<=start)continue;
            U addr=load.va>>6, need=ceilDiv(load.service,period);
            if(q.lane){
                if(load.pc!=q.consumer)continue;
                if(!l.possible)l.possible=j;
                if(addr==child && ready+need<=clock[j].issue){l.target=j;break;}
            }else{
                if(!gap(paired[j]) || addr<=line || addr-line>span)continue;
                if(start+local+need>clock[j].issue)continue;
                if(!l.possible)l.possible=j;
                for(auto d:q.delta)if(d && addr==line+unsigned(d))l.target=j;
                if(l.target || !l.nonempty)break;
            }
        }
        out.write(reinterpret_cast<const char*>(&l),sizeof(l));
    }
    if(!out || in.bad())throw std::runtime_error("candidate label I/O");
}
