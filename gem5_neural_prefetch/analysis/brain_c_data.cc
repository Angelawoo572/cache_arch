// Build training labels in a separate pass from the deployed state update.
// Cross-PC proposals come from two causal loggers. Neither needs B's weights.
#define M11_TEST
#include "trigger_events.cc"
#include "discover_stream.hh"
#include "b_indicator.hh"
#include "brain_c.hh"

struct Row {
    brain_c::Input x;
    I index,clock,tag,a,b;
    uint16_t gap,slackA,slackB;
    Byte part,slot,oldA,oldB,pad[2];
};
static_assert(sizeof(Row)==64);

int main(int argc,char **argv){
    if(argc!=10)throw std::runtime_error("trace out period enable split horizon delay shift sample");
    U period=std::stoull(argv[3]),enable=std::stoull(argv[4]);
    U split=std::stoull(argv[5]),span=period*std::stoull(argv[6]);
    I delay=std::stoul(argv[7]),shift=std::stoul(argv[8]),sample=std::stoul(argv[9]);
    auto loads=read<Load>(argv[1]);
    Front f(period,loads);
    discover::Sim ptr;
    ptr.history=4;
    brain_c::C c;
    c.configure(delay,shift);
    std::ifstream weights("measurement/neural/frozen/weights.txt");
    indicator::Frozen old(weights,shift,delay);
    std::ofstream out(argv[2],std::ios::binary);
    std::array<std::array<U,4>,2> counts{};
    U start=loads.front().commit;
    for(I i=0;i<loads.size();++i){
        const auto &x=loads[i];
        I t=(x.commit-start)/period;
        f.publish(x.commit);
        f.retire(i);
        ptr.m.edges.clear();
        ptr.step(x,i,t,period);
        auto &s=f.slot(x.pc);
        Rel r;
        int stride=0;
        unsigned support=0;
        if(!ptr.m.edges.empty()){
            auto &p=ptr.m.edges.back();
            r={p.producer,p.consumer,U(p.displacement),8,0,0};
            stride=p.stride;
            support=p.support;
        }else if(s.steady){
            for(const auto &e:f.active){
                if(e.producer!=x.pc || e.bytes!=x.bytes)continue;
                r=e;
                stride=int(s.stride);
                break;
            }
        }
        // Rotate a geometric grid across sampled blocks. Use the same lead
        // for a whole block, including repeated cache lookups.
        U block=(x.commit-start)/span;
        unsigned d=r.consumer?1u<<((block/sample)%8):0;
        I service=ceilDiv(x.service,period);
        auto a=old.commit(t,x.pc,x.va,x.bytes,service,bool(r.consumer),x.flags&15);
        auto in=c.observe(t,x.pc,x.va,x.bytes,service,x.flags,false,
                          {r.consumer,stride,support,r.shift,d});
        if(block%sample || x.commit<enable || x.commit+span>=loads.back().commit)continue;
        if(x.commit<split && x.commit+span>=split)continue;
        Row row{};
        row.x=in;row.index=i;row.clock=t;row.part=Byte(x.commit>=split);
        row.slot=brain_c::slot(x.pc);
        row.tag=I(x.pc*2654435761u ^ r.consumer*65537u ^ unsigned(stride)*61u ^
                  (r.shift+6)*37u ^ (d<<22) ^ (unsigned(in[1])<<9) ^
                  x.bytes*97u ^ r.base*1009u ^ (r.base>>32));
        row.oldA=a.risk>=32 && a.utility>=1;
        if(r.consumer)row.oldB=old.producer(t,r.consumer,x.va,x.bytes,service).risk>=32;
        // Offline join only. The first same-stream future word at this root
        // stands in for memory, and never enters the feature vector.
        U root=x.va+U(stride)*d,child=Never,ready=Never;
        U end=x.commit+span;
        for(I j=i+1;j<loads.size();++j){
            const auto &y=loads[j];
            if(y.commit>end)break;
            if(y.pc!=x.pc && y.pc!=r.consumer)continue;
            if(r.consumer && child==Never && y.pc==x.pc && y.va==root && y.bytes==r.bytes){
                child=r.apply(y.value)>>6;
                ready=x.commit+27*period+y.service;
            }
            if(!y.gap()||!y.whole()||y.issue<=x.commit)continue;
            I lead=ceilDiv(y.issue-x.commit,period);
            if(!row.gap || row.gap>lead)row.gap=lead;
            U delta=(y.va>>6)-(x.va>>6);
            U handoff=x.commit+19*period+y.service;
            if(!row.a && y.pc==x.pc && delta>=1 && delta<=32 && handoff<=y.issue){
                row.a=j;row.slackA=(y.issue-handoff)/period;
            }
            if(!row.b && child!=Never && y.pc==r.consumer && (y.va>>6)==child &&
               ready+y.service<=y.issue){
                row.b=j;row.slackB=(y.issue-ready-y.service)/period;
            }
        }
        auto &n=counts[row.part];n[0]++;n[1]+=!!row.a;n[2]+=!!row.b;n[3]+=bool(row.a&&row.b);
        out.write(reinterpret_cast<char*>(&row),sizeof(row));
    }
    if(!out)throw std::runtime_error("data write failed");
    std::cout<<argv[1]<<" updates dropped "<<c.drops;
    for(auto &v:counts)for(auto n:v)std::cout<<" "<<n;
    std::cout<<"\n";
}
