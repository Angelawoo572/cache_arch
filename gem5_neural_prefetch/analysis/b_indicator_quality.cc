// Offline diagnostics only. No labels, memory image or deadlines enter b_indicator.cc.
#define PLAN_TRACE_TEST
#include "plan_trace.cc"
#include "b_indicator.hh"

using namespace plan;
int main(int argc,char **argv) {
    if(argc<11)throw std::runtime_error("window period enable horizon graph delay start end distance tags...");
    const std::string w=argv[1],d="raw/plan/"+w+"/",r="raw/m11/"+w+"/";
    U period=std::stoull(argv[2]),base=std::stoull(argv[3])/period/16*16;
    U horizon=std::stoull(argv[4]),delay=std::stoull(argv[6]);
    I start=std::stoul(argv[7]),end=std::stoul(argv[8]),distance=std::stoul(argv[9]);
    auto l=read<Load>(r+"load.bin");
    Audit audit(l,read<Byte>(r+"fragments.bin"),period,base,horizon);
    Image memory(argv[5],l);
    // Reuse plan_trace's published service estimate for the fixed logging distance.
    auto cycle=[&](U t){return I(ceilDiv(t,period)-base);};
    Context state;
    std::vector<I> srv(l.size());
    I pos=0;
    for(I i=0;i<l.size();++i) {
        const auto &z=l[i];
        while(pos<i && cycle(l[pos].commit)+delay<cycle(z.commit)) {
            auto &p=l[pos++];
            state.get(p.pc).add(p,cycle(p.commit),ceilDiv(p.service,period));
        }
        const auto &source=state.get(z.pc);
        srv[i]=std::max(1u,source.pc==z.pc?source.service:I(ceilDiv(z.service,period)));
    }
    struct Counts {I rows=0,risk=0,useful=0;};
    std::vector<Counts> hist(65536);
    for(int f=10;f<argc;++f){
        std::string tag=argv[f];
        auto edges=read<discover::Edge>(d+"edges_"+tag+".bin");
        auto scores=read<indicator::Score>(d+"ind_"+tag+".bin");
        assert(edges.size()==scores.size());
        for(I i=0;i<edges.size();++i) {
            const auto &e=edges[i];
            const auto &z=l.at(e.ordinal);
            I at=cycle(z.commit);
            if(at<start||at>=end)continue;
            auto &h=hist[(unsigned(scores[i].utility)<<8)+scores[i].risk];
            ++h.rows;
            if(!audit.risk(e.consumer,z.commit))continue;
            ++h.risk;
            U word=distance?memory.word(z.va+int64_t(e.stride)*distance):z.value;
            auto match=audit.check(word?word+e.displacement:0,e.consumer,z.commit);
            // The same fixed logging policy as plan_targets.records, before contention.
            I ready=at+std::min(127,int(e.pad))+2+6+1+4+8+4+(distance?srv[e.ordinal]:0);
            h.useful+=match.id!=missing && match.due>=ready;
        }
        for(unsigned key=0;key<hist.size();++key) {
            const auto &h=hist[key];
            if(!h.rows)continue;
            std::cout<<tag<<' '<<key<<' '<<h.rows<<' '<<h.risk<<' '<<h.useful<<'\n';
            hist[key]={};
        }
    }
}
