#include "plan_engine.hh"
namespace plan {
void replay(int argc,char **argv){
    auto r=load(argc,argv);
    Input in(r,argv[1]);
    if(argc==15){
        in.graph=argv[12];
        in.period=std::stoull(argv[2]);
        in.base=std::stoull(argv[3])/in.period/16*16;
        in.delay=std::stoull(argv[13]);
        in.horizon=std::stoull(argv[14]);
    }
#ifdef PLAN_DETAIL
    Detail detail(in);
    std::set<int> seeds;
#endif
    Policy p;
    std::cout<<"variant,seed,stream,gaps,baseline,hit,gained,lost,net,onset,d32,ticks,"
             "from_a,from_b,both,fragment_mix,from_pf,pf_lines,a_calls,b_calls,child_calls,a_pass,b_pass,"
             "a_proposals,root_proposals,child_proposals,a_lines,roots,children,a_gated,root_gated,child_gated,"
             "a_elapsed,root_elapsed,child_elapsed,a_late,child_late,unknown,duplicates,resident,merged,full,extra_fields,peak_returns,"
             "ii_drop,q_drop,q_peak,tail_slots,mac_drop,mac_wait,mac_cycles,mac_peak,mac_jobs,plan_macs,discovery_macs,gate_cycles,cycles,update_drop"
#ifdef ADMISSION_TEST
             ",evaluated,rejected,allowed,admission_overflow,root_tickets,child_tickets"
#endif
             "\n";
    while(p.parse(std::cin)){
        in.change(p.tag);
#ifdef ADMISSION_TEST
        if(!(std::cin>>p.screen>>p.cuts.utility>>p.cuts.risk>>p.indicatorMac>>p.indicatorII>>p.indicatorLatency))
            throw std::runtime_error("missing admission specification");
        if(p.screen)in.attach();
#endif
        Engine e(in,p);
        e.run();
#ifdef PLAN_DETAIL
        detail.data[{p.seed,p.name}]=e.s.seen;
        seeds.insert(p.seed);
#endif
        auto &s=e.s;
#ifdef PLAN_PEAK
        std::cerr<<p.name<<','<<p.seed<<','<<s.staged<<'\n';
#endif
        auto &b=e.chip;
        auto &q=e.cal;
        auto &o=std::cout;
        o<<p.name<<','<<p.seed<<','<<p.tag<<','<<(r.start?0:r.gaps.size())<<','<<s.base<<','<<s.hit<<','
         <<s.gain<<','<<s.loss<<','<<int64_t(s.gain)-int64_t(s.loss)<<','<<s.onset<<','<<s.d32<<','<<s.ticks<<','
         <<s.onlyA<<','<<s.onlyB<<','<<s.both<<','<<s.split<<','<<s.legacy<<','<<s.pf<<','<<s.aCalls<<','<<s.bCalls
         <<','<<s.child<<','<<s.abstain<<','<<s.noRange;
        for(auto arr:{s.proposed,s.sent,s.gated,s.wait})for(unsigned j=0;j<3;++j)o<<','<<arr[j];
        o<<','<<s.late[0]<<','<<s.late[2]<<','<<s.payloadMiss<<','<<s.dup<<','<<s.cacheHit<<','<<s.merged
         <<','<<s.full<<','<<s.joined<<','<<s.peak<<','<<q.blockedII<<','<<q.blockedQueue<<','<<q.peak<<','<<q.tailSlots
         <<','<<b.drop<<','<<b.wait<<','<<b.work<<','<<b.peak<<','<<b.jobs<<','<<b.mac<<','<<in.busy.discovery
         <<','<<r.query.size()*r.cfg.interval<<','<<r.bus.last<<','<<e.net.drops;
#ifdef ADMISSION_TEST
        o<<','<<s.evaluated<<','<<s.rejected<<','<<s.authorized<<','<<s.noCompute<<','<<s.approvals<<','<<s.descendants;
#endif
        o<<'\n';
    }
#ifdef PLAN_DETAIL
    for(int seed:seeds)detail.save(seed);
#endif
}
} // namespace plan
int main(int argc,char **argv){plan::replay(argc,argv);}
