// Dense online validation with a delayed, integer-only link learner.
#include "discover_stream.hh"
#include <map>
using namespace discover;
struct Tally {
    U predictions=0,linked=0,matched=0,gaps=0;
    void count(bool link,bool hit,bool gap){
        ++predictions;linked+=link;matched+=hit;gaps+=gap;
    }
};
template<class T> void save(const std::string &path,const std::vector<T> &v) {
    std::ofstream f(path,std::ios::binary);
    f.write((const char*)v.data(),sizeof(T)*v.size());
    if(!f)throw std::runtime_error("write failed");
}
int main(int argc,char **argv){
    if(argc!=5 && argc!=6)throw std::runtime_error("window period enable cut");
    std::string w=argv[1],dir="raw/plan/"+w+"/";
    U period=std::stoull(argv[2]),base=std::stoull(argv[3])/period/16*16;
    U begin=std::stoull(argv[4]);
    auto x=read<Load>("raw/m11/"+w+"/load.bin");
    U last=x.back().commit;
    std::vector<I> queries;
    if(argc==6)queries=read<I>("raw/feedback/"+w+"/queries.bin");
    std::string tag,path;
    int beta,support,h,lanes,emit;
    std::cout<<"tag,history,lanes,beta_code,support,cycles,prior_hypotheses,emitted,forecasts,linked,exact,gaps,"
                "verified,rejected,query_drops,key_drops,updates_dropped,accepted_sources,macs,mac_cycles,wait,peak\n";
    while(std::cin>>tag>>path>>h>>beta>>support>>lanes>>emit) {
        Sim s;
        s.net.load(path);
        s.beta=beta;
        s.support=support;
        s.history=s.net.h?s.net.h:h;
        s.clk.trace=emit==1;
        s.clk.capacity=lanes;
        if(argc==6){
            s.clk.reserved=&queries;
            s.clk.duration=std::stoul(argv[5]);
        }
        for(I i=0;i<x.size();++i) {
            auto &e=x[i];
            I at=I(ceilDiv(e.commit,period)-base);
            s.step(e,i,at,period);
        }
        if(emit==1) {
            save(dir+"edges_"+tag+".bin",s.m.edges);
            save(dir+"work_"+tag+".bin",s.clk.work);
        }
        if(emit==2){
            auto a=read<Edge>(dir+"edges_"+tag+".bin");
            assert(a.size()==s.m.edges.size());
            if(!a.empty())assert(std::memcmp(a.data(),s.m.edges.data(),a.size()*sizeof(Edge))==0);
        }
        // Forecast quality is a separate, retrospective pass. It never picks
        // a producer nor changes a transform, credit gate, or query.
        Tally total;
        std::map<std::pair<U,U>,Tally> pairs;
        for(auto &edge:s.m.edges) {
            auto &a=x[edge.ordinal];
            if(a.commit<begin || (begin && a.commit+period*1024>=last))continue;
            bool link=false,match=false,gap=false;
            for(size_t j=edge.ordinal+1;j<x.size() && j<=edge.ordinal+16;++j){
                auto &d=x[j];
                if(d.commit>a.commit+period*1024 || d.pc==a.pc)break;
                if(d.pc!=edge.consumer)continue;
                link=true;match=(a.value+edge.displacement==d.va);
                gap=match && d.gap();
                break;
            }
            total.count(link,match,gap);
            if(emit)pairs[{edge.producer,edge.consumer}].count(link,match,gap);
        }
        if(emit) {
            std::ofstream f(dir+"pairs_"+tag+".csv");
            f<<"producer,consumer,forecasts,linked,exact,gaps\n";
            for(auto &t:pairs) {
                auto &n=t.second;
                f<<"0x"<<std::hex<<t.first.first<<",0x"<<t.first.second<<std::dec<<','
                 <<n.predictions<<','<<n.linked<<','<<n.matched<<','<<n.gaps<<'\n';
            }
        }
        std::cout<<tag<<','<<s.history<<','<<lanes<<','<<beta<<','<<support<<','
             <<(ceilDiv(last,period)-base+1)<<','<<s.queries<<','<<s.m.edges.size()<<','
             <<total.predictions<<','<<total.linked<<','<<total.matched<<','<<total.gaps<<','
             <<s.verified<<','<<s.rejected<<','<<s.skipped<<','<<s.late<<','<<s.m.discard<<','
             <<s.accepted<<','<<s.clk.mac<<','<<s.clk.busy<<','<<s.clk.wait<<','<<s.clk.peak<<'\n';
    }
    if(!std::cin.eof())throw std::runtime_error("bad discovery configuration");
}
